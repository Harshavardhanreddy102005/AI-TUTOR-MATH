"""Optional Qdrant storage for the textbook's metadata-rich chunks.

The rest of the application works without this module's optional dependency or
without a Qdrant URL/path. Reindexing is explicit so a normal app start never
silently spends embedding credits.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any


class QdrantStore:
    def __init__(self, root: Path):
        self.collection = os.getenv("QDRANT_COLLECTION", "ap_class_x_maths")
        self.client = None
        self.error: str | None = None
        try:
            from qdrant_client import QdrantClient

            url = os.getenv("QDRANT_URL", "").strip()
            api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
            local_path = os.getenv("QDRANT_PATH", "").strip()
            if url:
                self.client = QdrantClient(url=url, api_key=api_key)
            elif local_path:
                path = Path(local_path)
                if not path.is_absolute():
                    path = root / path
                self.client = QdrantClient(path=str(path))
        except Exception as exc:
            self.error = f"Qdrant unavailable: {type(exc).__name__}"

    @property
    def configured(self) -> bool:
        return self.client is not None

    @staticmethod
    def point_id(chunk_id: str) -> int:
        return int(hashlib.sha1(chunk_id.encode()).hexdigest()[:15], 16)

    def status(self) -> dict[str, Any]:
        if not self.configured:
            return {"configured": False, "collection": self.collection, "error": self.error or "Set QDRANT_URL or QDRANT_PATH to enable vector storage."}
        try:
            collections = self.client.get_collections().collections
            names = {item.name for item in collections}
            result = {"configured": True, "collection": self.collection, "collection_exists": self.collection in names}
            if self.collection in names:
                info = self.client.get_collection(self.collection)
                vectors = getattr(getattr(info, "config", None), "params", None)
                vector_config = getattr(vectors, "vectors", None)
                result["vector_size"] = getattr(vector_config, "size", None)
                result["points_count"] = getattr(info, "points_count", None)
            return result
        except Exception as exc:
            return {"configured": True, "collection": self.collection, "collection_exists": False, "error": f"Qdrant check failed: {type(exc).__name__}"}

    def _ensure_collection(self, vector_size: int) -> None:
        from qdrant_client import models

        current = self.status()
        if current.get("collection_exists"):
            if current.get("vector_size") not in {None, vector_size}:
                raise ValueError(f"Qdrant collection dimension is {current['vector_size']}, expected {vector_size}")
            return
        self.client.create_collection(collection_name=self.collection, vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE))

    def ensure_collection(self, vector_size: int) -> dict[str, Any]:
        self._ensure_collection(vector_size)
        return self.status()

    def upsert(self, chunks: list[dict[str, Any]], vectors: list[list[float]]) -> int:
        if not self.configured:
            raise RuntimeError("Qdrant is not configured")
        from qdrant_client import models

        if not vectors:
            return 0
        self._ensure_collection(len(vectors[0]))
        points = []
        for chunk, vector in zip(chunks, vectors):
            point_id = self.point_id(chunk["chunk_id"])
            payload = {key: value for key, value in chunk.items() if key not in {"text"}}
            payload["text"] = chunk["text"]
            points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def vectors_for_chunks(self, chunks: list[dict[str, Any]]) -> list[list[float]]:
        if not self.configured:
            return []
        points = self.client.retrieve(
            collection_name=self.collection,
            ids=[self.point_id(chunk["chunk_id"]) for chunk in chunks],
            with_vectors=True,
            with_payload=False,
        )
        by_id = {point.id: point.vector for point in points}
        vectors = []
        for chunk in chunks:
            vector = by_id.get(self.point_id(chunk["chunk_id"]))
            if not isinstance(vector, list):
                return []
            vectors.append([float(value) for value in vector])
        return vectors

    def all_points(self) -> list[dict[str, Any]]:
        if not self.configured or not self.status().get("collection_exists"):
            return []
        points = []
        offset = None
        while True:
            page, offset = self.client.scroll(
                collection_name=self.collection,
                limit=100,
                offset=offset,
                with_vectors=False,
                with_payload=True,
            )
            points.extend(
                {
                    "point_id": point.id,
                    "payload": dict(point.payload or {}),
                }
                for point in page
            )
            if offset is None:
                break
        return points

    def search(self, vector: list[float], limit: int = 5, chapter_id: str | None = None, lesson_id: str | None = None, exercise_number: str | None = None) -> list[dict[str, Any]]:
        if not self.configured or not self.status().get("collection_exists"):
            return []
        query_filter = None
        must = []
        if chapter_id:
            from qdrant_client import models
            must.append(models.FieldCondition(key="chapter_id", match=models.MatchValue(value=chapter_id)))
        if lesson_id:
            from qdrant_client import models

            must.append(models.FieldCondition(key="lesson_id", match=models.MatchValue(value=lesson_id)))
        if exercise_number:
            from qdrant_client import models

            must.append(models.FieldCondition(key="exercise_number", match=models.MatchValue(value=exercise_number)))
        if must:
            from qdrant_client import models

            query_filter = models.Filter(must=must)
        if hasattr(self.client, "search"):
            hits = self.client.search(collection_name=self.collection, query_vector=vector, query_filter=query_filter, limit=limit, with_payload=True)
        else:
            # qdrant-client 1.16+ uses query_points instead of search.
            hits = self.client.query_points(collection_name=self.collection, query=vector, query_filter=query_filter, limit=limit, with_payload=True).points
        results = []
        for hit in hits:
            payload = dict(hit.payload or {})
            results.append({
                "chunk_id": payload.get("chunk_id"),
                "content_hash": payload.get("content_hash"),
                "source_id": payload.get("source_id") or hashlib.sha1(f"{payload.get('source_pdf')}:{payload.get('pdf_page_number')}".encode()).hexdigest()[:12],
                "score": float(hit.score),
                "textbook_id": payload.get("textbook_id"),
                "textbook_name": payload.get("textbook_name"),
                "chapter": payload.get("chapter"),
                "chapter_number": payload.get("chapter_number"),
                "chapter_id": payload.get("chapter_id"),
                "lesson": payload.get("lesson"),
                "lesson_number": payload.get("lesson_number"),
                "lesson_id": payload.get("lesson_id"),
                "exercise_number": payload.get("exercise_number"),
                "exercise": payload.get("exercise"),
                "question_number": payload.get("question_number"),
                "extracted_question_text": payload.get("extracted_question_text"),
                "supporting_context": payload.get("supporting_context"),
                "pdf_page_number": payload.get("pdf_page_number"),
                "printed_page_number": payload.get("printed_page_number"),
                "source_pdf": payload.get("source_pdf"),
                "chunk_type": payload.get("chunk_type"),
                "excerpt": str(payload.get("text", ""))[:1800],
            })
        return results
