"""Resume-safe full BGE-M3 indexing for the existing SQLite chunk index.

The script preserves existing Qdrant points, embeds only chunks absent from the
collection, validates every vector, and records per-chunk progress in SQLite.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import chunk_store, provider, vector_store  # noqa: E402


BATCH_SIZE = 32
VECTOR_SIZE = 1024


def point_chunk_ids(points: list[dict[str, Any]]) -> list[str]:
    return [str(point["payload"].get("chunk_id")) for point in points if point["payload"].get("chunk_id")]


async def main() -> int:
    chunks = chunk_store.all_chunks()
    sqlite_ids = {chunk["chunk_id"] for chunk in chunks}
    if len(sqlite_ids) != len(chunks):
        raise RuntimeError("SQLite contains duplicate chunk IDs")
    if not provider.configured:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")
    if not vector_store.configured:
        raise RuntimeError("Qdrant is not configured")

    before_qdrant = vector_store.status()
    if not before_qdrant.get("collection_exists"):
        vector_store.ensure_collection(VECTOR_SIZE)
        before_qdrant = vector_store.status()
    if before_qdrant.get("vector_size") not in {None, VECTOR_SIZE}:
        raise RuntimeError(f"Existing Qdrant collection has dimension {before_qdrant.get('vector_size')}, expected {VECTOR_SIZE}")

    existing_points = vector_store.all_points()
    existing_ids = point_chunk_ids(existing_points)
    duplicate_qdrant_ids = sorted({chunk_id for chunk_id in existing_ids if existing_ids.count(chunk_id) > 1})
    unknown_ids = sorted(set(existing_ids) - sqlite_ids)
    if duplicate_qdrant_ids:
        raise RuntimeError(f"Qdrant contains duplicate chunk payload IDs: {duplicate_qdrant_ids[:5]}")
    if unknown_ids:
        raise RuntimeError(f"Qdrant contains points not present in SQLite; refusing to delete or mix them: {unknown_ids[:5]}")

    existing_id_set = set(existing_ids)
    already_indexed = [chunk for chunk in chunks if chunk["chunk_id"] in existing_id_set]
    if already_indexed:
        chunk_store.mark_indexed(already_indexed, vector_store.point_id)
    pending = [chunk for chunk in chunks if chunk["chunk_id"] not in existing_id_set]

    credits_before = await provider.credits()
    failures: list[dict[str, Any]] = []
    batches_attempted = 0
    embedding_requests = 0
    indexed_this_run = 0
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]
        batches_attempted += 1
        chunk_store.mark_processing([chunk["chunk_id"] for chunk in batch])
        try:
            vectors = await provider.embed([chunk["text"] for chunk in batch])
            embedding_requests += 1
            dimensions = {len(vector) for vector in vectors}
            if len(vectors) != len(batch) or dimensions != {VECTOR_SIZE}:
                raise RuntimeError(f"Expected {len(batch)} vectors of dimension {VECTOR_SIZE}; received count={len(vectors)}, dimensions={sorted(dimensions)}")
            vector_store.upsert(batch, vectors)
            chunk_store.mark_indexed(batch, vector_store.point_id)
            indexed_this_run += len(batch)
            print(f"indexed {indexed_this_run}/{len(pending)} remaining chunks", flush=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            chunk_store.mark_failed([chunk["chunk_id"] for chunk in batch], error)
            failures.append({"start": start, "count": len(batch), "error": error})
            print(f"stopped safely at {indexed_this_run}/{len(pending)}: {error}", flush=True)
            break

    final_points = vector_store.all_points()
    final_ids = point_chunk_ids(final_points)
    final_id_set = set(final_ids)
    missing_ids = sorted(sqlite_ids - final_id_set)
    extra_ids = sorted(final_id_set - sqlite_ids)
    duplicate_ids = sorted({chunk_id for chunk_id in final_ids if final_ids.count(chunk_id) > 1})
    credits_after = await provider.credits()
    usage_before = credits_before.get("total_usage")
    usage_after = credits_after.get("total_usage")
    usage_delta = usage_after - usage_before if isinstance(usage_before, (int, float)) and isinstance(usage_after, (int, float)) else None

    print(json.dumps({
        "sqlite_chunks": len(chunks),
        "existing_points_before": len(existing_points),
        "pending_before": len(pending),
        "indexed_this_run": indexed_this_run,
        "batches_attempted": batches_attempted,
        "embedding_requests": embedding_requests,
        "batch_size": BATCH_SIZE,
        "vector_dimension": VECTOR_SIZE,
        "qdrant_points_after": len(final_points),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "duplicate_ids": duplicate_ids,
        "failures": failures,
        "progress": chunk_store.embedding_progress(),
        "provider_credits_before": credits_before,
        "provider_credits_after": credits_after,
        "provider_usage_delta": usage_delta,
    }, indent=2))
    return 1 if failures or missing_ids or extra_ids or duplicate_ids else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
