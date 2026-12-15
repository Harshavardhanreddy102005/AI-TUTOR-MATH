"""Run the approved 10-chunk BGE-M3/Qdrant pilot only.

This script intentionally never calls the full reindex endpoint and refuses to
mix the pilot with a non-empty Qdrant collection containing other vectors.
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

from backend.app import chunk_store, provider, vector_store


def citation_matches(result: dict[str, Any], source: dict[str, Any]) -> bool:
    return all(
        result.get(field) == source.get(field)
        for field in ("chunk_id", "pdf_page_number", "printed_page_number", "question_number", "exercise_number")
    )


async def main() -> None:
    pilot = chunk_store.pilot_chunks(10)
    if len(pilot) != 10:
        raise RuntimeError(f"Expected 10 representative chunks, selected {len(pilot)}")
    if len({item["chapter_number"] for item in pilot}) != 10:
        raise RuntimeError("Pilot selection did not cover 10 distinct chapters")

    before_credits = await provider.credits()
    if not provider.configured:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")

    before_qdrant = vector_store.status()
    existing_points = before_qdrant.get("points_count") or 0
    if before_qdrant.get("collection_exists") and existing_points not in {0, 10}:
        raise RuntimeError(f"Refusing to mix pilot vectors with existing Qdrant points: {existing_points}")
    embeddings_generated_this_run = 0
    embedding_requests_this_run = 0
    if existing_points == 10:
        # Recover from an interrupted pilot without generating a second set of
        # embeddings or overwriting the approved pilot with extra API calls.
        vectors = vector_store.vectors_for_chunks(pilot)
        if len(vectors) != 10:
            raise RuntimeError("Qdrant has 10 points, but not all selected pilot vectors could be recovered")
    else:
        # The ten selected chunk texts are the only texts sent to /embeddings.
        vectors = await provider.embed([item["text"] for item in pilot])
        embeddings_generated_this_run = len(vectors)
        embedding_requests_this_run = 1
    dimensions = sorted({len(vector) for vector in vectors})
    if len(vectors) != 10 or dimensions != [1024]:
        raise RuntimeError(f"Embedding validation failed: count={len(vectors)}, dimensions={dimensions}")
    collection = vector_store.ensure_collection(1024)
    written = vector_store.upsert(pilot, vectors)
    after_qdrant = vector_store.status()
    if after_qdrant.get("vector_size") not in {None, 1024}:
        raise RuntimeError(f"Qdrant dimension mismatch: {after_qdrant}")

    # Reuse the first pilot vector as a semantic query to avoid generating an
    # eleventh embedding just for the pilot search.
    semantic_results = vector_store.search(vectors[0], limit=5)
    target = pilot[0]
    filtered_results = vector_store.search(
        vectors[0],
        limit=5,
        chapter_id=target["chapter_id"],
        exercise_number=target["exercise_number"],
    )
    filter_passed = bool(filtered_results) and all(
        item.get("chapter_id") == target["chapter_id"] and item.get("exercise_number") == target["exercise_number"]
        for item in filtered_results
    )

    by_id = {item["chunk_id"]: item for item in pilot}
    citation_checks = [
        {
            "chunk_id": result.get("chunk_id"),
            "pdf_page_number": result.get("pdf_page_number"),
            "printed_page_number": result.get("printed_page_number"),
            "question_number": result.get("question_number"),
            "exercise_number": result.get("exercise_number"),
            "matches_sqlite_metadata": result.get("chunk_id") in by_id and citation_matches(result, by_id[result["chunk_id"]]),
        }
        for result in semantic_results
    ]

    math_chunk = next(
        (item for item in pilot if any(token in (item.get("extracted_question_text") or "") for token in ("HCF", "p(x)", "equation"))),
        pilot[0],
    )
    math_results = vector_store.search(vectors[pilot.index(math_chunk)], limit=3)
    context = "\n\n".join(
        f"[chunk {item.get('chunk_id')} | PDF page {item.get('pdf_page_number')} | printed page {item.get('printed_page_number')}]\n{item.get('excerpt', '')}"
        for item in math_results
    )
    answer = None
    answer_error = None
    try:
        answer = await provider.chat([
            {"role": "system", "content": "You are a Class X mathematics tutor. Use only the retrieved context and mention the supplied PDF page when explaining the answer. Do not invent citations."},
            {"role": "user", "content": f"Solve this textbook question step by step:\n\n{math_chunk['extracted_question_text']}\n\nRetrieved context:\n{context}"},
        ])
    except Exception:
        answer_error = provider.last_request_error or "provider error"

    after_credits = await provider.credits()
    print(json.dumps({
        "pilot_embeddings_generated": len(vectors),
        "embeddings_generated_this_run": embeddings_generated_this_run,
        "embedding_api_requests_this_run": embedding_requests_this_run,
        "embedding_dimensions": dimensions,
        "selected_chunks": [
            {key: item.get(key) for key in ("chunk_id", "chapter_number", "chapter", "lesson_number", "lesson", "exercise_number", "question_number", "pdf_page_number", "printed_page_number")}
            for item in pilot
        ],
        "qdrant_before": before_qdrant,
        "qdrant_collection": collection,
        "qdrant_points_written": written,
        "qdrant_after": after_qdrant,
        "semantic_results": semantic_results,
        "metadata_filter": {
            "chapter_id": target["chapter_id"],
            "exercise_number": target["exercise_number"],
            "passed": filter_passed,
            "results": filtered_results,
        },
        "citation_checks": citation_checks,
        "math_question": math_chunk["extracted_question_text"],
        "math_answer_preview": answer[:1200] if answer else None,
        "math_answer_error": answer_error,
        "provider_credits_before": before_credits,
        "provider_credits_after": after_credits,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
