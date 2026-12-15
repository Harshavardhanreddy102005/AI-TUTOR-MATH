"""End-to-end validation after full indexing.

This performs five query embeddings and five bounded chat attempts. It does not
write vectors or modify the Qdrant collection.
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

from backend.app import active_chat_client, index, provider, vector_store  # noqa: E402
from backend.chunk_store import ChunkStore  # noqa: E402


def citation_matches(result: dict[str, Any], source: dict[str, Any]) -> bool:
    return all(
        result.get(result_field) == source.get(source_field)
        for result_field, source_field in (
            ("chunk_id", "chunk_id"),
            ("pdf_page_number", "pdf_page_number"),
            ("printed_page_number", "printed_page_number"),
            ("question_number", "question_number"),
            ("exercise_number", "exercise_number"),
        )
    )


async def main() -> None:
    store = ChunkStore(PROJECT_ROOT)
    sqlite_chunks = store.all_chunks()
    by_id = {chunk["chunk_id"]: chunk for chunk in sqlite_chunks}
    targets = store.pilot_chunks(10)[:5]
    chat_client = active_chat_client()
    before_credits = await provider.credits()
    results = []

    for number, target in enumerate(targets, start=1):
        question = target["extracted_question_text"]
        vectors = await provider.embed([question])
        if len(vectors) != 1 or len(vectors[0]) != 1024:
            raise RuntimeError(f"Query embedding validation failed for test {number}")
        query_vector = vectors[0]
        semantic = vector_store.search(query_vector, limit=5)
        keyword = index.search(question, limit=5)
        combined = []
        seen = set()
        for item in semantic + keyword:
            if item.get("chunk_id") in seen:
                continue
            seen.add(item.get("chunk_id"))
            combined.append(item)
        filtered = vector_store.search(
            query_vector,
            limit=5,
            chapter_id=target["chapter_id"],
            lesson_id=target["lesson_id"],
            exercise_number=target["exercise_number"],
        )
        filter_passed = bool(filtered) and all(
            item.get("chapter_id") == target["chapter_id"]
            and item.get("lesson_id") == target["lesson_id"]
            and item.get("exercise_number") == target["exercise_number"]
            for item in filtered
        )
        citations = [
            citation_matches(item, by_id[item["chunk_id"]])
            for item in combined
            if item.get("chunk_id") in by_id
        ]
        context = "\n\n".join(
            f"[chunk {item.get('chunk_id')} | PDF page {item.get('pdf_page_number')} | printed page {item.get('printed_page_number')}]\n{item.get('excerpt', '')}"
            for item in combined[:5]
        )
        answer = None
        answer_error = None
        try:
            answer = await chat_client.chat([
                {"role": "system", "content": "You are a patient Class X mathematics tutor. Use only the retrieved textbook context. Give a step-by-step answer and identify citations by the supplied chunk/page metadata. If context is insufficient, say so."},
                {"role": "user", "content": f"Student question:\n{question}\n\nRetrieved context:\n{context}"},
            ])
        except Exception:
            answer_error = chat_client.last_request_error or "provider error"
        results.append({
            "test_number": number,
            "chapter": target["chapter"],
            "lesson": target["lesson"],
            "exercise_number": target["exercise_number"],
            "question_number": target["question_number"],
            "question_preview": question[:240],
            "target_pdf_page": target["pdf_page_number"],
            "target_printed_page": target["printed_page_number"],
            "semantic_top": semantic[0] if semantic else None,
            "keyword_result_count": len(keyword),
            "combined_context_count": len(combined),
            "metadata_filter_passed": filter_passed,
            "citation_validation_passed": bool(citations) and all(citations),
            "citation_checked_count": len(citations),
            "answer_generation": "succeeded" if answer else "failed",
            "answer_preview": answer[:500] if answer else None,
            "answer_error": answer_error,
        })
        print(f"validated RAG question {number}/5", flush=True)

    after_credits = await provider.credits()
    usage_before = before_credits.get("total_usage")
    usage_after = after_credits.get("total_usage")
    usage_delta = usage_after - usage_before if isinstance(usage_before, (int, float)) and isinstance(usage_after, (int, float)) else None
    print(json.dumps({
        "qdrant_status": vector_store.status(),
        "query_embedding_requests": len(targets),
        "results": results,
        "provider_credits_before": before_credits,
        "provider_credits_after": after_credits,
        "provider_usage_delta": usage_delta,
        "active_chat_provider": chat_client.provider_name,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
