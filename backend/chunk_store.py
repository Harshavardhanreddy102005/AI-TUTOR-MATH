"""Persistent local storage for extracted textbook chunks.

This store is intentionally independent of embeddings and Qdrant. It records
the exact extracted text and metadata first, so chunk quality can be reviewed
before any provider calls are made.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


CHUNK_FIELDS = (
    "chunk_id",
    "textbook_id",
    "textbook_name",
    "class",
    "subject",
    "chapter_number",
    "chapter",
    "chapter_id",
    "lesson_number",
    "lesson",
    "lesson_id",
    "exercise_number",
    "exercise",
    "question_number",
    "extracted_question_text",
    "supporting_context",
    "text",
    "pdf_page_number",
    "printed_page_number",
    "source_pdf",
    "chunk_type",
)


class ChunkStore:
    def __init__(self, root: Path):
        configured = os.getenv("CHUNK_DB_PATH", "").strip()
        if not configured and os.getenv("VERCEL"):
            path = Path(tempfile.gettempdir()) / "ai_tutor_chunks.sqlite3"
        else:
            path = Path(configured or "data/ai_tutor_chunks.sqlite3")
            if not path.is_absolute():
                path = root / path
        self.path = path.resolve()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
        except (OSError, sqlite3.OperationalError):
            # Serverless runtimes such as Vercel mount the app directory read-only.
            self.path = (Path(tempfile.gettempdir()) / "ai_tutor_chunks.sqlite3").resolve()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS textbooks (
                    textbook_id TEXT PRIMARY KEY,
                    textbook_name TEXT NOT NULL,
                    class_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    source_pdf TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL UNIQUE,
                    textbook_id TEXT NOT NULL,
                    textbook_name TEXT NOT NULL,
                    class_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    chapter_number TEXT,
                    chapter_name TEXT,
                    chapter_id TEXT,
                    lesson_number TEXT,
                    lesson_name TEXT,
                    lesson_id TEXT,
                    exercise_number TEXT,
                    exercise_name TEXT,
                    question_number TEXT,
                    extracted_question_text TEXT,
                    supporting_context TEXT,
                    extracted_text TEXT NOT NULL,
                    pdf_page_number INTEGER NOT NULL,
                    printed_page_number INTEGER,
                    source_pdf TEXT NOT NULL,
                    chunk_type TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_textbook ON chunks(textbook_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_chapter ON chunks(chapter_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_lesson ON chunks(lesson_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_exercise ON chunks(exercise_number);
                CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(pdf_page_number);

                CREATE TABLE IF NOT EXISTS embedding_progress (
                    chunk_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    point_id TEXT,
                    last_error TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def content_hash(chunk: dict[str, Any]) -> str:
        content = {field: chunk.get(field) for field in CHUNK_FIELDS if field != "chunk_id"}
        serialized = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def persist(self, chunks: Iterable[dict[str, Any]]) -> dict[str, int]:
        rows = list(chunks)
        if not rows:
            return {"received": 0, "inserted": 0, "skipped": 0}
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with self._connect() as connection:
            textbooks = {}
            for chunk in rows:
                textbooks[chunk["textbook_id"]] = (
                    chunk["textbook_id"],
                    chunk["textbook_name"],
                    chunk.get("class", "Class X"),
                    chunk.get("subject", "Mathematics"),
                    chunk["source_pdf"],
                    now,
                )
            connection.executemany(
                """INSERT INTO textbooks (textbook_id, textbook_name, class_name, subject, source_pdf, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(textbook_id) DO UPDATE SET
                     textbook_name=excluded.textbook_name,
                     class_name=excluded.class_name,
                     subject=excluded.subject,
                     source_pdf=excluded.source_pdf,
                     updated_at=excluded.updated_at""",
                textbooks.values(),
            )
            for chunk in rows:
                values = (
                    chunk["chunk_id"],
                    self.content_hash(chunk),
                    chunk["textbook_id"],
                    chunk["textbook_name"],
                    chunk.get("class", "Class X"),
                    chunk.get("subject", "Mathematics"),
                    chunk.get("chapter_number"),
                    chunk.get("chapter"),
                    chunk.get("chapter_id"),
                    chunk.get("lesson_number"),
                    chunk.get("lesson"),
                    chunk.get("lesson_id"),
                    chunk.get("exercise_number"),
                    chunk.get("exercise"),
                    chunk.get("question_number"),
                    chunk.get("extracted_question_text"),
                    chunk.get("supporting_context"),
                    chunk["text"],
                    int(chunk["pdf_page_number"]),
                    chunk.get("printed_page_number"),
                    chunk["source_pdf"],
                    chunk.get("chunk_type", "unknown"),
                    now,
                )
                cursor = connection.execute(
                    """INSERT OR IGNORE INTO chunks (
                        chunk_id, content_hash, textbook_id, textbook_name, class_name,
                        subject, chapter_number, chapter_name, chapter_id, lesson_number,
                        lesson_name, lesson_id, exercise_number, exercise_name,
                        question_number, extracted_question_text, supporting_context,
                        extracted_text, pdf_page_number, printed_page_number, source_pdf,
                        chunk_type, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    values,
                )
                inserted += cursor.rowcount
            connection.commit()
        return {"received": len(rows), "inserted": inserted, "skipped": len(rows) - inserted}

    def stats(self) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT COUNT(*) AS chunks,
                          COUNT(DISTINCT textbook_id) AS textbooks,
                          COUNT(DISTINCT chapter_id) AS chapters,
                          COUNT(DISTINCT lesson_id) AS lessons,
                          COUNT(DISTINCT exercise_number) AS exercises,
                          COUNT(DISTINCT CASE WHEN question_number IS NOT NULL THEN chunk_id END) AS questions,
                          AVG(LENGTH(extracted_text)) AS average_text_characters,
                          MIN(created_at) AS first_indexed_at,
                          MAX(created_at) AS last_indexed_at
                   FROM chunks"""
            ).fetchone()
            return {
                "database_path": str(self.path),
                "chunks": row["chunks"],
                "textbooks": row["textbooks"],
                "chapters": row["chapters"],
                "lessons": row["lessons"],
                "exercises": row["exercises"],
                "questions": row["questions"],
                "average_text_characters": round(row["average_text_characters"] or 0, 2),
                "first_indexed_at": row["first_indexed_at"],
                "last_indexed_at": row["last_indexed_at"],
            }

    def samples(self, limit: int = 10) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 50))
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT chunk_id, content_hash, textbook_id, textbook_name, class_name,
                          subject, chapter_number, chapter_name, chapter_id,
                          lesson_number, lesson_name, lesson_id, exercise_number,
                          exercise_name, question_number, extracted_question_text,
                          supporting_context, extracted_text, pdf_page_number,
                          printed_page_number, source_pdf, chunk_type
                   FROM chunks
                   ORDER BY CAST(chapter_number AS INTEGER), pdf_page_number, chunk_type, chunk_id
                   LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def _normalize_row(row: sqlite3.Row) -> dict[str, Any]:
        values = dict(row)
        return {
            "chunk_id": values["chunk_id"],
            "content_hash": values["content_hash"],
            "textbook_id": values["textbook_id"],
            "textbook_name": values["textbook_name"],
            "class": values["class_name"],
            "subject": values["subject"],
            "chapter_number": values["chapter_number"],
            "chapter": values["chapter_name"],
            "chapter_id": values["chapter_id"],
            "lesson_number": values["lesson_number"],
            "lesson": values["lesson_name"],
            "lesson_id": values["lesson_id"],
            "exercise_number": values["exercise_number"],
            "exercise": values["exercise_name"],
            "question_number": values["question_number"],
            "extracted_question_text": values["extracted_question_text"],
            "supporting_context": values["supporting_context"],
            "text": values["extracted_text"],
            "pdf_page_number": values["pdf_page_number"],
            "printed_page_number": values["printed_page_number"],
            "source_pdf": values["source_pdf"],
            "chunk_type": values["chunk_type"],
        }

    def pilot_chunks(self, limit: int = 10) -> list[dict[str, Any]]:
        """Select deterministic question chunks across distinct chapters."""
        limit = max(1, min(limit, 10))
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT * FROM chunks
                   WHERE chunk_type = 'question'
                   ORDER BY CAST(chapter_number AS INTEGER), pdf_page_number, exercise_number, question_number, chunk_id"""
            ).fetchall()
        selected: list[dict[str, Any]] = []
        chapters: set[str] = set()
        exercises: set[tuple[str, str]] = set()
        for row in rows:
            chapter = str(row["chapter_number"])
            exercise = (chapter, str(row["exercise_number"]))
            if chapter in chapters or exercise in exercises:
                continue
            selected.append(self._normalize_row(row))
            chapters.add(chapter)
            exercises.add(exercise)
            if len(selected) == limit:
                break
        return selected

    def all_chunks(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM chunks ORDER BY CAST(chapter_number AS INTEGER), pdf_page_number, chunk_type, chunk_id").fetchall()
            return [self._normalize_row(row) for row in rows]

    def mark_processing(self, chunk_ids: list[str]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.executemany(
                """INSERT INTO embedding_progress (chunk_id, status, attempts, updated_at)
                   VALUES (?, 'processing', 1, ?)
                   ON CONFLICT(chunk_id) DO UPDATE SET
                     status='processing', attempts=embedding_progress.attempts + 1,
                     last_error=NULL, updated_at=excluded.updated_at""",
                [(chunk_id, now) for chunk_id in chunk_ids],
            )

    def mark_indexed(self, chunks: list[dict[str, Any]], point_id_for_chunk: callable) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.executemany(
                """INSERT INTO embedding_progress (chunk_id, status, attempts, point_id, updated_at)
                   VALUES (?, 'indexed', 1, ?, ?)
                   ON CONFLICT(chunk_id) DO UPDATE SET
                     status='indexed', point_id=excluded.point_id,
                     last_error=NULL, updated_at=excluded.updated_at""",
                [(chunk["chunk_id"], str(point_id_for_chunk(chunk["chunk_id"])), now) for chunk in chunks],
            )

    def mark_failed(self, chunk_ids: list[str], error: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.executemany(
                """INSERT INTO embedding_progress (chunk_id, status, attempts, last_error, updated_at)
                   VALUES (?, 'failed', 1, ?, ?)
                   ON CONFLICT(chunk_id) DO UPDATE SET
                     status='failed', last_error=excluded.last_error,
                     updated_at=excluded.updated_at""",
                [(chunk_id, error[:500], now) for chunk_id in chunk_ids],
            )

    def embedding_progress(self) -> dict[str, Any]:
        with self._connect() as connection:
            rows = connection.execute("SELECT status, COUNT(*) AS count FROM embedding_progress GROUP BY status").fetchall()
            return {row["status"]: row["count"] for row in rows}
