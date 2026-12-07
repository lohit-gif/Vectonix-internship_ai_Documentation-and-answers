"""SQLite database manager for document metadata, chunks, and Q&A history."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from src.models import ParsedDocument, TextChunk, utc_now_iso


class DatabaseManager:
    """Persists document metadata, chunk metadata, and Q&A logs in SQLite."""

    def __init__(self, db_path: str | Path = "data/metadata.db") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    total_pages INTEGER NOT NULL,
                    non_empty_pages INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    upload_date TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    page_number INTEGER,
                    line_start INTEGER,
                    line_end INTEGER,
                    source_reference TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    extracted_text TEXT NOT NULL,
                    upload_date TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    strategy TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS qa_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_document(
        self, document: ParsedDocument, chunks: list[TextChunk]
    ) -> None:
        """Insert or update a parsed document and all its chunks."""
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    document_id, document_name, file_type, file_size_bytes,
                    total_pages, non_empty_pages, chunk_count, upload_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.document_id,
                    document.document_name,
                    document.file_type,
                    document.file_size_bytes,
                    document.total_pages,
                    document.non_empty_pages,
                    len(chunks),
                    document.upload_date,
                ),
            )
            self._conn.execute(
                "DELETE FROM chunks WHERE document_id = ?", (document.document_id,)
            )
            self._conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, document_name, file_type,
                    page_number, line_start, line_end, source_reference,
                    chunk_index, extracted_text, upload_date, char_count, strategy
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.document_id,
                        c.document_name,
                        c.file_type,
                        c.page_number,
                        c.line_start,
                        c.line_end,
                        c.source_reference,
                        c.chunk_index,
                        c.extracted_text,
                        c.upload_date,
                        c.char_count,
                        c.strategy,
                    )
                    for c in chunks
                ],
            )

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all stored document records ordered by most recent upload."""
        rows = self._conn.execute(
            "SELECT * FROM documents ORDER BY upload_date DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Fetch metadata for a single document by ID."""
        row = self._conn.execute(
            "SELECT * FROM documents WHERE document_id = ?", (document_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_chunks(self, document_id: str) -> list[TextChunk]:
        """Load all persisted chunks for a document ordered by chunk_index."""
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC",
            (document_id,),
        ).fetchall()
        return [
            TextChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                document_name=row["document_name"],
                file_type=row["file_type"],
                page_number=row["page_number"],
                line_start=row["line_start"],
                line_end=row["line_end"],
                source_reference=row["source_reference"],
                chunk_index=row["chunk_index"],
                extracted_text=row["extracted_text"],
                upload_date=row["upload_date"],
                char_count=row["char_count"],
                strategy=row["strategy"],
            )
            for row in rows
        ]

    def delete_document(self, document_id: str) -> None:
        """Delete a document and cascade-delete its chunks."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM documents WHERE document_id = ?", (document_id,)
            )

    def log_qa(
        self,
        document_id: str | None,
        question: str,
        answer: str,
        citations: list[dict[str, Any]],
        confidence: float,
    ) -> None:
        """Persist a question-answering interaction to SQLite."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO qa_history (
                    document_id, question, answer, citations_json, confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    question,
                    answer,
                    json.dumps(citations),
                    confidence,
                    utc_now_iso(),
                ),
            )

    def get_qa_history(self, document_id: str | None = None) -> list[dict[str, Any]]:
        """Return logged Q&A records."""
        if document_id:
            rows = self._conn.execute(
                "SELECT * FROM qa_history WHERE document_id = ? ORDER BY id DESC",
                (document_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM qa_history ORDER BY id DESC"
            ).fetchall()

        history: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["citations"] = json.loads(item.pop("citations_json"))
            history.append(item)
        return history

    def get_dashboard_stats(self) -> dict[str, Any]:
        """Compute summary metrics and recent activity for the Home Dashboard."""
        doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        processed_count = self._conn.execute(
            "SELECT COUNT(*) FROM documents WHERE chunk_count > 0"
        ).fetchone()[0]
        total_chunks = self._conn.execute(
            "SELECT COALESCE(SUM(chunk_count), 0) FROM documents"
        ).fetchone()[0]
        questions_asked = self._conn.execute(
            "SELECT COUNT(*) FROM qa_history"
        ).fetchone()[0]

        recent_docs = self._conn.execute(
            """
            SELECT document_id, document_name, file_type, chunk_count, upload_date
            FROM documents ORDER BY upload_date DESC LIMIT 5
            """
        ).fetchall()
        recent_qa = self._conn.execute(
            """
            SELECT id, document_id, question, confidence, created_at
            FROM qa_history ORDER BY id DESC LIMIT 5
            """
        ).fetchall()

        activity: list[dict[str, Any]] = []
        for row in recent_docs:
            activity.append(
                {
                    "type": "upload",
                    "timestamp": row["upload_date"],
                    "summary": (
                        f"Processed '{row['document_name']}' "
                        f"({row['file_type'].upper()}, {row['chunk_count']} chunks)"
                    ),
                }
            )
        for row in recent_qa:
            activity.append(
                {
                    "type": "qa",
                    "timestamp": row["created_at"],
                    "summary": f"Asked: \"{row['question']}\" (confidence {row['confidence']:.0%})",
                }
            )
        activity.sort(key=lambda item: item["timestamp"], reverse=True)

        return {
            "total_documents": int(doc_count),
            "processed_documents": int(processed_count),
            "total_chunks": int(total_chunks),
            "questions_asked": int(questions_asked),
            "recent_activity": activity[:8],
        }

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()
