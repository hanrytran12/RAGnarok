from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class DocumentRegistry:
    """SQLite-backed registry tracking ingested documents and collection index records."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL UNIQUE,
                    source_filename TEXT NOT NULL,
                    title TEXT,
                    parser_type TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS index_records (
                    content_hash TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    num_chunks INTEGER NOT NULL,
                    parser_type TEXT NOT NULL,
                    indexed_at TEXT NOT NULL,
                    PRIMARY KEY (content_hash, collection_name)
                )
                """
            )

    def get_by_hash(self, content_hash: str, collection_name: str) -> dict[str, Any] | None:
        """Return existing index record for a content hash inside the given collection."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    ir.document_id,
                    ir.content_hash,
                    ir.collection_name,
                    ir.num_chunks,
                    ir.parser_type,
                    ir.indexed_at,
                    d.source_filename,
                    d.title
                FROM index_records AS ir
                JOIN documents AS d ON d.content_hash = ir.content_hash
                WHERE ir.content_hash = ? AND ir.collection_name = ?
                """,
                (content_hash, collection_name),
            ).fetchone()
        return dict(row) if row is not None else None

    def register_document(
        self,
        *,
        document_id: str,
        content_hash: str,
        source_filename: str,
        title: str | None,
        parser_type: str,
        collection_name: str,
        num_chunks: int,
    ) -> None:
        """Upsert document metadata and its collection-specific index record."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, content_hash, source_filename, title, parser_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(content_hash) DO UPDATE SET
                    source_filename = excluded.source_filename,
                    title = COALESCE(excluded.title, documents.title),
                    parser_type = excluded.parser_type
                """,
                (document_id, content_hash, source_filename, title, parser_type, now),
            )
            conn.execute(
                """
                INSERT INTO index_records (
                    content_hash, collection_name, document_id, num_chunks, parser_type, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(content_hash, collection_name) DO UPDATE SET
                    document_id = excluded.document_id,
                    num_chunks = excluded.num_chunks,
                    parser_type = excluded.parser_type,
                    indexed_at = excluded.indexed_at
                """,
                (content_hash, collection_name, document_id, num_chunks, parser_type, now),
            )

    def list_documents(self) -> list[dict[str, Any]]:
        """List all registered documents ordered by most recently created."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT document_id, content_hash, source_filename, title, parser_type, created_at
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def count_documents(self) -> int:
        """Return total number of distinct registered documents."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM documents").fetchone()
        return int(row["total"]) if row is not None else 0
