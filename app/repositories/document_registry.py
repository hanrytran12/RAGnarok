from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class DocumentRegistry:
    """SQLite-backed registry tracking ingested documents and collection indexing states."""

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
                    status TEXT NOT NULL DEFAULT 'completed',
                    index_fingerprint TEXT,
                    error_message TEXT,
                    PRIMARY KEY (content_hash, collection_name)
                )
                """
            )
            self._migrate_index_records(conn)

    @staticmethod
    def _migrate_index_records(conn: sqlite3.Connection) -> None:
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(index_records)").fetchall()
        }
        if "status" not in cols:
            conn.execute(
                "ALTER TABLE index_records ADD COLUMN status TEXT NOT NULL DEFAULT 'completed'"
            )
        if "index_fingerprint" not in cols:
            conn.execute("ALTER TABLE index_records ADD COLUMN index_fingerprint TEXT")
        if "error_message" not in cols:
            conn.execute("ALTER TABLE index_records ADD COLUMN error_message TEXT")

    def mark_pending(
        self,
        *,
        document_id: str,
        content_hash: str,
        source_filename: str,
        title: str | None,
        parser_type: str,
        collection_name: str,
        index_fingerprint: str | None = None,
    ) -> None:
        """Record ingestion attempt as pending before indexing stores are mutated."""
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
                    content_hash, collection_name, document_id, num_chunks, parser_type,
                    indexed_at, status, index_fingerprint, error_message
                ) VALUES (?, ?, ?, 0, ?, ?, 'pending', ?, NULL)
                ON CONFLICT(content_hash, collection_name) DO UPDATE SET
                    document_id = excluded.document_id,
                    num_chunks = 0,
                    parser_type = excluded.parser_type,
                    indexed_at = excluded.indexed_at,
                    status = 'pending',
                    index_fingerprint = COALESCE(excluded.index_fingerprint, index_records.index_fingerprint),
                    error_message = NULL
                """,
                (content_hash, collection_name, document_id, parser_type, now, index_fingerprint),
            )

    def mark_failed(
        self,
        *,
        content_hash: str,
        collection_name: str,
        error_message: str,
    ) -> None:
        """Mark an ingestion attempt failed so interrupted uploads can never count as completed."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE index_records
                SET status = 'failed',
                    num_chunks = 0,
                    indexed_at = ?,
                    error_message = ?
                WHERE content_hash = ? AND collection_name = ?
                """,
                (now, error_message[:500], content_hash, collection_name),
            )

    def mark_completed(
        self,
        *,
        document_id: str,
        content_hash: str,
        source_filename: str,
        title: str | None,
        parser_type: str,
        collection_name: str,
        num_chunks: int,
        index_fingerprint: str | None = None,
    ) -> None:
        """Commit completed index record only after all stores updated cleanly."""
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
                    content_hash, collection_name, document_id, num_chunks, parser_type,
                    indexed_at, status, index_fingerprint, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, 'completed', ?, NULL)
                ON CONFLICT(content_hash, collection_name) DO UPDATE SET
                    document_id = excluded.document_id,
                    num_chunks = excluded.num_chunks,
                    parser_type = excluded.parser_type,
                    indexed_at = excluded.indexed_at,
                    status = 'completed',
                    index_fingerprint = COALESCE(excluded.index_fingerprint, index_records.index_fingerprint),
                    error_message = NULL
                """,
                (
                    content_hash,
                    collection_name,
                    document_id,
                    num_chunks,
                    parser_type,
                    now,
                    index_fingerprint,
                ),
            )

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
        index_fingerprint: str | None = None,
    ) -> None:
        """Backward-compatible wrapper committing a completed document index record."""
        self.mark_completed(
            document_id=document_id,
            content_hash=content_hash,
            source_filename=source_filename,
            title=title,
            parser_type=parser_type,
            collection_name=collection_name,
            num_chunks=num_chunks,
            index_fingerprint=index_fingerprint,
        )

    def get_completed_by_hash(
        self, content_hash: str, collection_name: str
    ) -> dict[str, Any] | None:
        """Return completed index record for content_hash + collection_name (ignores pending/failed)."""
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
                    ir.status,
                    ir.index_fingerprint,
                    d.source_filename,
                    d.title
                FROM index_records AS ir
                JOIN documents AS d ON d.content_hash = ir.content_hash
                WHERE ir.content_hash = ? AND ir.collection_name = ? AND ir.status = 'completed'
                """,
                (content_hash, collection_name),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_by_hash(self, content_hash: str, collection_name: str) -> dict[str, Any] | None:
        """Backward-compatible lookup returning completed index records only."""
        return self.get_completed_by_hash(content_hash, collection_name)

    def list_documents(self) -> list[dict[str, Any]]:
        """List registered documents with completed index count."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    d.document_id,
                    d.content_hash,
                    d.source_filename,
                    d.title,
                    d.parser_type,
                    d.created_at
                FROM documents AS d
                WHERE EXISTS (
                    SELECT 1 FROM index_records AS ir
                    WHERE ir.content_hash = d.content_hash AND ir.status = 'completed'
                )
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def count_documents(self) -> int:
        """Return total number of documents with at least one completed index record."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(DISTINCT content_hash) AS total
                FROM index_records
                WHERE status = 'completed'
                """
            ).fetchone()
        return int(row["total"]) if row is not None else 0
