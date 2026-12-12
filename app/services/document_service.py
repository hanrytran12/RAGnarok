from __future__ import annotations

import asyncio
import hashlib
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.config import Settings, get_settings
from app.core.exceptions import DocumentParsingError, FileTooLargeError, InvalidUploadError
from app.core.index_fingerprint import IndexConfigFingerprint, write_index_manifest
from app.core.logging import get_logger
from app.domain.models import (
    DocumentBlock,
    DocumentChunk,
    ParsedDocument,
    SourceLocation,
    UploadResult,
)
from app.repositories.document_registry import DocumentRegistry

logger = get_logger(__name__)

_READ_CHUNK_SIZE = 65536


def _sanitize_pdf_filename(raw_filename: str | None) -> str:
    """Strip directory traversal components and validate .pdf extension."""
    if not raw_filename:
        raise InvalidUploadError("Uploaded file must have a valid .pdf filename")
    normalized = raw_filename.replace("\\", "/")
    basename = Path(normalized).name.strip()
    if not basename or not basename.lower().endswith(".pdf"):
        raise InvalidUploadError(
            "Only .pdf files are supported",
            details={"filename": raw_filename},
        )
    return basename


class DocumentService:
    """Handles safe PDF ingestion, deduplication, parsing, chunking, and atomic indexing."""

    def __init__(
        self,
        embedding_service: Any = None,
        vector_store: Any = None,
        registry: DocumentRegistry | None = None,
        parser: Any = None,
        chunker: Any = None,
        bm25_store: Any = None,
        settings: Settings | None = None,
        collection_name: str | None = None,
        index_fingerprint: str | None = None,
        fingerprint_manifest: IndexConfigFingerprint | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.settings = settings or get_settings()
        self.registry = registry or DocumentRegistry(self.settings.registry_db_path)
        self.parser = parser
        self.chunker = chunker
        self.bm25_store = bm25_store
        self.collection_name = collection_name or self._resolve_collection_name()
        self.index_fingerprint = index_fingerprint
        self.fingerprint_manifest = fingerprint_manifest
        self._doc_locks: dict[str, asyncio.Lock] = {}
        self._doc_locks_guard = threading.Lock()

    def _get_doc_lock(self, key: str) -> asyncio.Lock:
        with self._doc_locks_guard:
            lock = self._doc_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._doc_locks[key] = lock
            return lock

    def _resolve_collection_name(self) -> str:
        if self.vector_store is not None and hasattr(self.vector_store, "collection_name"):
            return str(self.vector_store.collection_name)
        return "default"

    def _fallback_parse(self, file_path: Path, safe_filename: str, content_hash: str) -> ParsedDocument:
        try:
            reader = PdfReader(str(file_path))
            title = None
            if reader.metadata and getattr(reader.metadata, "title", None):
                candidate = str(reader.metadata.title).strip()
                title = candidate or None
            blocks: list[DocumentBlock] = []
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    blocks.append(
                        DocumentBlock(
                            block_id=f"{content_hash[:12]}_p{idx}",
                            block_type="page_text",
                            text=text,
                            section_path=[],
                            location=SourceLocation(page_start=idx, page_end=idx),
                            order_index=idx - 1,
                        )
                    )
        except (PyPdfError, OSError, ValueError) as exc:
            raise DocumentParsingError(
                f"Failed to parse PDF '{safe_filename}': {exc}",
                details={"filename": safe_filename},
            ) from exc
        return ParsedDocument(
            document_id=f"doc_{content_hash[:16]}",
            content_hash=content_hash,
            source_filename=safe_filename,
            title=title,
            blocks=blocks,
            parser_type="pypdf",
        )

    def _fallback_chunk(self, parsed: ParsedDocument) -> list[DocumentChunk]:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ".", " "],
        )
        chunks: list[DocumentChunk] = []
        chunk_index = 0
        for block in parsed.blocks:
            for piece in splitter.split_text(block.text):
                cleaned = piece.strip()
                if not cleaned:
                    continue
                digest = hashlib.sha256(
                    f"{parsed.document_id}:recursive:{chunk_index}:{cleaned}".encode()
                ).hexdigest()[:24]
                chunks.append(
                    DocumentChunk(
                        chunk_id=digest,
                        document_id=parsed.document_id,
                        document_title=parsed.title,
                        text=cleaned,
                        section_path=block.section_path,
                        source_block_ids=[block.block_id],
                        page_start=block.location.page_start,
                        page_end=block.location.page_end,
                        block_type=block.block_type,
                        token_count=len(cleaned.split()),
                        source_filename=parsed.source_filename,
                        parser_type=parsed.parser_type,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1
        return chunks

    def _purge_document_chunks(self, document_id: str) -> None:
        if self.vector_store is not None and hasattr(self.vector_store, "delete_document"):
            try:
                self.vector_store.delete_document(document_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed purging vector store chunks for %s: %s", document_id, exc)
        if self.bm25_store is not None and hasattr(self.bm25_store, "delete_document"):
            try:
                self.bm25_store.delete_document(document_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed purging BM25 chunks for %s: %s", document_id, exc)

    def _persist_index_manifests(self) -> None:
        if self.fingerprint_manifest is None:
            return
        if self.bm25_store is not None and hasattr(self.bm25_store, "persist_directory"):
            write_index_manifest(self.bm25_store.persist_directory, self.fingerprint_manifest)
        if self.vector_store is not None and hasattr(self.vector_store, "persist_directory"):
            write_index_manifest(self.vector_store.persist_directory, self.fingerprint_manifest)

    def _parse_chunk_and_index(
        self, temp_path: Path, safe_filename: str, content_hash: str
    ) -> UploadResult:
        document_id = f"doc_{content_hash[:16]}"
        parsed = (
            self.parser.parse(temp_path, safe_filename, content_hash)
            if self.parser is not None
            else self._fallback_parse(temp_path, safe_filename, content_hash)
        )
        chunks = (
            self.chunker.chunk(parsed)
            if self.chunker is not None
            else self._fallback_chunk(parsed)
        )
        if not chunks:
            self.registry.mark_failed(
                content_hash=content_hash,
                collection_name=self.collection_name,
                error_message="Extracted document contained zero searchable chunks",
            )
            raise DocumentParsingError(
                f"Document '{safe_filename}' produced zero extractable text chunks",
                details={"filename": safe_filename},
            )

        self.registry.mark_pending(
            document_id=parsed.document_id,
            content_hash=content_hash,
            source_filename=safe_filename,
            title=parsed.title,
            parser_type=parsed.parser_type,
            collection_name=self.collection_name,
            index_fingerprint=self.index_fingerprint,
        )

        # Always purge prior chunks for this document_id before re-indexing to avoid stale fragments
        self._purge_document_chunks(parsed.document_id or document_id)

        try:
            if self.vector_store is not None:
                if hasattr(self.vector_store, "add_chunks"):
                    if self.embedding_service is not None and hasattr(
                        self.embedding_service, "embed_documents"
                    ):
                        embeddings = self.embedding_service.embed_documents(
                            [c.text for c in chunks]
                        )
                        try:
                            self.vector_store.add_chunks(chunks, embeddings=embeddings)
                        except TypeError:
                            self.vector_store.add_chunks(chunks)
                    else:
                        self.vector_store.add_chunks(chunks)
                else:
                    self.vector_store.add_document(chunks)

            if self.bm25_store is not None:
                self.bm25_store.add_chunks(chunks)

            self._persist_index_manifests()

            self.registry.mark_completed(
                document_id=parsed.document_id,
                content_hash=content_hash,
                source_filename=safe_filename,
                title=parsed.title,
                parser_type=parsed.parser_type,
                collection_name=self.collection_name,
                num_chunks=len(chunks),
                index_fingerprint=self.index_fingerprint,
            )
        except Exception as exc:
            # Compensating cleanup ensures partial Chroma/BM25 writes leave zero stale state
            self._purge_document_chunks(parsed.document_id or document_id)
            self.registry.mark_failed(
                content_hash=content_hash,
                collection_name=self.collection_name,
                error_message=str(exc),
            )
            raise

        return UploadResult(
            message="Upload successful",
            filename=safe_filename,
            num_chunks=len(chunks),
            document_id=parsed.document_id,
            content_hash=content_hash,
            duplicate=False,
            parser_type=parsed.parser_type,
            warnings=parsed.warnings,
        )

    async def process_and_index(
        self, file: UploadFile, *, force_reindex: bool = False
    ) -> UploadResult:
        """Validate, safely buffer, serialize concurrent dedup, parse, chunk, and index a PDF."""
        safe_filename = _sanitize_pdf_filename(file.filename)
        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024

        temp_dir = Path(self.settings.temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"{uuid.uuid4().hex}.pdf"

        hasher = hashlib.sha256()
        total_bytes = 0
        checked_magic = False

        try:
            with temp_path.open("wb") as out_file:
                while True:
                    chunk = await file.read(_READ_CHUNK_SIZE)
                    if not chunk:
                        break
                    if not checked_magic:
                        if not chunk[:16].lstrip().startswith(b"%PDF-"):
                            raise InvalidUploadError(
                                "File does not appear to be a valid PDF (%PDF- header missing)",
                                details={"filename": safe_filename},
                            )
                        checked_magic = True
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise FileTooLargeError(
                            f"Uploaded file exceeds {self.settings.max_upload_size_mb} MB limit",
                            details={"max_upload_size_mb": self.settings.max_upload_size_mb},
                        )
                    hasher.update(chunk)
                    out_file.write(chunk)

            if total_bytes == 0:
                raise InvalidUploadError(
                    "Uploaded PDF file is empty",
                    details={"filename": safe_filename},
                )

            content_hash = hasher.hexdigest()
            lock_key = f"{content_hash}:{self.collection_name}"
            doc_lock = self._get_doc_lock(lock_key)

            async with doc_lock:
                existing = self.registry.get_completed_by_hash(
                    content_hash, self.collection_name
                )
                if existing is not None and not force_reindex:
                    logger.info(
                        "Skipping duplicate ingestion for %s (document_id=%s, collection=%s)",
                        safe_filename,
                        existing["document_id"],
                        self.collection_name,
                    )
                    return UploadResult(
                        message="Document already indexed; skipped duplicate ingestion",
                        filename=safe_filename,
                        num_chunks=int(existing["num_chunks"]),
                        document_id=str(existing["document_id"]),
                        content_hash=content_hash,
                        duplicate=True,
                        parser_type=str(existing["parser_type"]),
                        warnings=[],
                    )

                return await asyncio.to_thread(
                    self._parse_chunk_and_index, temp_path, safe_filename, content_hash
                )
        finally:
            temp_path.unlink(missing_ok=True)
