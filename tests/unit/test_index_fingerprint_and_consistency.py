from __future__ import annotations

import asyncio
import sqlite3
from io import BytesIO
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import DocumentParsingError
from app.core.index_fingerprint import (
    compute_index_fingerprint,
    read_index_manifest,
    write_index_manifest,
)
from app.domain.models import (
    DocumentBlock,
    DocumentChunk,
    ParsedDocument,
    SourceLocation,
)
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.document_registry import DocumentRegistry
from app.services.document_service import DocumentService


def test_index_fingerprint_ignores_secrets_and_isolates_chunk_sizes(tmp_path: Path):
    s_512 = Settings(
        _env_file=None,
        chroma_persist_dir=str(tmp_path / "a"),
        gemini_api_key="secret-1",
        structure_chunk_tokens=512,
        structure_chunk_overlap_tokens=64,
    )
    s_512_diff_secret = Settings(
        _env_file=None,
        chroma_persist_dir=str(tmp_path / "b"),
        gemini_api_key="secret-2",
        structure_chunk_tokens=512,
        structure_chunk_overlap_tokens=64,
    )
    s_256 = Settings(
        _env_file=None,
        structure_chunk_tokens=256,
        structure_chunk_overlap_tokens=32,
    )

    fp_a = compute_index_fingerprint(s_512, embedding_dim=1024)
    fp_b = compute_index_fingerprint(s_512_diff_secret, embedding_dim=1024)
    fp_256 = compute_index_fingerprint(s_256, embedding_dim=1024)

    assert fp_a.fingerprint == fp_b.fingerprint
    assert fp_a.fingerprint != fp_256.fingerprint
    assert "secret" not in fp_a.model_dump_json()
    assert str(tmp_path) not in fp_a.model_dump_json()

    manifest_path = write_index_manifest(tmp_path / "index", fp_a)
    loaded = read_index_manifest(manifest_path.parent)
    assert loaded is not None
    assert loaded.fingerprint == fp_a.fingerprint


def test_registry_legacy_migration_and_pending_failed_states(tmp_path: Path):
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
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
            CREATE TABLE index_records (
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

    reg = DocumentRegistry(db_path)
    reg.mark_pending(
        document_id="doc_1",
        content_hash="hash_1",
        source_filename="a.pdf",
        title="Paper A",
        parser_type="docling",
        collection_name="col_1",
        index_fingerprint="fp_1",
    )
    assert reg.get_completed_by_hash("hash_1", "col_1") is None

    reg.mark_failed(content_hash="hash_1", collection_name="col_1", error_message="BM25 crash")
    assert reg.get_completed_by_hash("hash_1", "col_1") is None

    reg.mark_completed(
        document_id="doc_1",
        content_hash="hash_1",
        source_filename="a.pdf",
        title="Paper A",
        parser_type="docling",
        collection_name="col_1",
        num_chunks=5,
        index_fingerprint="fp_1",
    )
    rec = reg.get_completed_by_hash("hash_1", "col_1")
    assert rec is not None and rec["status"] == "completed" and rec["num_chunks"] == 5


class _MemVectorStore:
    def __init__(self) -> None:
        self.collection_name = "test_fp_col"
        self.chunks_by_doc: dict[str, list[DocumentChunk]] = {}
        self.deleted_docs: list[str] = []

    def add_chunks(self, chunks: list[DocumentChunk], embeddings=None) -> None:
        for c in chunks:
            self.chunks_by_doc.setdefault(c.document_id, []).append(c)

    def delete_document(self, document_id: str) -> None:
        self.deleted_docs.append(document_id)
        self.chunks_by_doc.pop(document_id, None)


class _DummyUpload:
    def __init__(self, filename: str, data: bytes) -> None:
        self.filename = filename
        self._buf = BytesIO(data)

    async def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)


async def test_reindex_purges_old_chunks_partial_failure_rolls_back_and_concurrent_dedup(
    tmp_path: Path,
):
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\n%%EOF"
    settings = Settings(_env_file=None, temp_dir=str(tmp_path / "tmp"), registry_db_path=str(tmp_path / "reg.sqlite3"))

    class _VersionedParser:
        def __init__(self) -> None:
            self.version = 1
            self.calls = 0

        def parse(self, file_path: Path, source_filename: str, content_hash: str) -> ParsedDocument:
            self.calls += 1
            return ParsedDocument(
                document_id=f"doc_{content_hash[:16]}",
                content_hash=content_hash,
                source_filename=source_filename,
                title="Title",
                blocks=[
                    DocumentBlock(
                        block_id=f"b_{self.version}_{idx}",
                        block_type="paragraph",
                        text=(
                            ("obsoletequantumalpha" if idx == 0 else "obsoletequantumbeta")
                            if self.version == 1
                            else ("freshphotonicsgamma" if idx == 0 else "freshphotonicsdelta")
                        ),
                        location=SourceLocation(page_start=1, page_end=1),
                    )
                    for idx in range(2 if self.version == 1 else 1)
                ],
                parser_type="stub",
            )

    class _SimpleChunker:
        def chunk(self, doc: ParsedDocument) -> list[DocumentChunk]:
            return [
                DocumentChunk(
                    chunk_id=f"{doc.document_id}_{b.block_id}",
                    document_id=doc.document_id,
                    text=b.text,
                    chunk_index=idx,
                )
                for idx, b in enumerate(doc.blocks)
            ]

    class _FailingBM25Once(BM25IndexRepository):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.fail_next = False

        def add_chunks(self, chunks: list[DocumentChunk]) -> None:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("Disk write failure in BM25")
            super().add_chunks(chunks)

    vstore = _MemVectorStore()
    bstore = _FailingBM25Once(tmp_path / "bm25", collection_name="test_fp_col")
    reg = DocumentRegistry(tmp_path / "reg.sqlite3")
    parser = _VersionedParser()

    svc = DocumentService(
        vector_store=vstore,
        bm25_store=bstore,
        registry=reg,
        parser=parser,
        chunker=_SimpleChunker(),
        settings=settings,
        collection_name="test_fp_col",
        index_fingerprint="fp_v1",
    )

    # 1. Partial failure during BM25 write MUST roll back Chroma and mark registry failed
    bstore.fail_next = True
    with pytest.raises(RuntimeError, match="BM25"):
        await svc.process_and_index(_DummyUpload("paper.pdf", pdf_bytes))  # type: ignore[arg-type]
    assert vstore.chunks_by_doc == {}
    assert bstore.count() == 0

    # 2. Retry succeeds and registers completed; concurrent identical upload waits and hits dedup
    r1, r2 = await asyncio.gather(
        svc.process_and_index(_DummyUpload("paper.pdf", pdf_bytes)),  # type: ignore[arg-type]
        svc.process_and_index(_DummyUpload("paper.pdf", pdf_bytes)),  # type: ignore[arg-type]
    )
    assert {r1.duplicate, r2.duplicate} == {False, True}
    assert len(vstore.chunks_by_doc[r1.document_id]) == 2
    assert bstore.count() == 2

    # 3. Force reindex with new chunk structure deletes old stale chunks!
    parser.version = 2
    r3 = await svc.process_and_index(_DummyUpload("paper.pdf", pdf_bytes), force_reindex=True)  # type: ignore[arg-type]
    assert r3.num_chunks == 1
    assert len(vstore.chunks_by_doc[r3.document_id]) == 1
    assert bstore.count() == 1
    assert bstore.search("obsoletequantumalpha", k=5) == []
    assert len(bstore.search("freshphotonicsgamma", k=5)) == 1


async def test_empty_parsed_doc_raises_422_and_invalid_chunk_overlap_rejected(tmp_path: Path):
    class _EmptyParser:
        def parse(self, file_path: Path, source_filename: str, content_hash: str) -> ParsedDocument:
            return ParsedDocument(
                document_id=f"doc_{content_hash[:16]}",
                content_hash=content_hash,
                source_filename=source_filename,
                blocks=[],
                parser_type="pypdf",
            )

    class _EmptyChunker:
        def chunk(self, doc: ParsedDocument) -> list[DocumentChunk]:
            return []

    svc = DocumentService(
        registry=DocumentRegistry(tmp_path / "r.sqlite3"),
        parser=_EmptyParser(),
        chunker=_EmptyChunker(),
        settings=Settings(_env_file=None, temp_dir=str(tmp_path / "t"), registry_db_path=str(tmp_path / "r.sqlite3")),
    )
    with pytest.raises(DocumentParsingError):
        await svc.process_and_index(_DummyUpload("blank.pdf", b"%PDF-1.4\n%%EOF"))  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=500, chunk_overlap=500)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, structure_chunk_tokens=256, structure_chunk_overlap_tokens=256)
