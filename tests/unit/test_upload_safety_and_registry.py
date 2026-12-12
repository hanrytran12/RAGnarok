from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.dependencies import get_document_registry, get_document_service
from app.domain.models import (
    DocumentBlock,
    DocumentChunk,
    ParsedDocument,
    SourceLocation,
)
from app.main import app
from app.parsers.pypdf_parser import PyPDFParser
from app.repositories.document_registry import DocumentRegistry
from app.services.document_service import DocumentService


class StubParser:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def parse(self, file_path: Path, source_filename: str, content_hash: str) -> ParsedDocument:
        self.calls += 1
        if self.fail:
            raise RuntimeError("simulated parser crash")
        return ParsedDocument(
            document_id=f"doc_{content_hash[:12]}",
            content_hash=content_hash,
            source_filename=source_filename,
            title="Test Scientific Paper",
            blocks=[
                DocumentBlock(
                    block_id="b1",
                    block_type="paragraph",
                    text="Transformer attention mechanism improves translation.",
                    section_path=["1 Introduction"],
                    location=SourceLocation(page_start=1, page_end=1),
                    order_index=0,
                )
            ],
            parser_type="stub_parser",
        )


class StubChunker:
    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                chunk_id=f"{document.document_id}_c0",
                document_id=document.document_id,
                document_title=document.title,
                text="Transformer attention mechanism",
                section_path=["1 Introduction"],
                page_start=1,
                page_end=1,
                block_type="paragraph",
                token_count=4,
                source_filename=document.source_filename,
                parser_type=document.parser_type,
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id=f"{document.document_id}_c1",
                document_id=document.document_id,
                document_title=document.title,
                text="improves translation quality.",
                section_path=["1 Introduction"],
                page_start=1,
                page_end=1,
                block_type="paragraph",
                token_count=4,
                source_filename=document.source_filename,
                parser_type=document.parser_type,
                chunk_index=1,
            ),
        ]


class StubVectorStore:
    def __init__(self) -> None:
        self.indexed_batches: list[list[DocumentChunk]] = []

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        self.indexed_batches.append(chunks)


def _make_service(tmp_path: Path, *, max_mb: int = 1, parser: StubParser | None = None):
    temp_dir = tmp_path / "temp"
    settings = Settings(
        _env_file=None,
        temp_dir=str(temp_dir),
        registry_db_path=str(tmp_path / "registry.sqlite3"),
        max_upload_size_mb=max_mb,
    )
    registry = DocumentRegistry(tmp_path / "registry.sqlite3")
    vector_store = StubVectorStore()
    active_parser = parser or StubParser()
    service = DocumentService(
        vector_store=vector_store,
        registry=registry,
        parser=active_parser,
        chunker=StubChunker(),
        settings=settings,
        collection_name="test_collection",
    )
    return service, temp_dir, registry, vector_store, active_parser


@pytest.fixture
def client_with_service(tmp_path: Path):
    service, temp_dir, registry, vector_store, parser = _make_service(tmp_path, max_mb=1)
    app.dependency_overrides[get_document_service] = lambda: service
    app.dependency_overrides[get_document_registry] = lambda: registry
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, temp_dir, registry, vector_store, parser
    app.dependency_overrides.clear()


def test_upload_rejects_path_traversal_and_non_pdf_magic_bytes(client_with_service):
    client, temp_dir, _, _, _ = client_with_service

    # Non-PDF extension
    resp_txt = client.post(
        "/upload",
        files={"file": ("notes.txt", BytesIO(b"%PDF-1.4 fake"), "text/plain")},
    )
    assert resp_txt.status_code == 400
    assert resp_txt.json()["error"]["code"] == "INVALID_UPLOAD"

    # Path traversal name with invalid magic bytes
    resp_fake_pdf = client.post(
        "/upload",
        files={"file": ("../../evil.pdf", BytesIO(b"not actually a pdf"), "application/pdf")},
    )
    assert resp_fake_pdf.status_code == 400
    assert resp_fake_pdf.json()["error"]["code"] == "INVALID_UPLOAD"
    assert not temp_dir.exists() or list(temp_dir.iterdir()) == []

    # Path traversal name with valid PDF header gets sanitized to basename only
    resp_ok = client.post(
        "/upload",
        files={"file": ("../../paper.pdf", BytesIO(b"%PDF-1.4\n1 0 obj\n%%EOF"), "application/pdf")},
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["filename"] == "paper.pdf"
    assert body["num_chunks"] == 2
    assert list(temp_dir.iterdir()) == []


def test_upload_rejects_oversized_and_empty_file(client_with_service):
    client, temp_dir, _, _, _ = client_with_service

    # Empty file
    resp_empty = client.post(
        "/upload",
        files={"file": ("empty.pdf", BytesIO(b""), "application/pdf")},
    )
    assert resp_empty.status_code == 400
    assert resp_empty.json()["error"]["code"] == "INVALID_UPLOAD"

    # Oversized (> 1 MB configured in fixture)
    oversized_bytes = b"%PDF-1.4\n" + (b"A" * (1024 * 1024 + 512))
    resp_large = client.post(
        "/upload",
        files={"file": ("huge.pdf", BytesIO(oversized_bytes), "application/pdf")},
    )
    assert resp_large.status_code == 413
    assert resp_large.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert not temp_dir.exists() or list(temp_dir.iterdir()) == []


def test_upload_cleans_temp_file_on_failure(tmp_path: Path):
    service, temp_dir, _, _, _ = _make_service(tmp_path, parser=StubParser(fail=True))
    app.dependency_overrides[get_document_service] = lambda: service
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/upload",
                files={"file": ("broken.pdf", BytesIO(b"%PDF-1.4\nbroken"), "application/pdf")},
            )
        assert resp.status_code == 500
        assert resp.json()["error"]["code"] == "INTERNAL_ERROR"
        assert list(temp_dir.iterdir()) == []
    finally:
        app.dependency_overrides.clear()


def test_upload_corrupt_pdf_returns_422_and_cleans_temp_file(tmp_path: Path):
    service, temp_dir, _, _, _ = _make_service(tmp_path, parser=PyPDFParser())
    app.dependency_overrides[get_document_service] = lambda: service
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/upload",
                files={"file": ("corrupt.pdf", BytesIO(b"%PDF-1.4\nbroken"), "application/pdf")},
            )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "DOCUMENT_PARSING_ERROR"
        assert list(temp_dir.iterdir()) == []
    finally:
        app.dependency_overrides.clear()


def test_duplicate_document_hash_skips_reindex_unless_forced(client_with_service):
    client, _, registry, vector_store, parser = client_with_service
    pdf_bytes = b"%PDF-1.4\n%unique content for dedup test\n%%EOF"

    first = client.post(
        "/upload",
        files={"file": ("paper.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert first.status_code == 200
    b1 = first.json()
    assert b1["duplicate"] is False
    assert b1["num_chunks"] == 2
    assert parser.calls == 1
    assert len(vector_store.indexed_batches) == 1

    # Second upload of same bytes -> skipped in same collection
    second = client.post(
        "/upload",
        files={"file": ("renamed_copy.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert second.status_code == 200
    b2 = second.json()
    assert b2["duplicate"] is True
    assert b2["document_id"] == b1["document_id"]
    assert b2["num_chunks"] == 2
    assert parser.calls == 1

    # Force reindex -> runs again
    forced = client.post(
        "/upload?force_reindex=true",
        files={"file": ("paper.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert forced.status_code == 200
    assert forced.json()["duplicate"] is False
    assert parser.calls == 2
    assert len(vector_store.indexed_batches) == 2

    # Different collection in registry is NOT treated as duplicate
    assert registry.get_by_hash(b1["content_hash"], "other_collection") is None
    assert registry.count_documents() == 1


def test_health_endpoint_contract(client_with_service):
    client, _, _, _, _ = client_with_service
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json() == {"message": "Welcome to PaperLens API"}

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    data = health_resp.json()
    assert data["status"] == "ok"
    assert "app_version" in data
    assert "embedding_model_name" in data
    assert "retrieval_mode" in data
    assert "reranker_enabled" in data
    assert "llm_provider" in data
    assert "indexed_documents" in data
