from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import Settings
from app.core.dependencies import (
    get_chat_service,
    get_document_registry,
    get_document_service,
)
from app.core.exceptions import LLMProviderError
from app.generation.abstention import AbstentionPolicy
from app.generation.citation_validator import CitationValidator
from app.generation.context_builder import ContextBuilder
from app.main import app
from app.parsers.pypdf_parser import PyPDFParser
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.document_registry import DocumentRegistry
from app.repositories.vector_store import VectorStoreRepository
from app.retrieval.reranker import NoOpReranker
from app.retrieval.retrievers import (
    DenseRetriever,
    HybridRRFRetriever,
    SparseBM25Retriever,
)
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.llm_provider import LLMResponse

pytestmark = pytest.mark.integration


def _make_pdf_bytes(text: str) -> bytes:
    esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Length "
        + str(len(stream)).encode("ascii")
        + b" >>\nstream\n"
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offs = [0]
    for obj in objs:
        offs.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offs)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offs[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(offs)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(buf)


class _DeterministicHashEmbedder:
    model_name = "hash-16d"
    device = "cpu"
    load_time_ms = 0.0

    @property
    def dimension(self) -> int:
        return 16

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * 16
        for tok in text.lower().split():
            h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
            vec[h % 16] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def unload(self) -> None:
        return None


class _StubLLM:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        if self.fail:
            raise LLMProviderError("Upstream LLM timeout")
        return LLMResponse(
            content="PaperLens uses hybrid retrieval and RRF fusion [C1].",
            model="stub-llm",
            provider="stub",
            prompt_tokens=80,
            completion_tokens=12,
            latency_ms=4.0,
        )


def test_full_upload_retrieve_chat_and_error_contracts(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_persist_dir=str(tmp_path / "bm25"),
        temp_dir=str(tmp_path / "temp"),
        registry_db_path=str(tmp_path / "registry.sqlite3"),
        reranker_enabled=False,
    )
    registry = DocumentRegistry(settings.registry_db_path)
    embedder = _DeterministicHashEmbedder()
    vector_store = VectorStoreRepository(
        settings.chroma_persist_dir,
        collection_name="e2e_test_col",
        expected_dim=16,
        embedding_model="hash-16d",
    )
    bm25_store = BM25IndexRepository(
        settings.bm25_persist_dir,
        collection_name="e2e_test_col",
    )
    doc_service = DocumentService(
        embedding_service=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
        registry=registry,
        parser=PyPDFParser(),
        chunker=StructureAwareTokenChunker(chunk_tokens=256, overlap_tokens=32),
        settings=settings,
        collection_name="e2e_test_col",
    )
    retriever = HybridRRFRetriever(
        dense_retriever=DenseRetriever(embedder, vector_store),
        sparse_retriever=SparseBM25Retriever(bm25_store),
        mode="hybrid",
        rrf_k=60,
    )
    llm = _StubLLM()
    chat_service = ChatService(
        retriever=retriever,
        llm_provider=llm,
        reranker=NoOpReranker(),
        context_builder=ContextBuilder(),
        citation_validator=CitationValidator(),
        abstention_policy=AbstentionPolicy(),
        settings=settings,
    )

    app.dependency_overrides[get_document_registry] = lambda: registry
    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_chat_service] = lambda: chat_service

    pdf_bytes = _make_pdf_bytes(
        "PaperLens combines BGE-M3 dense search with BM25 and Reciprocal Rank Fusion."
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        # 1. Upload real PDF
        up1 = client.post(
            "/upload",
            files={"file": ("paperlens_paper.pdf", BytesIO(pdf_bytes), "application/pdf")},
        )
        assert up1.status_code == 200
        up_data = up1.json()
        assert up_data["num_chunks"] == 1
        assert up_data["duplicate"] is False
        doc_id = up_data["document_id"]

        # 2. Duplicate upload skipped
        up2 = client.post(
            "/upload",
            files={"file": ("paperlens_paper.pdf", BytesIO(pdf_bytes), "application/pdf")},
        )
        assert up2.status_code == 200
        assert up2.json()["duplicate"] is True

        # 3. Health reflects indexed document
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["indexed_documents"] == 1

        # 4. Scoped chat resolves citations cleanly
        chat_ok = client.post(
            "/chat",
            json={"message": "What retrieval fusion does PaperLens use?", "document_id": doc_id},
        )
        assert chat_ok.status_code == 200
        c_data = chat_ok.json()
        assert c_data["type"] == "rag"
        assert c_data["abstained"] is False
        assert c_data["citations"][0]["document_id"] == doc_id
        assert c_data["citations"][0]["page_start"] == 1
        assert "Reciprocal Rank Fusion" in c_data["sources"][0]

        # 5. Scoped query on missing document abstains safely
        chat_empty = client.post(
            "/chat",
            json={"message": "What retrieval fusion?", "document_id": "doc_missing"},
        )
        assert chat_empty.status_code == 200
        assert chat_empty.json()["abstained"] is True
        assert chat_empty.json()["type"] == "insufficient_evidence"

        # 6. Validation error envelope on empty message
        bad_req = client.post("/chat", json={"message": ""})
        assert bad_req.status_code == 422
        assert bad_req.json()["error"]["code"] == "VALIDATION_ERROR"

        # 7. Controlled 502 error envelope when LLM fails
        llm.fail = True
        failed_llm = client.post(
            "/chat",
            json={"message": "What retrieval fusion?", "document_id": doc_id},
        )
        assert failed_llm.status_code == 502
        assert failed_llm.json()["error"]["code"] == "LLM_PROVIDER_ERROR"
