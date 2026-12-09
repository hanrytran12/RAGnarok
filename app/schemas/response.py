from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain.models import Citation, RetrievalTrace


class UploadResponse(BaseModel):
    """Backward-compatible PDF upload response with provenance and dedup status."""

    message: str
    filename: str
    num_chunks: int
    document_id: str
    content_hash: str
    duplicate: bool = False
    parser_type: str
    warnings: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Backward-compatible RAG answer response with citations and retrieval diagnostics."""

    answer: str
    sources: list[str] = Field(default_factory=list)
    type: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    retrieval_metadata: RetrievalTrace | None = None


class HealthResponse(BaseModel):
    """Service status and active pipeline configuration snapshot."""

    status: str = "ok"
    app_version: str
    parser_backend: str
    chunking_strategy: str
    embedding_model_name: str
    retrieval_mode: str
    reranker_enabled: bool
    reranker_model_name: str
    llm_provider: str
    device: str
    indexed_documents: int
    collection_name: str | None = None
    index_fingerprint: str | None = None
    retrieval_profile: str | None = None
