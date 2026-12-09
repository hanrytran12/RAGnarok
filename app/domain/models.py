from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SourceLocation(BaseModel):
    """1-based inclusive PDF page span for a document block or chunk."""

    page_start: int | None = None
    page_end: int | None = None


class DocumentMetadata(BaseModel):
    """Bibliographic or parser-extracted metadata for a scientific document."""

    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    source_url: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentBlock(BaseModel):
    """Normalized structural block extracted in reading order."""

    block_id: str
    block_type: Literal[
        "heading",
        "paragraph",
        "table",
        "figure_caption",
        "formula",
        "abstract",
        "page_text",
    ]
    text: str
    section_path: list[str] = Field(default_factory=list)
    location: SourceLocation = Field(default_factory=SourceLocation)
    order_index: int = 0


class DocumentSection(BaseModel):
    """Hierarchical section node in a parsed scientific paper."""

    section_id: str
    title: str
    level: int
    path: list[str]
    blocks: list[DocumentBlock] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    """Parser-independent normalized representation of a scientific document."""

    document_id: str
    content_hash: str
    source_filename: str
    title: str | None = None
    abstract: str | None = None
    sections: list[DocumentSection] = Field(default_factory=list)
    blocks: list[DocumentBlock] = Field(default_factory=list)
    parser_type: str = "pypdf"
    warnings: list[str] = Field(default_factory=list)
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)


class DocumentChunk(BaseModel):
    """Indexed chunk carrying full structural and provenance metadata."""

    chunk_id: str
    document_id: str
    document_title: str | None = None
    text: str
    section_path: list[str] = Field(default_factory=list)
    source_block_ids: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    block_type: str = "paragraph"
    token_count: int = 0
    source_filename: str = ""
    parser_type: str = "pypdf"
    chunk_index: int = 0


class RetrievedChunk(BaseModel):
    """Chunk annotated with raw scores and ranks across retrieval/rerank stages."""

    chunk: DocumentChunk
    dense_score: float | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    sparse_rank: int | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None
    final_score: float = 0.0
    final_rank: int = 0


class Citation(BaseModel):
    """Traceable citation resolving to a specific chunk supplied in context."""

    citation_id: str
    document_id: str
    document_title: str | None = None
    section_path: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    chunk_id: str
    evidence_text: str


class RetrievalTrace(BaseModel):
    """Diagnostic trace returned alongside RAG responses."""

    retrieval_mode: str
    retrieval_profile: str | None = None
    reranker_enabled: bool
    original_query: str
    translated_query: str | None = None
    rewritten_query: str | None = None
    candidate_count: int = 0
    returned_count: int = 0
    valid_citation_ids: list[str] = Field(default_factory=list)
    invalid_citation_ids: list[str] = Field(default_factory=list)
    response_classification: str | None = None
    citation_repair_attempted: bool = False
    citation_repair_succeeded: bool = False
    citation_repair_latency_ms: float = 0.0
    citation_repair_tokens: int = 0
    top_score: float | None = None
    abstention_threshold: float | None = None
    abstention_profile_id: str | None = None
    abstention_calibrated: bool = False
    abstention_warning: str | None = None
    latencies_ms: dict[str, float] = Field(default_factory=dict)


class ChatTurn(BaseModel):
    """Optional conversational turn for follow-up query rewriting (F11)."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class UploadResult(BaseModel):
    """Result returned by DocumentService.process_and_index."""

    message: str
    filename: str
    num_chunks: int
    document_id: str
    content_hash: str
    duplicate: bool = False
    parser_type: str
    warnings: list[str] = Field(default_factory=list)
