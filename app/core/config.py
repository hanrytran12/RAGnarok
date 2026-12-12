from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized typed application configuration loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "PaperLens API"
    app_version: str = "0.2.0"

    # Storage & cache paths (default inside workspace/D: to avoid filling C:)
    chroma_persist_dir: str = "chroma_db"
    bm25_persist_dir: str = "bm25_index"
    temp_dir: str = "temp_uploads"
    registry_db_path: str = "data/registry.sqlite3"
    hf_home: str = str(Path(__file__).resolve().parents[2] / ".cache" / "hf")
    torch_home: str = str(Path(__file__).resolve().parents[2] / ".cache" / "torch")
    hf_hub_disable_symlinks_warning: str = "1"

    # Upload guardrails
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)

    # Scientific PDF parsing (F03)
    parser_backend: Literal["docling", "pypdf"] = "docling"
    docling_enable_ocr: bool = False
    parser_fallback_to_pypdf: bool = True

    # Chunking (F04)
    chunking_strategy: Literal["structure_aware", "recursive"] = "structure_aware"
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)
    structure_chunk_tokens: int = Field(default=512, ge=64, le=4096)
    structure_chunk_overlap_tokens: int = Field(default=64, ge=0, le=1024)

    # Embeddings (F05)
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_device: Literal["auto", "cuda", "cpu"] = "auto"
    embedding_batch_size: int = Field(default=8, ge=1, le=256)
    embedding_use_fp16: bool = True

    # Retrieval & RRF (F06)
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    dense_top_k: int = Field(default=20, ge=1, le=200)
    sparse_top_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    rrf_dense_weight: float = Field(default=1.0, ge=0.0)
    rrf_sparse_weight: float = Field(default=1.0, ge=0.0)
    final_top_k: int = Field(default=5, ge=1, le=50)
    min_evidence_score: float | None = None
    abstention_profile_id: str | None = None
    abstention_profiles_path: str = "configs/abstention_profiles.json"

    # Reranker (F07)
    reranker_enabled: bool = True
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: Literal["auto", "cuda", "cpu"] = "auto"
    reranker_batch_size: int = Field(default=8, ge=1, le=128)
    reranker_max_length: int = Field(default=512, ge=64, le=2048)
    reranker_use_fp16: bool = True
    reranker_top_k: int = Field(default=5, ge=1, le=50)

    # Retrieval profile (R08 optional)
    retrieval_profile: Literal[
        "custom",
        "auto_language",
        "english_hybrid_rerank",
        "multilingual_dense",
        "vietnamese_en",
        "fast_bm25",
    ] = "custom"

    # LLM Dual Provider & Citation Grounding (F08 / R05)
    llm_provider: Literal["openai_compatible", "ollama"] = "openai_compatible"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    openai_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    openai_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    max_context_tokens: int = Field(default=3000, ge=256, le=32000)
    max_model_input_tokens: int = Field(default=6000, ge=512, le=128000)
    enable_citation_repair: bool = True
    max_citation_repair_attempts: int = Field(default=1, ge=0, le=1)

    # P1 optional flags (F10 / F11)
    enable_query_translation: bool = False
    enable_query_rewrite: bool = False

    # Logging
    log_level: str = "INFO"

    @field_validator("min_evidence_score", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value):
        if value == "" or value is None:
            return None
        return value

    @model_validator(mode="after")
    def _validate_chunking_bounds(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly smaller than chunk_size ({self.chunk_size})"
            )
        if self.structure_chunk_overlap_tokens >= self.structure_chunk_tokens:
            raise ValueError(
                f"structure_chunk_overlap_tokens ({self.structure_chunk_overlap_tokens}) "
                f"must be strictly smaller than structure_chunk_tokens ({self.structure_chunk_tokens})"
            )
        return self

    def resolve_api_key(self) -> str | None:
        """Return explicit OPENAI_API_KEY or fall back to GEMINI_API_KEY."""
        return self.openai_api_key or self.gemini_api_key

    def resolve_device(self, configured: Literal["auto", "cuda", "cpu"]) -> str:
        """Resolve 'auto' to 'cuda' if torch reports CUDA availability, else 'cpu'."""
        if configured in ("cuda", "cpu"):
            return configured
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except (ImportError, RuntimeError):
            return "cpu"

    def apply_cache_env(self) -> None:
        """Pin HuggingFace and PyTorch cache directories unless already set in process env."""
        os.environ.setdefault("HF_HOME", self.hf_home)
        os.environ.setdefault("TORCH_HOME", self.torch_home)
        os.environ.setdefault(
            "HF_HUB_DISABLE_SYMLINKS_WARNING",
            self.hf_hub_disable_symlinks_warning,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance and ensure local cache env vars are applied."""
    settings = Settings()
    settings.apply_cache_env()
    return settings


# Backward-compatible module constants
_legacy_settings = get_settings()
CHROMA_PERSIST_DIR = _legacy_settings.chroma_persist_dir
EMBEDDING_MODEL_NAME = _legacy_settings.embedding_model_name
CHUNK_SIZE = _legacy_settings.chunk_size
CHUNK_OVERLAP = _legacy_settings.chunk_overlap
TEMP_DIR = _legacy_settings.temp_dir
