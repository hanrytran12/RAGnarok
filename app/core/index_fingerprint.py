from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.core.config import Settings
from app.retrieval.embeddings import _KNOWN_EMBEDDING_DIMS

INDEX_SCHEMA_VERSION = "2.0"
CHUNK_TOKENIZER_ID = "cl100k_base"
SPARSE_TOKENIZER_ID = "scientific_tokenize_v1"


def _installed_package_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class IndexConfigFingerprint(BaseModel):
    """Canonical fingerprint of all settings materially affecting index content."""

    index_schema_version: str = INDEX_SCHEMA_VERSION
    parser_backend: str
    parser_version: str
    docling_enable_ocr: bool
    parser_fallback_to_pypdf: bool
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    structure_chunk_tokens: int
    structure_chunk_overlap_tokens: int
    chunk_tokenizer: str = CHUNK_TOKENIZER_ID
    embedding_model_name: str
    embedding_revision: str | None = None
    embedding_dim: int | None = None
    embedding_normalize: bool = True
    similarity_metric: str = "cosine"
    sparse_tokenizer: str = SPARSE_TOKENIZER_ID
    fingerprint: str = ""
    short_hash: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "index_schema_version": self.index_schema_version,
            "parser_backend": self.parser_backend,
            "parser_version": self.parser_version,
            "docling_enable_ocr": self.docling_enable_ocr,
            "parser_fallback_to_pypdf": self.parser_fallback_to_pypdf,
            "chunking_strategy": self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "structure_chunk_tokens": self.structure_chunk_tokens,
            "structure_chunk_overlap_tokens": self.structure_chunk_overlap_tokens,
            "chunk_tokenizer": self.chunk_tokenizer,
            "embedding_model_name": self.embedding_model_name,
            "embedding_revision": self.embedding_revision,
            "embedding_dim": self.embedding_dim,
            "embedding_normalize": self.embedding_normalize,
            "similarity_metric": self.similarity_metric,
            "sparse_tokenizer": self.sparse_tokenizer,
        }


def compute_index_fingerprint(
    settings: Settings,
    *,
    embedding_dim: int | None = None,
    embedding_revision: str | None = None,
    embedding_normalize: bool = True,
) -> IndexConfigFingerprint:
    """Compute a deterministic SHA-256 fingerprint excluding secrets and user file paths."""
    parser_dist = "docling" if settings.parser_backend == "docling" else "pypdf"
    parser_ver = _installed_package_version(parser_dist)
    resolved_dim = (
        embedding_dim
        if embedding_dim is not None
        else _KNOWN_EMBEDDING_DIMS.get(settings.embedding_model_name)
    )

    fp_obj = IndexConfigFingerprint(
        parser_backend=settings.parser_backend,
        parser_version=parser_ver,
        docling_enable_ocr=settings.docling_enable_ocr,
        parser_fallback_to_pypdf=settings.parser_fallback_to_pypdf,
        chunking_strategy=settings.chunking_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        structure_chunk_tokens=settings.structure_chunk_tokens,
        structure_chunk_overlap_tokens=settings.structure_chunk_overlap_tokens,
        embedding_model_name=settings.embedding_model_name,
        embedding_revision=embedding_revision,
        embedding_dim=resolved_dim,
        embedding_normalize=embedding_normalize,
    )
    canonical_json = json.dumps(fp_obj.canonical_payload(), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return fp_obj.model_copy(update={"fingerprint": digest, "short_hash": digest[:12]})


def write_index_manifest(
    index_dir: str | Path, fingerprint: IndexConfigFingerprint
) -> Path:
    """Write inspectable index_manifest.json into an index persistence directory."""
    target_dir = Path(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / "index_manifest.json"
    manifest_path.write_text(fingerprint.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path


def read_index_manifest(index_dir: str | Path) -> IndexConfigFingerprint | None:
    """Read index_manifest.json if present."""
    manifest_path = Path(index_dir) / "index_manifest.json"
    if not manifest_path.exists():
        return None
    return IndexConfigFingerprint.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
