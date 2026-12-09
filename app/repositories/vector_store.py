from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import chromadb

from app.core.exceptions import EmbeddingMismatchError
from app.domain.models import DocumentChunk, RetrievedChunk

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("_", value.lower()).strip("_")
    return slug or "default"


def collection_name_for(
    embedding_model: str,
    expected_dim: int,
    chunking_strategy: str,
    config_fingerprint: str | None = None,
) -> str:
    """Build a deterministic Chroma-compliant collection name isolating model/dim/strategy/fingerprint."""
    model_slug = _slugify(embedding_model)
    strat_slug = _slugify(chunking_strategy)
    base = f"rag_{model_slug}_{expected_dim}_{strat_slug}"
    if config_fingerprint:
        fp_short = _slugify(config_fingerprint)[:10]
        base = f"{base}_{fp_short}"
    if len(base) <= 63:
        return base
    suffix = hashlib.sha256(base.encode()).hexdigest()[:8]
    return f"{base[:54].rstrip('_')}_{suffix}"


def _serialize_metadata(chunk: DocumentChunk) -> dict[str, Any]:
    return {
        "document_id": chunk.document_id,
        "document_title": chunk.document_title or "",
        "section_path_json": json.dumps(chunk.section_path, ensure_ascii=False),
        "source_block_ids_json": json.dumps(chunk.source_block_ids, ensure_ascii=False),
        "page_start": chunk.page_start if chunk.page_start is not None else -1,
        "page_end": chunk.page_end if chunk.page_end is not None else -1,
        "block_type": chunk.block_type,
        "token_count": int(chunk.token_count),
        "source_filename": chunk.source_filename,
        "parser_type": chunk.parser_type,
        "chunk_index": int(chunk.chunk_index),
    }


def _deserialize_chunk(
    chunk_id: str, text: str, metadata: dict[str, Any]
) -> DocumentChunk:
    raw_section = metadata.get("section_path_json")
    section_path = json.loads(raw_section) if raw_section else []
    raw_blocks = metadata.get("source_block_ids_json")
    source_block_ids = json.loads(raw_blocks) if raw_blocks else []
    page_start = int(metadata.get("page_start", -1))
    page_end = int(metadata.get("page_end", -1))
    title = str(metadata.get("document_title") or "").strip() or None

    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=str(metadata.get("document_id", "")),
        document_title=title,
        text=text,
        section_path=section_path,
        source_block_ids=source_block_ids,
        page_start=page_start if page_start >= 0 else None,
        page_end=page_end if page_end >= 0 else None,
        block_type=str(metadata.get("block_type", "paragraph")),
        token_count=int(metadata.get("token_count", 0)),
        source_filename=str(metadata.get("source_filename", "")),
        parser_type=str(metadata.get("parser_type", "pypdf")),
        chunk_index=int(metadata.get("chunk_index", 0)),
    )


class VectorStoreRepository:
    """Native ChromaDB vector repository with cosine similarity and dimension isolation."""

    def __init__(
        self,
        persist_directory: str | Path,
        *,
        collection_name: str = "rag_default",
        expected_dim: int | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.expected_dim = expected_dim
        self.embedding_model = embedding_model

        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        col_meta: dict[str, Any] = {"hnsw:space": "cosine"}
        if expected_dim is not None:
            col_meta["expected_dim"] = int(expected_dim)
        if embedding_model:
            col_meta["embedding_model"] = embedding_model

        self.collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=col_meta,
        )

        existing_meta = self.collection.metadata or {}
        stored_dim = existing_meta.get("expected_dim")
        if (
            stored_dim is not None
            and expected_dim is not None
            and int(stored_dim) != int(expected_dim)
        ):
            raise EmbeddingMismatchError(
                f"Collection '{self.collection_name}' expects dimension {stored_dim}, "
                f"got {expected_dim}",
                details={
                    "collection_name": self.collection_name,
                    "stored_dim": int(stored_dim),
                    "requested_dim": int(expected_dim),
                },
            )
        if self.expected_dim is None and stored_dim is not None:
            self.expected_dim = int(stored_dim)

    def _validate_vector_dim(self, vector: list[float]) -> None:
        actual = len(vector)
        if self.expected_dim is None:
            self.expected_dim = actual
            return
        if actual != self.expected_dim:
            raise EmbeddingMismatchError(
                f"Embedding dimension mismatch for collection '{self.collection_name}': "
                f"expected {self.expected_dim}, got {actual}",
                details={
                    "collection_name": self.collection_name,
                    "expected_dim": self.expected_dim,
                    "actual_dim": actual,
                },
            )

    def add_chunks(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise EmbeddingMismatchError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})"
            )
        for vec in embeddings:
            self._validate_vector_dim(vec)

        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[_serialize_metadata(c) for c in chunks],
        )

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        *,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        self._validate_vector_dim(query_embedding)
        total = self.collection.count()
        if total == 0 or k <= 0:
            return []

        where = {"document_id": document_id} if document_id else None
        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for rank_idx, (cid, doc_text, meta, dist) in enumerate(
            zip(ids, docs, metas, distances, strict=True), start=1
        ):
            # Chroma cosine space returns distance = 1.0 - cosine_similarity
            similarity = 1.0 - float(dist)
            chunk = _deserialize_chunk(cid, doc_text, meta or {})
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=similarity,
                    dense_rank=rank_idx,
                    final_score=similarity,
                    final_rank=rank_idx,
                )
            )
        return results

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return int(self.collection.count())
