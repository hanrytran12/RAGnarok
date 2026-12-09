from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from app.domain.models import RetrievedChunk

if TYPE_CHECKING:
    from app.repositories.bm25_store import BM25IndexRepository
    from app.repositories.vector_store import VectorStoreRepository
    from app.retrieval.embeddings import EmbeddingProvider


class BaseRetriever(Protocol):
    """Protocol implemented by dense, sparse, and hybrid retrievers."""

    def retrieve(
        self, query: str, k: int, *, document_id: str | None = None
    ) -> list[RetrievedChunk]: ...


class DenseRetriever:
    """Dense vector retriever backed by an EmbeddingProvider and VectorStoreRepository."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStoreRepository,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def retrieve(
        self, query: str, k: int, *, document_id: str | None = None
    ) -> list[RetrievedChunk]:
        query_vec = self.embedding_provider.embed_query(query)
        return self.vector_store.search(query_vec, k=k, document_id=document_id)


class SparseBM25Retriever:
    """Lexical BM25 retriever preserving exact scientific terms and identifiers."""

    def __init__(self, bm25_store: BM25IndexRepository) -> None:
        self.bm25_store = bm25_store

    def retrieve(
        self, query: str, k: int, *, document_id: str | None = None
    ) -> list[RetrievedChunk]:
        return self.bm25_store.search(query, k=k, document_id=document_id)


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse candidate lists by chunk_id using weighted RRF."""
    if top_k <= 0:
        return []

    merged: dict[str, RetrievedChunk] = {}

    for fallback_rank, item in enumerate(dense_results, start=1):
        cid = item.chunk.chunk_id
        rank = item.dense_rank if item.dense_rank is not None else fallback_rank
        contrib = dense_weight / (rrf_k + rank)
        merged[cid] = RetrievedChunk(
            chunk=item.chunk,
            dense_score=item.dense_score,
            dense_rank=rank,
            sparse_score=None,
            sparse_rank=None,
            rrf_score=contrib,
            final_score=contrib,
        )

    for fallback_rank, item in enumerate(sparse_results, start=1):
        cid = item.chunk.chunk_id
        rank = item.sparse_rank if item.sparse_rank is not None else fallback_rank
        contrib = sparse_weight / (rrf_k + rank)
        if cid in merged:
            existing = merged[cid]
            existing.sparse_score = item.sparse_score
            existing.sparse_rank = rank
            new_rrf = (existing.rrf_score or 0.0) + contrib
            existing.rrf_score = new_rrf
            existing.final_score = new_rrf
        else:
            merged[cid] = RetrievedChunk(
                chunk=item.chunk,
                dense_score=None,
                dense_rank=None,
                sparse_score=item.sparse_score,
                sparse_rank=rank,
                rrf_score=contrib,
                final_score=contrib,
            )

    ranked = sorted(
        merged.values(),
        key=lambda r: (
            -(r.rrf_score or 0.0),
            -(r.dense_score or -1.0),
            r.chunk.chunk_id,
        ),
    )[:top_k]

    for idx, item in enumerate(ranked, start=1):
        item.rrf_rank = idx
        item.final_rank = idx

    return ranked


class HybridRRFRetriever:
    """Configurable retriever supporting dense, sparse, or Reciprocal Rank Fusion hybrid mode."""

    def __init__(
        self,
        dense_retriever: BaseRetriever,
        sparse_retriever: BaseRetriever,
        *,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        rrf_k: int = 60,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.mode = mode
        self.rrf_k = rrf_k
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def retrieve(
        self,
        query: str,
        k: int,
        *,
        document_id: str | None = None,
        mode: str | None = None,
    ) -> list[RetrievedChunk]:
        active_mode = mode or self.mode
        if active_mode == "dense":
            return self.dense_retriever.retrieve(query, k, document_id=document_id)
        if active_mode == "sparse":
            return self.sparse_retriever.retrieve(query, k, document_id=document_id)

        dense_cand_k = max(k, self.dense_top_k)
        sparse_cand_k = max(k, self.sparse_top_k)
        dense_results = self.dense_retriever.retrieve(
            query, dense_cand_k, document_id=document_id
        )
        sparse_results = self.sparse_retriever.retrieve(
            query, sparse_cand_k, document_id=document_id
        )
        return reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            top_k=k,
        )

    def retrieve_with_queries(
        self,
        *,
        dense_query: str,
        sparse_query: str,
        k: int,
        document_id: str | None = None,
        mode: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense retrieval on original query and sparse BM25 on translated English query."""
        active_mode = mode or self.mode
        if active_mode == "dense":
            return self.dense_retriever.retrieve(dense_query, k, document_id=document_id)
        if active_mode == "sparse":
            return self.sparse_retriever.retrieve(sparse_query, k, document_id=document_id)

        dense_cand_k = max(k, self.dense_top_k)
        sparse_cand_k = max(k, self.sparse_top_k)
        dense_results = self.dense_retriever.retrieve(
            dense_query, dense_cand_k, document_id=document_id
        )
        sparse_results = self.sparse_retriever.retrieve(
            sparse_query, sparse_cand_k, document_id=document_id
        )
        return reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            top_k=k,
        )
