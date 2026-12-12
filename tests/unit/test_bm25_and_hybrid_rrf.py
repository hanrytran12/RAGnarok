from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.domain.models import DocumentChunk, RetrievedChunk
from app.repositories.bm25_store import BM25IndexRepository
from app.retrieval.retrievers import (
    HybridRRFRetriever,
    SparseBM25Retriever,
    reciprocal_rank_fusion,
)
from app.retrieval.tokenizer import scientific_tokenize


def _chunk(cid: str, doc_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        document_id=doc_id,
        document_title=f"Paper {doc_id}",
        text=text,
        section_path=["Experiments"],
        page_start=1,
        page_end=1,
        block_type="paragraph",
        token_count=len(text.split()),
        source_filename=f"{doc_id}.pdf",
        parser_type="docling",
        chunk_index=0,
    )


def test_scientific_tokenizer_preserves_hyphens_acronyms_and_model_versions():
    text = (
        "Using BGE-M3 and all-MiniLM-L6-v2 with cross-encoder reranking "
        "improved F1-score over GPT-4o and Qwen3 on QASPER v0.3 (nDCG@5, RRF). "
        "Hỗ trợ truy xuất tiếng Việt."
    )
    tokens = scientific_tokenize(text)
    assert "bge-m3" in tokens
    assert "all-minilm-l6-v2" in tokens
    assert "cross-encoder" in tokens
    assert "f1-score" in tokens
    assert "gpt-4o" in tokens
    assert "qwen3" in tokens
    assert "v0.3" in tokens
    assert "rrf" in tokens
    assert "ndcg@5" in tokens or ("ndcg" in tokens and "5" in tokens)
    assert "việt" in tokens


def test_bm25_document_scoped_and_single_chunk_no_zero_idf_crash(tmp_path: Path):
    repo = BM25IndexRepository(persist_directory=tmp_path / "bm25", collection_name="test_bm25")
    repo.add_chunks(
        [
            _chunk("c1", "doc_single", "BGE-M3 hybrid retrieval achieves strong recall on QASPER."),
            _chunk("c2", "doc_multi", "BM25 excels on exact model identifiers such as Qwen3."),
            _chunk("c3", "doc_multi", "Cross-encoder reranking scores query document pairs."),
        ]
    )

    # Single-chunk document-scoped query must not suffer negative/zero IDF collapse
    single_res = repo.search("BGE-M3 QASPER recall", k=5, document_id="doc_single")
    assert len(single_res) == 1
    assert single_res[0].chunk.chunk_id == "c1"
    assert single_res[0].sparse_score is not None
    assert single_res[0].sparse_score > 0.0
    assert single_res[0].sparse_rank == 1

    # Multi-doc scoped filter
    multi_res = repo.search("Qwen3", k=5, document_id="doc_multi")
    assert len(multi_res) >= 1
    assert all(r.chunk.document_id == "doc_multi" for r in multi_res)
    assert multi_res[0].chunk.chunk_id == "c2"


def test_bm25_empty_index_and_missing_doc_return_empty_list(tmp_path: Path):
    repo = BM25IndexRepository(persist_directory=tmp_path / "bm25", collection_name="empty_bm25")
    assert repo.search("anything", k=5) == []

    repo.add_chunks([_chunk("c1", "doc_A", "Some content about RAG.")])
    assert repo.search("RAG", k=5, document_id="doc_nonexistent") == []


def test_bm25_persists_and_reloads_from_json(tmp_path: Path):
    bm25_dir = tmp_path / "bm25"
    repo1 = BM25IndexRepository(persist_directory=bm25_dir, collection_name="persisted")
    repo1.add_chunks(
        [
            _chunk("c1", "doc_1", "Reciprocal Rank Fusion merges ranked lists."),
            _chunk("c2", "doc_1", "Cosine similarity measures normalized embeddings."),
        ]
    )

    repo2 = BM25IndexRepository(persist_directory=bm25_dir, collection_name="persisted")
    results = repo2.search("Reciprocal Rank Fusion", k=2)
    assert len(results) >= 1
    assert results[0].chunk.chunk_id == "c1"


def test_rrf_merges_by_chunk_id_and_preserves_raw_scores_and_ranks():
    c1 = _chunk("c1", "doc_1", "Both dense and sparse")
    c2 = _chunk("c2", "doc_1", "Dense only")
    c3 = _chunk("c3", "doc_1", "Sparse only")

    dense_results = [
        RetrievedChunk(chunk=c2, dense_score=0.92, dense_rank=1, final_score=0.92, final_rank=1),
        RetrievedChunk(chunk=c1, dense_score=0.81, dense_rank=2, final_score=0.81, final_rank=2),
    ]
    sparse_results = [
        RetrievedChunk(chunk=c1, sparse_score=4.5, sparse_rank=1, final_score=4.5, final_rank=1),
        RetrievedChunk(chunk=c3, sparse_score=2.1, sparse_rank=2, final_score=2.1, final_rank=2),
    ]

    fused = reciprocal_rank_fusion(dense_results, sparse_results, rrf_k=60, top_k=3)
    assert fused[0].chunk.chunk_id == "c1"
    expected_c1 = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert fused[0].rrf_score == pytest.approx(expected_c1, rel=1e-6)
    assert fused[0].dense_rank == 2
    assert fused[0].dense_score == pytest.approx(0.81)
    assert fused[0].sparse_rank == 1
    assert fused[0].sparse_score == pytest.approx(4.5)
    assert fused[0].rrf_rank == 1

    # c2 (dense rank 1) and c3 (sparse rank 2) keep their single-branch metadata cleanly
    by_id = {item.chunk.chunk_id: item for item in fused}
    assert by_id["c2"].sparse_rank is None
    assert by_id["c3"].dense_rank is None


def test_hybrid_retriever_supports_dense_sparse_and_hybrid_modes(tmp_path: Path):
    c1 = _chunk("c1", "doc_1", "Sparse exact match for Qwen3-8B")
    c2 = _chunk("c2", "doc_1", "Dense semantic match")

    class StubDense:
        def __init__(self) -> None:
            self.calls = 0

        def retrieve(self, query: str, k: int, *, document_id: str | None = None):
            self.calls += 1
            return [
                RetrievedChunk(
                    chunk=c2, dense_score=0.9, dense_rank=1, final_score=0.9, final_rank=1
                )
            ]

    bm25_repo = BM25IndexRepository(persist_directory=tmp_path / "bm25", collection_name="mode_test")
    bm25_repo.add_chunks([c1, c2])
    sparse = SparseBM25Retriever(bm25_repo)
    dense = StubDense()

    # Dense-only
    r_dense = HybridRRFRetriever(dense_retriever=dense, sparse_retriever=sparse, mode="dense")
    out_dense = r_dense.retrieve("Qwen3-8B", k=2)
    assert dense.calls == 1
    assert [x.chunk.chunk_id for x in out_dense] == ["c2"]

    # Sparse-only (must NOT invoke dense retriever!)
    r_sparse = HybridRRFRetriever(dense_retriever=dense, sparse_retriever=sparse, mode="sparse")
    out_sparse = r_sparse.retrieve("Qwen3-8B", k=2)
    assert dense.calls == 1
    assert out_sparse[0].chunk.chunk_id == "c1"

    # Hybrid
    r_hybrid = HybridRRFRetriever(dense_retriever=dense, sparse_retriever=sparse, mode="hybrid")
    out_hybrid = r_hybrid.retrieve("Qwen3-8B", k=2)
    assert dense.calls == 2
    assert {x.chunk.chunk_id for x in out_hybrid} == {"c1", "c2"}


def test_bm25_repository_concurrent_writes_and_searches_are_thread_safe(tmp_path: Path):
    repo = BM25IndexRepository(persist_directory=tmp_path / "bm25", collection_name="concurrent")

    def writer(worker_id: int) -> None:
        for step in range(8):
            chunk = _chunk(
                f"w{worker_id}_{step}",
                f"doc_{worker_id}",
                f"Scientific transformer attention worker {worker_id} step {step}",
            )
            repo.add_chunks([chunk])

    def reader(_: int) -> list[int]:
        counts = []
        for _ in range(15):
            res = repo.search("transformer attention worker", k=5)
            counts.append(len(res))
        return counts

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(writer, i) for i in range(4)] + [
            pool.submit(reader, i) for i in range(4)
        ]
        for fut in futures:
            fut.result()

    assert repo.count() == 32
    reloaded = BM25IndexRepository(persist_directory=tmp_path / "bm25", collection_name="concurrent")
    assert reloaded.count() == 32
