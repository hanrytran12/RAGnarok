from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.domain.models import DocumentChunk, RetrievedChunk
from app.retrieval.embeddings import SentenceTransformerEmbeddingProvider
from app.retrieval.reranker import CrossEncoderReranker

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_real_minilm_and_bgem3_embeddings_on_configured_device():
    get_settings().apply_cache_env()

    minilm = SentenceTransformerEmbeddingProvider(
        "all-MiniLM-L6-v2", device="auto", use_fp16=False
    )
    v_minilm = minilm.embed_query("Scientific retrieval with dense embeddings.")
    assert minilm.dimension == 384
    assert len(v_minilm) == 384
    minilm.unload()

    bgem3 = SentenceTransformerEmbeddingProvider(
        "BAAI/bge-m3", device="auto", batch_size=4, use_fp16=True
    )
    q_vi = bgem3.embed_query("Cơ chế attention trong Transformer hoạt động như thế nào?")
    docs = bgem3.embed_documents(
        [
            "Self-attention computes scaled dot-product weights across token sequences.",
            "Recipes for baking sourdough bread with wild yeast fermentation.",
        ]
    )
    assert bgem3.dimension == 1024
    assert len(q_vi) == 1024
    sim_relevant = sum(a * b for a, b in zip(q_vi, docs[0], strict=True))
    sim_irrelevant = sum(a * b for a, b in zip(q_vi, docs[1], strict=True))
    assert sim_relevant > sim_irrelevant
    bgem3.unload()


def test_real_bge_reranker_v2_m3_scoring():
    get_settings().apply_cache_env()

    reranker = CrossEncoderReranker(
        "BAAI/bge-reranker-v2-m3",
        device="auto",
        batch_size=4,
        max_length=512,
        use_fp16=True,
    )
    cands = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="irr",
                document_id="d1",
                text="The authors thank anonymous reviewers for helpful formatting tips.",
                chunk_index=0,
            ),
            rrf_rank=1,
            rrf_score=0.03,
            final_rank=1,
            final_score=0.03,
        ),
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="rel",
                document_id="d1",
                text="Our hybrid retriever uses Reciprocal Rank Fusion with k=60 on QASPER.",
                chunk_index=1,
            ),
            rrf_rank=2,
            rrf_score=0.02,
            final_rank=2,
            final_score=0.02,
        ),
    ]
    ranked, latency_ms = reranker.rerank(
        "What fusion method and k parameter does the hybrid retriever use?",
        cands,
        top_k=2,
    )
    reranker.unload()

    assert latency_ms > 0.0
    assert ranked[0].chunk.chunk_id == "rel"
    assert ranked[0].rerank_score is not None and ranked[1].rerank_score is not None
    assert ranked[0].rerank_score > ranked[1].rerank_score
