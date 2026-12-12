from __future__ import annotations

from app.core.exceptions import LLMProviderError
from app.domain.models import DocumentChunk, RetrievedChunk
from app.retrieval.query_translation import QueryTranslator, detect_vietnamese
from app.retrieval.retrievers import HybridRRFRetriever
from app.services.llm_provider import LLMResponse


def test_detect_vietnamese_diacritics_and_english_queries():
    assert detect_vietnamese("Phương pháp truy xuất kết hợp hoạt động thế nào?") is True
    assert detect_vietnamese("Mô hình BGE-M3 đạt bao nhiêu Recall@5?") is True
    assert detect_vietnamese("How does hybrid retrieval improve Recall@5 on QASPER?") is False
    assert detect_vietnamese("What is the F1 score of BERT on SQuAD?") is False


async def test_query_translator_preserves_original_and_translated_query():
    class _StubLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                content="How does BGE-M3 perform on QASPER?",
                model="stub",
                provider="stub",
                latency_ms=8.0,
            )

    llm = _StubLLM()
    translator = QueryTranslator(llm)

    res_vi = await translator.translate_if_needed("BGE-M3 hoạt động trên QASPER như thế nào?")
    assert res_vi.is_vietnamese is True
    assert res_vi.original_query == "BGE-M3 hoạt động trên QASPER như thế nào?"
    assert res_vi.translated_query == "How does BGE-M3 perform on QASPER?"
    assert llm.calls == 1

    # English query -> skips LLM call completely
    res_en = await translator.translate_if_needed("What dataset is used?")
    assert res_en.is_vietnamese is False
    assert res_en.translated_query is None
    assert llm.calls == 1


async def test_query_translator_falls_back_gracefully_on_llm_error():
    class _BrokenLLM:
        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            raise LLMProviderError("API offline")

    translator = QueryTranslator(_BrokenLLM())
    res = await translator.translate_if_needed("Tác giả sử dụng mô hình nào?")
    assert res.is_vietnamese is True
    assert res.translated_query is None


def test_hybrid_retriever_supports_dual_dense_and_sparse_queries():
    c_dense = RetrievedChunk(
        chunk=DocumentChunk(chunk_id="c1", document_id="d1", text="Attention mechanism"),
        dense_score=0.9,
        dense_rank=1,
        final_score=0.9,
        final_rank=1,
    )
    c_sparse = RetrievedChunk(
        chunk=DocumentChunk(chunk_id="c2", document_id="d1", text="BM25 term match"),
        sparse_score=3.2,
        sparse_rank=1,
        final_score=3.2,
        final_rank=1,
    )

    class _RecDense:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def retrieve(self, query: str, k: int, *, document_id: str | None = None):
            self.queries.append(query)
            return [c_dense]

    class _RecSparse:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def retrieve(self, query: str, k: int, *, document_id: str | None = None):
            self.queries.append(query)
            return [c_sparse]

    dense = _RecDense()
    sparse = _RecSparse()
    hybrid = HybridRRFRetriever(dense_retriever=dense, sparse_retriever=sparse, mode="hybrid")
    out = hybrid.retrieve_with_queries(
        dense_query="Cơ chế attention là gì?",
        sparse_query="What is the attention mechanism?",
        k=2,
    )
    assert dense.queries == ["Cơ chế attention là gì?"]
    assert sparse.queries == ["What is the attention mechanism?"]
    assert {item.chunk.chunk_id for item in out} == {"c1", "c2"}
