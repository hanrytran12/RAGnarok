from __future__ import annotations

from app.core.exceptions import LLMProviderError
from app.domain.models import ChatTurn
from app.generation.query_rewriter import QueryRewriter
from app.services.chat_service import ChatService
from app.services.llm_provider import LLMResponse


async def test_query_rewriter_single_call_preserves_terms_and_trace():
    class _StubLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                content='{"rewritten_query": "How does BGE-M3 compare against BM25 on QASPER?", "reason": "Resolved coreference to BGE-M3 from prior turn"}',
                model="stub",
                provider="stub",
                latency_ms=11.0,
            )

    llm = _StubLLM()
    rewriter = QueryRewriter(llm)
    res = await rewriter.rewrite(
        "How does it compare against BM25 on QASPER?",
        chat_history=[ChatTurn(role="user", content="Tell me about BGE-M3.")],
    )
    assert llm.calls == 1
    assert res.original_query == "How does it compare against BM25 on QASPER?"
    assert "BGE-M3" in res.rewritten_query
    assert "coreference" in res.reason.lower()
    assert res.latency_ms >= 0.0


async def test_query_rewriter_disabled_makes_zero_llm_calls():
    class _SpyRewriter:
        def __init__(self) -> None:
            self.calls = 0

        async def rewrite(self, query: str, chat_history=None):
            self.calls += 1
            raise AssertionError("Rewriter must not be invoked when disabled")

    class _EmptyRet:
        def retrieve(self, query: str, k: int, *, document_id: str | None = None):
            return []

    class _NeverLLM:
        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            raise AssertionError("LLM must not run on empty retrieval")

    spy = _SpyRewriter()
    svc = ChatService(
        retriever=_EmptyRet(),
        llm_provider=_NeverLLM(),
        query_rewriter=spy,
    )
    res = await svc.chat("What is RRF?", enable_query_rewrite=False)
    assert spy.calls == 0
    assert res["retrieval_metadata"].rewritten_query is None


async def test_query_rewriter_falls_back_to_original_on_llm_error():
    class _BrokenLLM:
        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            raise LLMProviderError("Timeout")

    rewriter = QueryRewriter(_BrokenLLM())
    res = await rewriter.rewrite("Explain hybrid retrieval")
    assert res.rewritten_query == "Explain hybrid retrieval"
    assert "fallback" in res.reason.lower()
