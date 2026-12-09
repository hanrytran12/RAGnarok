from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.domain.models import DocumentChunk, RetrievedChunk
from app.generation.abstention import AbstentionPolicy
from app.generation.abstention_profiles import (
    AbstentionProfile,
    AbstentionProfileRegistry,
    evaluate_calibration_objectives,
)
from app.generation.citation_validator import classify_response
from app.generation.context_builder import ContextBuilder, compute_available_evidence_budget
from app.schemas.request import ChatRequest
from app.services.chat_service import ChatService
from app.services.intent_service import IntentService
from app.services.llm_provider import LLMResponse


def _cand(cid: str = "c1", score: float = 0.85, text: str = "Evidence fact.") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=cid,
            document_id="doc_1",
            document_title="Paper 1",
            text=text,
            section_path=["Method"],
            page_start=2,
            page_end=2,
            chunk_index=0,
        ),
        rerank_score=score,
        final_score=score,
        final_rank=1,
    )


def test_abstention_profile_calibration_objectives_and_compatibility():
    scores = [0.05, 0.12, 0.25, 0.72, 0.85, 0.94]
    is_ans = [False, False, False, True, True, True]
    eval_table = evaluate_calibration_objectives(scores, is_ans)
    assert "unanswerable_f1" in eval_table
    assert "selective_risk_coverage" in eval_table
    assert eval_table["unanswerable_f1"]["threshold"] > 0.25
    assert eval_table["selective_risk_coverage"]["threshold"] > 0.25
    assert eval_table["selective_risk_coverage"]["false_answer_rate"] == 0.0
    assert eval_table["selective_risk_coverage"]["selective_risk"] == 0.0

    # Partially overlapping scores: selective_risk_coverage must not degenerate to never abstaining
    overlap_scores = [0.10, 0.15, 0.20, 0.55, 0.45, 0.75, 0.85, 0.90]
    overlap_ans = [False, False, False, False, True, True, True, True]
    overlap_table = evaluate_calibration_objectives(overlap_scores, overlap_ans)
    assert overlap_table["selective_risk_coverage"]["threshold"] > 0.20
    assert overlap_table["selective_risk_coverage"]["coverage"] < 1.0

    prof_rerank = AbstentionProfile(
        profile_id="prof_e_rerank",
        embedding_model="BAAI/bge-m3",
        retrieval_mode="hybrid",
        chunking_strategy="structure_aware",
        chunk_tokens=512,
        chunk_overlap=64,
        similarity_metric="cosine",
        rrf_k=60,
        reranker_enabled=True,
        reranker_model="BAAI/bge-reranker-v2-m3",
        candidate_k=20,
        final_top_k=5,
        calibration_dataset="qasper_dev_v0.3",
        calibration_objective="unanswerable_f1",
        threshold=0.05,
    )
    reg = AbstentionProfileRegistry([prof_rerank])

    # Compatible settings resolve calibrated threshold
    cfg_match = Settings(_env_file=None, embedding_model_name="BAAI/bge-m3", retrieval_mode="hybrid", reranker_enabled=True)
    resolved = reg.resolve(cfg_match)
    assert resolved.profile is not None
    assert resolved.calibrated is True
    assert resolved.threshold == 0.05

    # Incompatible settings (e.g., dense MiniLM) MUST reject silent reuse of reranker profile
    cfg_diff = Settings(_env_file=None, embedding_model_name="all-MiniLM-L6-v2", retrieval_mode="dense", reranker_enabled=False)
    resolved_diff = reg.resolve(cfg_diff, requested_profile_id="prof_e_rerank")
    assert resolved_diff.calibrated is False
    assert resolved_diff.threshold is None
    assert resolved_diff.warning is not None


async def test_citation_classification_and_bounded_repair_workflow():
    c_map_chunks = [_cand("c1", 0.9, "BGE-M3 achieves 0.78 Recall@5.")]
    _, cit_map = ContextBuilder().build(c_map_chunks, max_context_tokens=1000)
    policy = AbstentionPolicy()

    assert classify_response("Result is 0.78 [C1].", cit_map, policy) == "validly_cited"
    assert classify_response("Result is 0.78.", cit_map, policy) == "missing_citation"
    assert classify_response("Result is 0.78 [C99].", cit_map, policy) == "invalid_citation"
    assert classify_response("INSUFFICIENT_EVIDENCE: None.", cit_map, policy) == "explicit_abstention"
    assert classify_response("   ", cit_map, policy) == "empty_response"

    class _StubRet:
        def retrieve(self, query: str, k: int, *, document_id: str | None = None):
            return c_map_chunks

    # Case 1: Initial response invalid [C99], bounded repair succeeds in 1 call
    class _RepairSuccessLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(content="BGE-M3 scores 0.78 [C99].", model="m", provider="p", prompt_tokens=100, completion_tokens=10, latency_ms=12.0)
            return LLMResponse(content="BGE-M3 achieves 0.78 Recall@5 [C1].", model="m", provider="p", prompt_tokens=120, completion_tokens=12, latency_ms=15.0)

    llm_ok = _RepairSuccessLLM()
    svc_ok = ChatService(
        retriever=_StubRet(),
        llm_provider=llm_ok,
        intent_service=IntentService(),
        settings=Settings(_env_file=None, enable_citation_repair=True, max_citation_repair_attempts=1),
    )
    res_ok = await svc_ok.chat("What is Recall@5?")
    assert llm_ok.calls == 2
    assert res_ok["abstained"] is False
    assert res_ok["type"] == "rag"
    assert [c.citation_id for c in res_ok["citations"]] == ["C1"]
    assert res_ok["retrieval_metadata"].citation_repair_attempted is True
    assert res_ok["retrieval_metadata"].citation_repair_succeeded is True
    assert res_ok["retrieval_metadata"].citation_repair_tokens == 132

    # Case 2: Repair still misses citations -> MUST enforce abstention / never return uncited text as 'rag'
    class _RepairFailLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            self.calls += 1
            return LLMResponse(content="Unsupported claim with no citations.", model="m", provider="p", prompt_tokens=50, completion_tokens=8, latency_ms=8.0)

    llm_bad = _RepairFailLLM()
    svc_bad = ChatService(
        retriever=_StubRet(),
        llm_provider=llm_bad,
        intent_service=IntentService(),
        settings=Settings(_env_file=None, enable_citation_repair=True, max_citation_repair_attempts=1),
    )
    res_bad = await svc_bad.chat("What is Recall@5?")
    assert llm_bad.calls == 2  # Bounded: max 1 repair attempt!
    assert res_bad["abstained"] is True
    assert res_bad["type"] == "insufficient_evidence"
    assert res_bad["citations"] == []
    assert res_bad["retrieval_metadata"].citation_repair_attempted is True
    assert res_bad["retrieval_metadata"].citation_repair_succeeded is False


def test_context_budget_accounting_and_request_bounds():
    avail = compute_available_evidence_budget(
        max_model_input_tokens=4000,
        max_context_tokens=3000,
        system_prompt="sys " * 50,
        user_query="user question",
    )
    assert 0 < avail <= 3000

    # Separators accounted cleanly so joined context fits inside budget
    chunks = [
        _cand(f"c{i}", 0.9 - i * 0.1, "word " * 25)
        for i in range(4)
    ]
    ctx, _ = ContextBuilder().build(chunks, max_context_tokens=120)
    assert ContextBuilder()._count_tokens(ctx) <= 120

    with pytest.raises(ValidationError):
        ChatRequest(message="x" * 4001)
    with pytest.raises(ValidationError):
        ChatRequest(message="ok", chat_history=[{"role": "user", "content": "hi"}] * 21)


async def test_retrieval_failure_propagates_cleanly():
    class _BrokenRet:
        def retrieve(self, query: str, k: int, *, document_id: str | None = None):
            raise RuntimeError("CUDA out of memory")

    class _NoLLM:
        async def generate(self, system_prompt: str, user_prompt: str):
            raise AssertionError("Should not reach LLM")

    svc = ChatService(retriever=_BrokenRet(), llm_provider=_NoLLM(), intent_service=IntentService())
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        await svc.chat("Any question?")
