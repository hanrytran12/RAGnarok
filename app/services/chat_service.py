from __future__ import annotations

import asyncio
import time
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.domain.models import ChatTurn, Citation, RetrievalTrace, RetrievedChunk
from app.generation.abstention import AbstentionPolicy
from app.generation.abstention_profiles import (
    AbstentionProfileRegistry,
    ResolvedAbstentionProfile,
)
from app.generation.citation_validator import CitationValidator, classify_response
from app.generation.context_builder import (
    ContextBuilder,
    compute_available_evidence_budget,
)
from app.generation.prompts import (
    build_citation_repair_messages,
    build_grounded_messages,
)
from app.retrieval.reranker import BaseReranker, NoOpReranker
from app.retrieval.retrievers import BaseRetriever
from app.services.intent_service import IntentService
from app.services.llm_provider import BaseLLMProvider, LLMResponse

logger = get_logger(__name__)

_ABSTENTION_TEXT = (
    "Tôi không tìm thấy đủ bằng chứng đáng tin cậy trong tài liệu để trả lời câu hỏi này."
)


class ChatService:
    """Orchestrates retrieval, optional reranking, calibrated abstention, grounded generation, and citation enforcement."""

    def __init__(
        self,
        *,
        retriever: BaseRetriever,
        llm_provider: BaseLLMProvider,
        intent_service: IntentService | None = None,
        reranker: BaseReranker | None = None,
        context_builder: ContextBuilder | None = None,
        citation_validator: CitationValidator | None = None,
        abstention_policy: AbstentionPolicy | None = None,
        profile_registry: AbstentionProfileRegistry | None = None,
        query_translator: Any = None,
        query_rewriter: Any = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.intent_service = intent_service or IntentService()
        self.reranker: BaseReranker = reranker or NoOpReranker()
        self.context_builder = context_builder or ContextBuilder()
        self.citation_validator = citation_validator or CitationValidator()
        self.abstention_policy = abstention_policy
        self.profile_registry = profile_registry or AbstentionProfileRegistry.from_json_file(
            self.settings.abstention_profiles_path
        )
        self.query_translator = query_translator
        self.query_rewriter = query_rewriter

    def _resolve_active_policy(
        self,
        *,
        use_reranker: bool,
        final_k: int,
        candidate_k: int,
        retrieval_mode: str | None = None,
    ) -> tuple[AbstentionPolicy, ResolvedAbstentionProfile]:
        if self.abstention_policy is not None and self.abstention_policy.min_evidence_score is not None:
            resolved = ResolvedAbstentionProfile(
                profile=None,
                profile_id="explicit_policy",
                calibrated=False,
                threshold=self.abstention_policy.min_evidence_score,
                warning=None,
            )
            return self.abstention_policy, resolved

        resolved = self.profile_registry.resolve(
            self.settings,
            explicit_min_score=self.settings.min_evidence_score,
            retrieval_mode=retrieval_mode or self.settings.retrieval_mode,
            reranker_enabled=use_reranker,
            final_top_k=final_k,
            candidate_k=candidate_k if use_reranker else None,
        )
        if resolved.warning:
            logger.warning("Abstention profile notice: %s", resolved.warning)

        active_policy = (
            AbstentionPolicy(min_evidence_score=resolved.threshold)
            if resolved.threshold is not None
            else (self.abstention_policy or AbstentionPolicy(min_evidence_score=None))
        )
        return active_policy, resolved

    def _run_retrieval_sync(
        self,
        *,
        retrieval_query: str,
        sparse_query: str | None,
        candidate_k: int,
        final_k: int,
        document_id: str | None,
        use_reranker: bool,
        retrieval_mode: str | None = None,
    ) -> tuple[list[RetrievedChunk], float, float, int]:
        t_ret = time.perf_counter()
        if sparse_query and hasattr(self.retriever, "retrieve_with_queries"):
            try:
                candidates = self.retriever.retrieve_with_queries(
                    dense_query=retrieval_query,
                    sparse_query=sparse_query,
                    k=candidate_k,
                    document_id=document_id,
                    mode=retrieval_mode,
                )
            except TypeError:
                candidates = self.retriever.retrieve_with_queries(
                    dense_query=retrieval_query,
                    sparse_query=sparse_query,
                    k=candidate_k,
                    document_id=document_id,
                )
        else:
            try:
                candidates = self.retriever.retrieve(
                    retrieval_query,
                    candidate_k,
                    document_id=document_id,
                    mode=retrieval_mode,
                )
            except TypeError:
                candidates = self.retriever.retrieve(
                    retrieval_query, candidate_k, document_id=document_id
                )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        if use_reranker and candidates:
            reranked, rerank_ms = self.reranker.rerank(
                retrieval_query, candidates, top_k=final_k
            )
        else:
            reranked = [
                c.model_copy(update={"final_rank": idx})
                for idx, c in enumerate(candidates[:final_k], start=1)
            ]
            rerank_ms = 0.0

        return reranked, retrieval_ms, rerank_ms, len(candidates)

    async def chat(
        self,
        message: str,
        *,
        document_id: str | None = None,
        top_k: int | None = None,
        language: str | None = None,
        retrieval_profile: str | None = None,
        enable_rerank: bool | None = None,
        enable_query_rewrite: bool | None = None,
        chat_history: list[ChatTurn] | None = None,
    ) -> dict[str, Any]:
        total_t0 = time.perf_counter()
        final_k = top_k or self.settings.final_top_k
        use_reranker = (
            self.settings.reranker_enabled
            if enable_rerank is None
            else enable_rerank
        )
        active_mode = self.settings.retrieval_profile
        resolved_mode: str | None = None
        use_translation = self.settings.enable_query_translation

        requested_prof = retrieval_profile or self.settings.retrieval_profile
        if requested_prof and requested_prof != "custom":
            from app.retrieval.profiles import resolve_retrieval_profile

            prof_spec = resolve_retrieval_profile(
                requested_prof,
                query=message,
                explicit_language=language,
            )
            active_mode = prof_spec.profile_name
            resolved_mode = prof_spec.retrieval_mode
            if enable_rerank is None:
                use_reranker = prof_spec.reranker_enabled
            if prof_spec.translate_sparse_for_vi is not None:
                use_translation = prof_spec.translate_sparse_for_vi

        if isinstance(self.reranker, NoOpReranker):
            use_reranker = False

        candidate_k = (
            max(final_k, self.settings.dense_top_k, self.settings.sparse_top_k)
            if use_reranker
            else final_k
        )

        active_policy, prof_resolution = self._resolve_active_policy(
            use_reranker=use_reranker,
            final_k=final_k,
            candidate_k=candidate_k,
            retrieval_mode=resolved_mode,
        )

        latencies_ms: dict[str, float] = {}
        working_query = message
        rewritten_query: str | None = None
        translated_query: str | None = None

        use_rewrite = (
            self.settings.enable_query_rewrite
            if enable_query_rewrite is None
            else enable_query_rewrite
        )
        if use_rewrite and self.query_rewriter is not None:
            rewrite_res = await self.query_rewriter.rewrite(
                message, chat_history=chat_history
            )
            working_query = rewrite_res.rewritten_query
            rewritten_query = (
                rewrite_res.rewritten_query
                if rewrite_res.rewritten_query != message
                else None
            )
            latencies_ms["query_rewrite_ms"] = rewrite_res.latency_ms

        if use_translation and self.query_translator is not None:
            trans_res = await self.query_translator.translate_if_needed(working_query)
            translated_query = trans_res.translated_query
            if trans_res.latency_ms > 0:
                latencies_ms["query_translation_ms"] = trans_res.latency_ms

        final_chunks, retrieval_ms, rerank_ms, candidate_count = await asyncio.to_thread(
            self._run_retrieval_sync,
            retrieval_query=working_query,
            sparse_query=translated_query,
            candidate_k=candidate_k,
            final_k=final_k,
            document_id=document_id,
            use_reranker=use_reranker,
            retrieval_mode=resolved_mode,
        )
        latencies_ms["retrieval_ms"] = round(retrieval_ms, 2)
        latencies_ms["rerank_ms"] = round(rerank_ms, 2)

        top_score = float(final_chunks[0].final_score) if final_chunks else None
        pre_abstain, reason = active_policy.should_abstain_pre_generation(final_chunks)
        if pre_abstain:
            latencies_ms["total_ms"] = round((time.perf_counter() - total_t0) * 1000.0, 2)
            trace = RetrievalTrace(
                retrieval_mode=resolved_mode or self.settings.retrieval_mode,
                retrieval_profile=active_mode,
                reranker_enabled=use_reranker,
                original_query=message,
                translated_query=translated_query,
                rewritten_query=rewritten_query,
                candidate_count=candidate_count,
                returned_count=len(final_chunks),
                response_classification="explicit_abstention",
                top_score=top_score,
                abstention_threshold=active_policy.min_evidence_score,
                abstention_profile_id=prof_resolution.profile_id,
                abstention_calibrated=prof_resolution.calibrated,
                abstention_warning=prof_resolution.warning,
                latencies_ms=latencies_ms,
            )
            return {
                "answer": f"INSUFFICIENT_EVIDENCE: {reason or _ABSTENTION_TEXT}",
                "sources": [c.chunk.text for c in final_chunks],
                "type": "insufficient_evidence",
                "citations": [],
                "abstained": True,
                "retrieval_metadata": trace,
            }

        dummy_sys, _ = build_grounded_messages(
            query=message,
            context="",
            language=language,
            resolved_query=rewritten_query,
            chat_history=chat_history,
        )
        evidence_budget = compute_available_evidence_budget(
            max_model_input_tokens=self.settings.max_model_input_tokens,
            max_context_tokens=self.settings.max_context_tokens,
            system_prompt=dummy_sys,
            user_query=message,
            resolved_query=rewritten_query,
            chat_history=chat_history,
        )
        context_text, citation_map = self.context_builder.build(
            final_chunks, max_context_tokens=max(64, evidence_budget)
        )
        system_prompt, user_prompt = build_grounded_messages(
            query=message,
            context=context_text,
            language=language,
            resolved_query=rewritten_query,
            chat_history=chat_history,
        )

        llm_result = await self.llm_provider.generate(system_prompt, user_prompt)
        if isinstance(llm_result, LLMResponse):
            answer_text = llm_result.content
            latencies_ms["generation_ms"] = round(llm_result.latency_ms, 2)
        else:
            answer_text = str(llm_result)

        classification = classify_response(
            answer_text, citation_map, active_policy, validator=self.citation_validator
        )
        repair_attempted = False
        repair_succeeded = False
        repair_latency_ms = 0.0
        repair_tokens = 0

        if (
            classification in {"missing_citation", "invalid_citation"}
            and self.settings.enable_citation_repair
            and self.settings.max_citation_repair_attempts >= 1
            and citation_map
        ):
            repair_attempted = True
            issue_desc = (
                "No inline [C#] citations were included"
                if classification == "missing_citation"
                else "Cited unknown citation ID(s) not present in context"
            )
            rep_sys, rep_usr = build_citation_repair_messages(
                query=message,
                context=context_text,
                original_answer=answer_text,
                issue_reason=issue_desc,
                language=language,
            )
            rep_resp = await self.llm_provider.generate(rep_sys, rep_usr)
            if isinstance(rep_resp, LLMResponse):
                repaired_text = rep_resp.content
                repair_latency_ms = round(rep_resp.latency_ms, 2)
                repair_tokens = int((rep_resp.prompt_tokens or 0) + (rep_resp.completion_tokens or 0))
            else:
                repaired_text = str(rep_resp)
            latencies_ms["citation_repair_ms"] = repair_latency_ms

            repaired_class = classify_response(
                repaired_text, citation_map, active_policy, validator=self.citation_validator
            )
            answer_text = repaired_text
            classification = repaired_class
            repair_succeeded = repaired_class == "validly_cited"

        validation = self.citation_validator.validate(answer_text, citation_map)

        # Enforcement gate: NEVER return uncited/invalid-citation/empty outputs as a successful 'rag' answer
        if classification == "validly_cited":
            abstained = False
            resp_type = "rag"
            citations: list[Citation] = validation.resolved_citations
        else:
            abstained = True
            resp_type = "insufficient_evidence"
            citations = []
            if classification != "explicit_abstention":
                answer_text = (
                    "INSUFFICIENT_EVIDENCE: Unable to verify grounded citations "
                    f"({classification}) against the retrieved evidence passages."
                )

        latencies_ms["total_ms"] = round((time.perf_counter() - total_t0) * 1000.0, 2)
        trace = RetrievalTrace(
            retrieval_mode=resolved_mode or self.settings.retrieval_mode,
            retrieval_profile=active_mode,
            reranker_enabled=use_reranker,
            original_query=message,
            translated_query=translated_query,
            rewritten_query=rewritten_query,
            candidate_count=candidate_count,
            returned_count=len(final_chunks),
            valid_citation_ids=[] if abstained else validation.valid_ids,
            invalid_citation_ids=validation.invalid_ids,
            response_classification=classification,
            citation_repair_attempted=repair_attempted,
            citation_repair_succeeded=repair_succeeded,
            citation_repair_latency_ms=repair_latency_ms,
            citation_repair_tokens=repair_tokens,
            top_score=top_score,
            abstention_threshold=active_policy.min_evidence_score,
            abstention_profile_id=prof_resolution.profile_id,
            abstention_calibrated=prof_resolution.calibrated,
            abstention_warning=prof_resolution.warning,
            latencies_ms=latencies_ms,
        )

        return {
            "answer": answer_text,
            "sources": [c.chunk.text for c in final_chunks],
            "type": resp_type,
            "citations": citations,
            "abstained": abstained,
            "retrieval_metadata": trace,
        }
