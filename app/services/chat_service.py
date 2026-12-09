from __future__ import annotations

import asyncio
import time
from typing import Any

from app.core.config import Settings, get_settings
from app.domain.models import ChatTurn, Citation, RetrievalTrace, RetrievedChunk
from app.generation.abstention import AbstentionPolicy
from app.generation.citation_validator import CitationValidator
from app.generation.context_builder import ContextBuilder
from app.generation.prompts import build_grounded_messages
from app.retrieval.reranker import BaseReranker, NoOpReranker
from app.retrieval.retrievers import BaseRetriever
from app.services.intent_service import IntentService
from app.services.llm_provider import BaseLLMProvider, LLMResponse

_ABSTENTION_TEXT = (
    "Tôi không tìm thấy đủ bằng chứng đáng tin cậy trong tài liệu để trả lời câu hỏi này."
)


class ChatService:
    """Orchestrates retrieval, optional reranking, context construction, grounded generation, and citation validation."""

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
        self.abstention_policy = abstention_policy or AbstentionPolicy(
            min_evidence_score=self.settings.min_evidence_score
        )
        self.query_translator = query_translator
        self.query_rewriter = query_rewriter

    def _run_retrieval_sync(
        self,
        *,
        retrieval_query: str,
        sparse_query: str | None,
        candidate_k: int,
        final_k: int,
        document_id: str | None,
        use_reranker: bool,
    ) -> tuple[list[RetrievedChunk], float, float, int]:
        t_ret = time.perf_counter()
        # Allow dual-query sparse lookup when query translation produced an English sparse query
        if sparse_query and hasattr(self.retriever, "retrieve_with_queries"):
            candidates = self.retriever.retrieve_with_queries(
                dense_query=retrieval_query,
                sparse_query=sparse_query,
                k=candidate_k,
                document_id=document_id,
            )
        else:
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
        if isinstance(self.reranker, NoOpReranker):
            use_reranker = False

        candidate_k = (
            max(final_k, self.settings.dense_top_k, self.settings.sparse_top_k)
            if use_reranker
            else final_k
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

        if self.settings.enable_query_translation and self.query_translator is not None:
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
        )
        latencies_ms["retrieval_ms"] = round(retrieval_ms, 2)
        latencies_ms["rerank_ms"] = round(rerank_ms, 2)

        top_score = float(final_chunks[0].final_score) if final_chunks else None
        pre_abstain, reason = self.abstention_policy.should_abstain_pre_generation(
            final_chunks
        )
        if pre_abstain:
            latencies_ms["total_ms"] = round((time.perf_counter() - total_t0) * 1000.0, 2)
            trace = RetrievalTrace(
                retrieval_mode=self.settings.retrieval_mode,
                reranker_enabled=use_reranker,
                original_query=message,
                translated_query=translated_query,
                rewritten_query=rewritten_query,
                candidate_count=candidate_count,
                returned_count=len(final_chunks),
                top_score=top_score,
                abstention_threshold=self.abstention_policy.min_evidence_score,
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

        context_text, citation_map = self.context_builder.build(
            final_chunks, max_context_tokens=self.settings.max_context_tokens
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

        validation = self.citation_validator.validate(answer_text, citation_map)
        abstained = self.abstention_policy.is_llm_abstention(answer_text)

        latencies_ms["total_ms"] = round((time.perf_counter() - total_t0) * 1000.0, 2)
        trace = RetrievalTrace(
            retrieval_mode=self.settings.retrieval_mode,
            reranker_enabled=use_reranker,
            original_query=message,
            translated_query=translated_query,
            rewritten_query=rewritten_query,
            candidate_count=candidate_count,
            returned_count=len(final_chunks),
            valid_citation_ids=validation.valid_ids,
            invalid_citation_ids=validation.invalid_ids,
            top_score=top_score,
            abstention_threshold=self.abstention_policy.min_evidence_score,
            latencies_ms=latencies_ms,
        )

        sources: list[str] = [c.chunk.text for c in final_chunks]
        citations: list[Citation] = [] if abstained else validation.resolved_citations
        return {
            "answer": answer_text,
            "sources": sources,
            "type": "insufficient_evidence" if abstained else "rag",
            "citations": citations,
            "abstained": abstained,
            "retrieval_metadata": trace,
        }
