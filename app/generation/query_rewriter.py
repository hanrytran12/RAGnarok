from __future__ import annotations

import json
import re
import time

from pydantic import BaseModel

from app.core.exceptions import LLMProviderError
from app.core.logging import get_logger
from app.domain.models import ChatTurn
from app.services.llm_provider import BaseLLMProvider

logger = get_logger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class QueryRewriteResult(BaseModel):
    """Traceable result of optional single-call LLM query rewriting."""

    original_query: str
    rewritten_query: str
    reason: str
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class QueryRewriter:
    """Single-call LLM query rewriter preserving original intent and technical terms."""

    def __init__(self, llm_provider: BaseLLMProvider) -> None:
        self.llm_provider = llm_provider

    async def rewrite(
        self, query: str, chat_history: list[ChatTurn] | None = None
    ) -> QueryRewriteResult:
        system_prompt = (
            "Rewrite ambiguous or conversational research-paper questions into a clear, "
            "self-contained retrieval query.\n"
            "Rules:\n"
            "1. Preserve the user's exact intent and language.\n"
            "2. Keep all technical terminology, model names, datasets, metrics, and abbreviations.\n"
            "3. Do NOT invent assumptions not supported by the question or recent turns.\n"
            '4. Return valid JSON ONLY with keys {"rewritten_query": "...", "reason": "..."}.'
        )
        history_block = ""
        if chat_history:
            recent = chat_history[-4:]
            history_lines = [f"{turn.role}: {turn.content}" for turn in recent]
            history_block = "Recent conversation:\n" + "\n".join(history_lines) + "\n\n"

        user_prompt = f"{history_block}Current question: {query}"
        t0 = time.perf_counter()

        try:
            resp = await self.llm_provider.generate(system_prompt, user_prompt)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rewritten, reason = _parse_rewrite_json(resp.content, fallback=query)
            return QueryRewriteResult(
                original_query=query,
                rewritten_query=rewritten,
                reason=reason,
                latency_ms=latency_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            )
        except LLMProviderError as exc:
            logger.warning("Query rewrite failed (%s); falling back to original query", exc)
            return QueryRewriteResult(
                original_query=query,
                rewritten_query=query,
                reason=f"Fallback to original query due to LLM error: {exc}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )


def _parse_rewrite_json(raw_text: str, *, fallback: str) -> tuple[str, str]:
    match = _JSON_BLOCK_RE.search(raw_text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            rewritten = str(parsed.get("rewritten_query") or "").strip()
            reason = str(parsed.get("reason") or "rewritten").strip()
            if rewritten:
                return rewritten, reason
        except (ValueError, TypeError):
            pass
    return fallback, "Fallback to original query because rewrite JSON could not be parsed"
