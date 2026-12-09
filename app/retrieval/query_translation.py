from __future__ import annotations

import re
import time

from pydantic import BaseModel

from app.core.exceptions import LLMProviderError
from app.core.logging import get_logger
from app.services.llm_provider import BaseLLMProvider

logger = get_logger(__name__)

_VIETNAMESE_DIACRITICS_RE = re.compile(
    r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)


def detect_vietnamese(text: str) -> bool:
    """Return True when text contains Vietnamese-specific diacritic characters."""
    return bool(_VIETNAMESE_DIACRITICS_RE.search(text or ""))


class QueryTranslationResult(BaseModel):
    """Stores original query alongside optional English translation for BM25."""

    original_query: str
    translated_query: str | None = None
    is_vietnamese: bool = False
    latency_ms: float = 0.0


class QueryTranslator:
    """Translates Vietnamese research queries into English search queries for lexical retrieval."""

    def __init__(self, llm_provider: BaseLLMProvider) -> None:
        self.llm_provider = llm_provider

    async def translate_if_needed(self, query: str) -> QueryTranslationResult:
        is_vi = detect_vietnamese(query)
        if not is_vi:
            return QueryTranslationResult(
                original_query=query,
                translated_query=None,
                is_vietnamese=False,
                latency_ms=0.0,
            )

        system_prompt = (
            "Translate the Vietnamese scientific research question into concise, accurate English "
            "preserving all model names, dataset names, metrics, and technical abbreviations. "
            "Return ONLY the translated English question without explanations."
        )
        t0 = time.perf_counter()
        try:
            resp = await self.llm_provider.generate(system_prompt, query)
            translated = resp.content.strip().strip('"').strip("'")
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return QueryTranslationResult(
                original_query=query,
                translated_query=translated or None,
                is_vietnamese=True,
                latency_ms=latency_ms,
            )
        except LLMProviderError as exc:
            logger.warning("Query translation failed (%s); keeping Vietnamese query", exc)
            return QueryTranslationResult(
                original_query=query,
                translated_query=None,
                is_vietnamese=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
