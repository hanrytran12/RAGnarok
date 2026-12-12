from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from app.retrieval.query_translation import detect_vietnamese

# Vietnamese diacritics that distinguish Vietnamese unambiguously from Western European orthography.
_DISTINCT_VI_CHAR_RE = re.compile(
    r"[ăâđơưạảấầẩẫậắằẳẵặẻẽẹếềểễệỉĩịỏõọốồổỗộớờởỡợủũụứừửữựỷỹỵ]",
    re.IGNORECASE,
)
_VI_FUNCTION_WORDS_RE = re.compile(
    r"\b(?:của|những|các|được|như thế nào|bằng cách nào|trong|nghiên cứu|bài báo|mô hình|dữ liệu|tập dữ liệu|phương pháp|kết quả|họ|tác giả|nào|có|không)\b",
    re.IGNORECASE,
)
_ASCII_TECH_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9._-]{1,}\b")


class RetrievalProfileSpec(BaseModel):
    """Explicit configuration and routing metadata for a named retrieval profile."""

    profile_name: str
    retrieval_mode: Literal["dense", "sparse", "hybrid"]
    reranker_enabled: bool
    translate_sparse_for_vi: bool | None = None
    translate_rerank_for_vi: bool = False
    detected_language: str = "en"
    is_mixed_language: bool = False
    routing_reason: str = ""
    description: str = ""


SUPPORTED_PROFILE_NAMES = frozenset(
    {
        "english_hybrid_rerank",
        "multilingual_dense",
        "vietnamese_en",
        "fast_bm25",
        "auto_language",
        "custom",
    }
)


_STATIC_PROFILES: dict[str, RetrievalProfileSpec] = {
    "english_hybrid_rerank": RetrievalProfileSpec(
        profile_name="english_hybrid_rerank",
        retrieval_mode="hybrid",
        reranker_enabled=True,
        translate_sparse_for_vi=False,
        translate_rerank_for_vi=False,
        detected_language="en",
        routing_reason="explicit_profile=english_hybrid_rerank",
        description="High-accuracy English retrieval (BGE-M3 dense + BM25 RRF + cross-encoder reranker).",
    ),
    "multilingual_dense": RetrievalProfileSpec(
        profile_name="multilingual_dense",
        retrieval_mode="dense",
        reranker_enabled=False,
        translate_sparse_for_vi=False,
        translate_rerank_for_vi=False,
        detected_language="multilingual",
        routing_reason="explicit_profile=multilingual_dense",
        description="Cross-lingual and non-English BGE-M3 dense retrieval without lexical dependency.",
    ),
    "vietnamese_en": RetrievalProfileSpec(
        profile_name="vietnamese_en",
        retrieval_mode="dense",
        reranker_enabled=False,
        translate_sparse_for_vi=False,
        translate_rerank_for_vi=False,
        detected_language="vi",
        routing_reason="explicit_profile=vietnamese_en",
        description=(
            "Vietnamese-to-English retrieval using BGE-M3 dense embeddings "
            "(selected on qasper_vi_en_dev: 0.9233 paper-scoped Recall@5 at 76ms with 0 translation cost)."
        ),
    ),
    "fast_bm25": RetrievalProfileSpec(
        profile_name="fast_bm25",
        retrieval_mode="sparse",
        reranker_enabled=False,
        translate_sparse_for_vi=False,
        translate_rerank_for_vi=False,
        detected_language="en",
        routing_reason="explicit_profile=fast_bm25",
        description="Lightweight lexical-only BM25 retrieval preserving exact scientific terminology.",
    ),
}


def detect_query_language_hint(
    query: str,
    explicit_language: str | None = None,
) -> tuple[str, bool, str]:
    """Return `(language_code, is_mixed_language, reason)` using deterministic heuristics.

    Language detection is used strictly as a transparent routing hint and never
    performs heavy external NLP calls.
    """
    text = (query or "").strip()
    if explicit_language:
        norm_lang = explicit_language.strip().lower()
        if norm_lang.startswith("vi"):
            return ("vi", bool(_ASCII_TECH_TOKEN_RE.search(text)), f"explicit_language={norm_lang}")
        if norm_lang.startswith("en"):
            return ("en", False, f"explicit_language={norm_lang}")
        return (norm_lang, False, f"unsupported_or_other_explicit_language={norm_lang}")

    if not text:
        return ("en", False, "empty_query_fallback_en")

    # Non-ASCII check to avoid mistaking French/German accents or CJK/Cyrillic for Vietnamese.
    has_distinct_vi = bool(_DISTINCT_VI_CHAR_RE.search(text))
    has_general_vi_diacritics = detect_vietnamese(text)
    has_vi_stopwords = bool(_VI_FUNCTION_WORDS_RE.search(text))

    ascii_letters = sum(1 for c in text if c.isascii() and c.isalpha())
    non_ascii_letters = sum(1 for c in text if not c.isascii() and c.isalpha())

    if has_distinct_vi or (has_general_vi_diacritics and has_vi_stopwords):
        ascii_terms = _ASCII_TECH_TOKEN_RE.findall(text)
        # Mixed VI-EN if English technical tokens / capitalized model names appear in VI question.
        mixed = any(any(ch.isupper() or ch.isdigit() for ch in tok) or len(tok) >= 4 for tok in ascii_terms)
        reason = "detected_mixed_vi_en" if mixed else "detected_vietnamese"
        return ("vi", mixed, reason)

    if non_ascii_letters > 0 and non_ascii_letters >= ascii_letters * 0.25:
        return ("other", False, "non_vi_non_ascii_fallback_multilingual")

    tokens = text.split()
    if len(tokens) < 3:
        return ("en", False, "low_confidence_short_ascii_fallback_en")

    return ("en", False, "detected_english")


def resolve_retrieval_profile(
    profile_name: str,
    *,
    query: str,
    explicit_language: str | None = None,
) -> RetrievalProfileSpec:
    """Resolve a named retrieval profile or `auto_language` into concrete runtime parameters."""
    name = (profile_name or "english_hybrid_rerank").strip()
    if name in _STATIC_PROFILES:
        lang, mixed, reason = detect_query_language_hint(query, explicit_language=explicit_language)
        base = _STATIC_PROFILES[name]
        return base.model_copy(
            update={
                "detected_language": lang if name == "vietnamese_en" or explicit_language else base.detected_language,
                "is_mixed_language": mixed if name == "vietnamese_en" or lang == "vi" else False,
                "routing_reason": f"{base.routing_reason} ({reason})",
            }
        )

    if name == "auto_language":
        lang, mixed, reason = detect_query_language_hint(query, explicit_language=explicit_language)
        if lang == "vi":
            base = _STATIC_PROFILES["vietnamese_en"]
        elif lang == "en":
            base = _STATIC_PROFILES["english_hybrid_rerank"]
        else:
            # Unknown / unsupported explicit language or non-English non-VI script uses multilingual dense
            base = _STATIC_PROFILES["multilingual_dense"]
        return base.model_copy(
            update={
                "detected_language": lang,
                "is_mixed_language": mixed,
                "routing_reason": f"auto_language->{base.profile_name} ({reason})",
            }
        )

    raise ValueError(
        f"Unsupported retrieval profile '{profile_name}'. Supported: {sorted(SUPPORTED_PROFILE_NAMES)}"
    )
