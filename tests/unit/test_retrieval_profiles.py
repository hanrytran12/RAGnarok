from __future__ import annotations

import pytest

from app.retrieval.profiles import (
    detect_query_language_hint,
    resolve_retrieval_profile,
)


def test_auto_language_routes_english_and_mixed_vietnamese():
    en_prof = resolve_retrieval_profile(
        "auto_language",
        query="What learning rate schedule does Transformer use?",
    )
    assert en_prof.profile_name == "english_hybrid_rerank"
    assert en_prof.retrieval_mode == "hybrid"
    assert en_prof.reranker_enabled is True
    assert en_prof.detected_language == "en"

    vi_mixed = resolve_retrieval_profile(
        "auto_language",
        query="BGE-M3 và Cross-encoder Re-ranking trong bài báo hoạt động như thế nào?",
    )
    assert vi_mixed.profile_name == "vietnamese_en"
    assert vi_mixed.retrieval_mode == "dense"
    assert vi_mixed.reranker_enabled is False
    assert vi_mixed.translate_sparse_for_vi is False
    assert vi_mixed.detected_language == "vi"
    assert vi_mixed.is_mixed_language is True
    assert "detected_mixed_vi_en" in vi_mixed.routing_reason


def test_auto_language_fallbacks_for_unsupported_non_english_and_low_confidence():
    fr_prof = resolve_retrieval_profile(
        "auto_language",
        query="Résumé de la méthode proposée?",
        explicit_language="fr",
    )
    assert fr_prof.profile_name == "multilingual_dense"
    assert fr_prof.retrieval_mode == "dense"
    assert fr_prof.reranker_enabled is False

    short_prof = resolve_retrieval_profile("auto_language", query="BLEU?")
    assert short_prof.profile_name == "english_hybrid_rerank"
    assert "low_confidence" in short_prof.routing_reason

    lang, _, reason = detect_query_language_hint("日本語の要約は何ですか？")
    assert lang == "other"
    assert "non_vi_non_ascii" in reason


def test_explicit_profiles_and_invalid_profile_error():
    bm25_prof = resolve_retrieval_profile("fast_bm25", query="BERT")
    assert bm25_prof.retrieval_mode == "sparse"
    assert bm25_prof.reranker_enabled is False

    with pytest.raises(ValueError, match="Unsupported retrieval profile"):
        resolve_retrieval_profile("nonexistent_profile", query="test")
