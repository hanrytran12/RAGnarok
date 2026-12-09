from __future__ import annotations

import re

from pydantic import BaseModel, Field

_FLOAT_PREFIX_RE = re.compile(r"^\s*FLOAT\s+SELECTED:\s*", re.IGNORECASE)
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


class EvidenceCoverageReport(BaseModel):
    """Summary of how many gold evidence passages are matched by retrieved/indexed chunks."""

    total_gold: int
    matched_indices: set[int] = Field(default_factory=set)
    unmatched_indices: set[int] = Field(default_factory=set)
    coverage_rate: float


def normalize_text(text: str) -> str:
    """Lowercase, strip QASPER FLOAT prefix and punctuation, and collapse whitespace."""
    cleaned = _FLOAT_PREFIX_RE.sub("", text).lower().replace("_", " ")
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def chunk_matches_evidence(
    chunk_text: str,
    evidence_list: list[str],
    *,
    min_substring_chars: int = 40,
    token_recall_threshold: float = 0.60,
) -> set[int]:
    """Return 0-based indices of annotated evidence passages matched by chunk_text."""
    norm_chunk = normalize_text(chunk_text)
    if not norm_chunk or not evidence_list:
        return set()
    chunk_tokens = set(norm_chunk.split())

    matched: set[int] = set()
    for idx, evidence in enumerate(evidence_list):
        norm_ev = normalize_text(evidence)
        if not norm_ev:
            continue

        if len(norm_ev) >= min_substring_chars and norm_ev in norm_chunk:
            matched.add(idx)
            continue
        if len(norm_chunk) >= min_substring_chars and norm_chunk in norm_ev:
            matched.add(idx)
            continue

        ev_tokens = set(norm_ev.split())
        if not ev_tokens:
            continue
        overlap = len(ev_tokens & chunk_tokens)
        ev_recall = overlap / len(ev_tokens)
        chunk_recall = overlap / len(chunk_tokens) if len(chunk_tokens) >= 8 else 0.0
        if ev_recall >= token_recall_threshold or chunk_recall >= token_recall_threshold:
            matched.add(idx)

    return matched


def evaluate_evidence_coverage(
    chunks: list[str],
    evidence_list: list[str],
    *,
    min_substring_chars: int = 40,
    token_recall_threshold: float = 0.60,
) -> EvidenceCoverageReport:
    """Measure which gold evidence passages appear across a list of chunks."""
    matched: set[int] = set()
    for chunk_text in chunks:
        matched.update(
            chunk_matches_evidence(
                chunk_text,
                evidence_list,
                min_substring_chars=min_substring_chars,
                token_recall_threshold=token_recall_threshold,
            )
        )
    all_indices = set(range(len(evidence_list)))
    unmatched = all_indices - matched
    total = len(evidence_list)
    rate = len(matched) / total if total > 0 else 1.0
    return EvidenceCoverageReport(
        total_gold=total,
        matched_indices=matched,
        unmatched_indices=unmatched,
        coverage_rate=rate,
    )
