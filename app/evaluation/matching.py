from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from app.domain.models import DocumentChunk

_FLOAT_PREFIX_RE = re.compile(r"^\s*FLOAT\s+SELECTED:\s*", re.IGNORECASE)
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


class EvidenceCoverageReport(BaseModel):
    """Summary of how many gold evidence passages are matched by retrieved/indexed chunks."""

    total_gold: int
    matched_indices: set[int] = Field(default_factory=set)
    unmatched_indices: set[int] = Field(default_factory=set)
    ambiguous_indices: set[int] = Field(default_factory=set)
    wrong_paper_filtered: int = 0
    coverage_rate: float


class EvidenceMatchDetail(BaseModel):
    """Detailed document-aware match outcome between one chunk and annotated evidence."""

    matched_indices: set[int] = Field(default_factory=set)
    match_methods: dict[int, str] = Field(default_factory=dict)
    ambiguous_indices: set[int] = Field(default_factory=set)
    wrong_paper: bool = False


def normalize_text(text: str) -> str:
    """Lowercase, strip QASPER FLOAT prefix and punctuation, and collapse whitespace."""
    cleaned = _FLOAT_PREFIX_RE.sub("", text).lower().replace("_", " ")
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def resolve_document_paper_id(
    document_id: str,
    paper_id_map: dict[str, str] | None = None,
) -> str:
    """Resolve a chunk's document_id to a canonical QASPER paper_id."""
    if paper_id_map and document_id in paper_id_map:
        return paper_id_map[document_id]
    if document_id.startswith("qasper:"):
        return document_id.removeprefix("qasper:")
    return document_id


def _match_text_against_evidence(
    norm_chunk: str,
    evidence_list: list[str],
    *,
    source_block_ids: set[str] | None = None,
    evidence_block_map: dict[int, set[str]] | None = None,
    min_substring_chars: int = 40,
    token_recall_threshold: float = 0.60,
) -> EvidenceMatchDetail:
    if not norm_chunk or not evidence_list:
        return EvidenceMatchDetail()

    chunk_tokens = set(norm_chunk.split())
    matched: set[int] = set()
    methods: dict[int, str] = {}
    ambiguous: set[int] = set()

    for idx, evidence in enumerate(evidence_list):
        if (
            evidence_block_map
            and idx in evidence_block_map
            and source_block_ids
            and (source_block_ids & evidence_block_map[idx])
        ):
            matched.add(idx)
            methods[idx] = "block_provenance"
            continue

        norm_ev = normalize_text(evidence)
        if not norm_ev:
            continue

        if norm_ev == norm_chunk:
            matched.add(idx)
            methods[idx] = "exact_normalized"
            continue

        if len(norm_ev) >= min_substring_chars and norm_ev in norm_chunk:
            matched.add(idx)
            methods[idx] = "substring"
            continue

        if len(norm_chunk) >= min_substring_chars and norm_chunk in norm_ev:
            matched.add(idx)
            methods[idx] = "substring"
            continue

        ev_tokens = set(norm_ev.split())
        if not ev_tokens:
            continue
        overlap = len(ev_tokens & chunk_tokens)
        ev_recall = overlap / len(ev_tokens)
        chunk_recall = overlap / len(chunk_tokens) if len(chunk_tokens) >= 8 else 0.0
        if ev_recall >= token_recall_threshold or chunk_recall >= token_recall_threshold:
            matched.add(idx)
            methods[idx] = "token_recall"
            if len(norm_ev) < min_substring_chars or len(ev_tokens) < 6 or overlap < 5:
                ambiguous.add(idx)

    return EvidenceMatchDetail(
        matched_indices=matched,
        match_methods=methods,
        ambiguous_indices=ambiguous,
        wrong_paper=False,
    )


def match_chunk_to_evidence(
    chunk: DocumentChunk,
    expected_paper_id: str,
    evidence_list: list[str],
    *,
    paper_id_map: dict[str, str] | None = None,
    evidence_block_map: dict[int, set[str]] | None = None,
    min_substring_chars: int = 40,
    token_recall_threshold: float = 0.60,
) -> EvidenceMatchDetail:
    """Verify target paper identity FIRST, then match chunk against annotated evidence."""
    resolved_pid = resolve_document_paper_id(chunk.document_id, paper_id_map)
    if resolved_pid != expected_paper_id:
        return EvidenceMatchDetail(wrong_paper=True)

    return _match_text_against_evidence(
        normalize_text(chunk.text),
        evidence_list,
        source_block_ids=set(chunk.source_block_ids),
        evidence_block_map=evidence_block_map,
        min_substring_chars=min_substring_chars,
        token_recall_threshold=token_recall_threshold,
    )


def chunk_matches_evidence(
    chunk_text: str,
    evidence_list: list[str],
    *,
    min_substring_chars: int = 40,
    token_recall_threshold: float = 0.60,
) -> set[int]:
    """Text-only compatibility helper returning 0-based matched evidence indices."""
    detail = _match_text_against_evidence(
        normalize_text(chunk_text),
        evidence_list,
        min_substring_chars=min_substring_chars,
        token_recall_threshold=token_recall_threshold,
    )
    return detail.matched_indices


def evaluate_indexing_coverage(
    chunks: list[DocumentChunk],
    expected_paper_id: str,
    evidence_list: list[str],
    *,
    paper_id_map: dict[str, str] | None = None,
    evidence_block_map: dict[int, set[str]] | None = None,
    min_substring_chars: int = 40,
    token_recall_threshold: float = 0.60,
) -> EvidenceCoverageReport:
    """Measure how much annotated gold evidence is representable in indexed chunks."""
    matched: set[int] = set()
    ambiguous: set[int] = set()
    wrong_paper_filtered = 0
    for chunk in chunks:
        detail = match_chunk_to_evidence(
            chunk,
            expected_paper_id,
            evidence_list,
            paper_id_map=paper_id_map,
            evidence_block_map=evidence_block_map,
            min_substring_chars=min_substring_chars,
            token_recall_threshold=token_recall_threshold,
        )
        if detail.wrong_paper:
            wrong_paper_filtered += 1
            continue
        matched.update(detail.matched_indices)
        ambiguous.update(detail.ambiguous_indices)

    all_indices = set(range(len(evidence_list)))
    unmatched = all_indices - matched
    total = len(evidence_list)
    rate = len(matched) / total if total > 0 else 1.0
    return EvidenceCoverageReport(
        total_gold=total,
        matched_indices=matched,
        unmatched_indices=unmatched,
        ambiguous_indices=ambiguous,
        wrong_paper_filtered=wrong_paper_filtered,
        coverage_rate=rate,
    )


def evaluate_evidence_coverage(
    chunks: list[str],
    evidence_list: list[str],
    *,
    min_substring_chars: int = 40,
    token_recall_threshold: float = 0.60,
) -> EvidenceCoverageReport:
    """Text-only evidence coverage helper preserving backward compatibility."""
    matched: set[int] = set()
    ambiguous: set[int] = set()
    for chunk_text in chunks:
        detail = _match_text_against_evidence(
            normalize_text(chunk_text),
            evidence_list,
            min_substring_chars=min_substring_chars,
            token_recall_threshold=token_recall_threshold,
        )
        matched.update(detail.matched_indices)
        ambiguous.update(detail.ambiguous_indices)
    all_indices = set(range(len(evidence_list)))
    unmatched = all_indices - matched
    total = len(evidence_list)
    rate = len(matched) / total if total > 0 else 1.0
    return EvidenceCoverageReport(
        total_gold=total,
        matched_indices=matched,
        unmatched_indices=unmatched,
        ambiguous_indices=ambiguous,
        coverage_rate=rate,
    )


def render_fuzzy_match_audit_markdown(samples: list[dict[str, Any]]) -> str:
    """Render an inspection sheet for non-exact/fuzzy evidence matches (not a completed human audit)."""
    lines = [
        "# Fuzzy & Non-Exact Evidence Matching Audit Queue",
        "",
        "> **STATUS: AUTOMATED FUZZY-MATCH AUDIT — AWAITING HUMAN INSPECTION.**",
        "> Automated provenance/substring/token matching generated this table for manual verification.",
        "> Do NOT treat this artifact as a completed independent human review until inspected.",
        "",
        f"- Sampled Matches: `{len(samples)}`",
        "",
        "| # | QID (prefix) | Paper ID | Match Method | Ambiguous | Gold Evidence (Preview) | Chunk Preview | Human Verdict |",
        "|---:|---|---|---|---:|---|---|---|",
    ]
    for idx, row in enumerate(samples, start=1):
        qid = str(row.get("question_id", ""))[:10]
        pid = str(row.get("paper_id", ""))
        method = str(row.get("method", "unknown"))
        amb = "Yes" if row.get("ambiguous") else "No"
        ev = str(row.get("evidence", "")).replace("\n", " ").replace("|", "\\|")[:110]
        ch = str(row.get("chunk_preview", "")).replace("\n", " ").replace("|", "\\|")[:110]
        lines.append(
            f"| {idx} | `{qid}` | `{pid}` | `{method}` | {amb} | {ev} | {ch} | `PENDING_HUMAN_REVIEW` |"
        )
    return "\n".join(lines) + "\n"
