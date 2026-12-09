from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.evaluation.qasper import QasperDatasetSplit, QasperQuestion

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")
# Technical acronyms or capitalized identifiers like BERT, F1, NER, BiLSTM, GraphSAGE, QA, EL.
_TECH_TERM_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9A-Za-z-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9-]*)\b")
_VI_CHAR_RE = re.compile(
    r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)

# Common English question starters that are NOT technical acronyms.
_IGNORE_TECH_TOKENS = {
    "AI",  # kept when needed, but usually fine; keep specific ignore list minimal:
    "I",
    "US",
    "UK",
    "PDF",
}

_EN_BOOL_PREFIX_RE = re.compile(
    r"^\s*(?:do|does|did|is|are|was|were|can|could|will|would|have|has|had|should)\b",
    re.IGNORECASE,
)
_VI_BOOL_PATTERN_RE = re.compile(
    r"(?:\bcó\b.*\bkhông\s*\??$|\bhay không\s*\??$|\bphải không\s*\??$)",
    re.IGNORECASE,
)
_EN_NEGATION_RE = re.compile(
    r"\b(?:not|never|without|cannot|can't|don't|doesn't|didn't|won't|wouldn't|isn't|aren't|neither|nor|fail\w*|lack\w*|exclude\w*)\b",
    re.IGNORECASE,
)
_VI_NEGATION_RE = re.compile(
    r"\b(?:không thể|không sử dụng|không dùng|không bao gồm|không phải|không có|chưa|chẳng|thiếu|loại trừ|ngoại trừ|mà không|không cần)\b",
    re.IGNORECASE,
)


class HumanReviewStatus(str, Enum):
    PENDING_HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"
    APPROVED_BY_HUMAN = "APPROVED_BY_HUMAN"
    CORRECTION_REQUIRED = "CORRECTION_REQUIRED"
    REJECTED_BY_HUMAN = "REJECTED_BY_HUMAN"


class ViEnAuditItem(BaseModel):
    question_id: str
    paper_id: str
    paper_title: str = ""
    question_en: str = ""
    question_vi: str = ""
    answer_type: str = "unknown"
    expected_answer_preview: str = ""
    evidence_preview: str = ""
    evidence_count: int = 0
    verification_status: str = "ai_authored_pending_human_review"
    human_review_status: HumanReviewStatus = HumanReviewStatus.PENDING_HUMAN_REVIEW
    concerns: list[str] = Field(default_factory=list)
    suggested_correction: str | None = None
    severity: str = "ok"  # ok | info | warning | error


class ViEnAuditReport(BaseModel):
    dataset_name: str
    source_split: str
    total_questions: int
    items_with_errors: int
    items_with_warnings: int
    items_with_info: int
    pending_human_review_count: int
    human_approved_count: int
    correction_required_count: int
    rejected_count: int
    items: list[ViEnAuditItem]


def _classify_qasper_answer_type(q: QasperQuestion | None, ref_answers: list[str]) -> str:
    if q is not None:
        if q.unanswerable:
            return "unanswerable"
        if "boolean" in q.answer_types:
            return "boolean"
        if "extractive" in q.answer_types:
            return "extractive"
        if "abstractive" in q.answer_types:
            return "abstractive"
    lowered = [a.strip().lower() for a in ref_answers if a and a.strip()]
    if any(a in {"yes", "no"} for a in lowered):
        return "boolean"
    return "extractive/abstractive" if lowered else "unknown"


def _extract_tech_terms(text: str) -> set[str]:
    terms = set(_TECH_TERM_RE.findall(text or ""))
    return {t for t in terms if t not in {"I"}}


def _detect_question_type_mismatch(question_en: str, question_vi: str) -> str | None:
    en = (question_en or "").strip().lower()
    vi = (question_vi or "").strip().lower()
    if not en or not vi:
        return None

    if _EN_BOOL_PREFIX_RE.match(en) and not _VI_BOOL_PATTERN_RE.search(vi):
        return "Question-type mismatch: English yes/no question lacks Vietnamese boolean framing ('có ... không?')."
    if en.startswith(("how many ", "how much ")) and not any(
        tok in vi for tok in ("bao nhiêu", "mấy", "số lượng")
    ):
        return "Question-type mismatch: 'How many/much' expected quantitative Vietnamese phrasing ('bao nhiêu' / 'số lượng')."
    if re.match(r"^(?:who|whose|whom)\b", en) and not any(
        tok in vi for tok in ("ai", "những ai", "tác giả nào", "người nào")
    ):
        return "Question-type mismatch: 'Who' question does not use 'ai / người nào / tác giả nào'."
    if re.match(r"^(?:why)\b", en) and not any(
        tok in vi for tok in ("tại sao", "vì sao", "lý do", "do đâu")
    ):
        return "Question-type mismatch: 'Why' question does not use 'tại sao / vì sao / lý do'."
    return None


def _detect_polarity_mismatch(question_en: str, question_vi: str) -> str | None:
    en_neg = bool(_EN_NEGATION_RE.search(question_en or ""))
    # Strip trailing Vietnamese boolean question marker "không?" before checking negative polarity.
    vi_body = re.sub(r"\bkhông\s*\??$", "", (question_vi or "").strip(), flags=re.IGNORECASE)
    vi_neg = bool(_VI_NEGATION_RE.search(vi_body))
    if en_neg and not vi_neg:
        return "Polarity check: English question contains negation cue, but Vietnamese body appears affirmative."
    if vi_neg and not en_neg:
        return "Polarity check: Vietnamese question contains negation phrase not found in English source."
    return None


def _map_human_status(raw_status: str) -> HumanReviewStatus:
    normalized = (raw_status or "").strip().upper()
    if normalized == HumanReviewStatus.APPROVED_BY_HUMAN.value:
        return HumanReviewStatus.APPROVED_BY_HUMAN
    if normalized == HumanReviewStatus.CORRECTION_REQUIRED.value:
        return HumanReviewStatus.CORRECTION_REQUIRED
    if normalized == HumanReviewStatus.REJECTED_BY_HUMAN.value:
        return HumanReviewStatus.REJECTED_BY_HUMAN
    return HumanReviewStatus.PENDING_HUMAN_REVIEW


def audit_vi_en_dataset(
    vi_data: dict[str, Any],
    source_split: QasperDatasetSplit,
) -> ViEnAuditReport:
    """Run automated integrity & translation-drift checks over a VI-EN QASPER dataset."""
    split_by_qid = {q.question_id: q for q in source_split.questions}
    valid_paper_ids = set(source_split.paper_ids) | {q.paper_id for q in source_split.questions}

    seen_qids: set[str] = set()
    items: list[ViEnAuditItem] = []

    for row in vi_data.get("questions", []):
        qid = str(row.get("question_id", "")).strip()
        pid = str(row.get("paper_id", "")).strip()
        paper_title = str(row.get("paper_title", "")).strip()
        q_en = str(row.get("question_en", "")).strip()
        q_vi = str(row.get("question_vi", "")).strip()
        ref_answers = [str(a) for a in row.get("reference_answers", [])]
        evidence = [str(e) for e in row.get("annotated_evidence", [])]
        ver_status = str(row.get("verification_status", "ai_authored_pending_human_review"))
        human_status = _map_human_status(str(row.get("human_review_status", "")))

        concerns: list[str] = []
        severity = "ok"
        suggested: str | None = None

        src_q = split_by_qid.get(qid)
        if not qid or src_q is None:
            concerns.append("ERROR: question_id missing or not present in source QASPER split.")
            severity = "error"
        if not pid or pid not in valid_paper_ids:
            concerns.append("ERROR: paper_id missing or not present in source QASPER split.")
            severity = "error"
        elif src_q is not None and src_q.paper_id != pid:
            concerns.append(
                f"ERROR: paper_id '{pid}' does not match source split paper_id '{src_q.paper_id}'."
            )
            severity = "error"

        if qid and qid in seen_qids:
            concerns.append("ERROR: duplicate question_id entry in dataset.")
            severity = "error"
        if qid:
            seen_qids.add(qid)

        if not q_en:
            concerns.append("ERROR: missing question_en.")
            severity = "error"
        elif src_q is not None and q_en.strip() != src_q.question.strip():
            concerns.append("ERROR: question_en differs from canonical source split question.")
            severity = "error"

        if not evidence:
            concerns.append("ERROR: missing annotated_evidence.")
            severity = "error"

        if not q_vi:
            concerns.append("ERROR: empty question_vi.")
            severity = "error"
        elif q_vi.strip().lower() == q_en.strip().lower():
            concerns.append("ERROR: question_vi is identical to English source (untranslated).")
            severity = "error"
            suggested = "Translate question into Vietnamese while preserving technical nouns."
        elif not _VI_CHAR_RE.search(q_vi):
            concerns.append(
                "WARNING: question_vi contains no Vietnamese diacritics (possible untranslated or ASCII-only string)."
            )
            if severity == "ok":
                severity = "warning"

        # Numerical fidelity check
        nums_en = _NUMBER_RE.findall(q_en)
        nums_vi = _NUMBER_RE.findall(q_vi)
        if sorted(nums_en) != sorted(nums_vi):
            concerns.append(
                f"WARNING: numeric value mismatch (EN={nums_en or '[]'}, VI={nums_vi or '[]'})."
            )
            if severity == "ok":
                severity = "warning"
            suggested = f"Ensure numeric values {nums_en} match exactly in question_vi."

        # Technical acronym / scientific identifier preservation
        en_terms = _extract_tech_terms(q_en)
        missing_terms = sorted(t for t in en_terms if t.lower() not in q_vi.lower())
        if missing_terms:
            concerns.append(
                f"INFO: English uppercase/technical tokens not verbatim in question_vi: {missing_terms} (verify translated vs omitted terminology)."
            )
            if severity == "ok":
                severity = "info"

        # Polarity check
        polarity_issue = _detect_polarity_mismatch(q_en, q_vi)
        if polarity_issue:
            concerns.append(f"WARNING: {polarity_issue}")
            if severity == "ok":
                severity = "warning"

        # Question type consistency
        qtype_issue = _detect_question_type_mismatch(q_en, q_vi)
        if qtype_issue:
            concerns.append(f"WARNING: {qtype_issue}")
            if severity == "ok":
                severity = "warning"

        answer_type = _classify_qasper_answer_type(src_q, ref_answers)
        ans_preview = ref_answers[0].replace("\n", " ")[:180] if ref_answers else "(none)"
        ev_preview = evidence[0].replace("\n", " ")[:220] if evidence else "(none)"

        items.append(
            ViEnAuditItem(
                question_id=qid,
                paper_id=pid,
                paper_title=paper_title,
                question_en=q_en,
                question_vi=q_vi,
                answer_type=answer_type,
                expected_answer_preview=ans_preview,
                evidence_preview=ev_preview,
                evidence_count=len(evidence),
                verification_status=ver_status,
                human_review_status=human_status,
                concerns=concerns,
                suggested_correction=suggested,
                severity=severity,
            )
        )

    return ViEnAuditReport(
        dataset_name=str(vi_data.get("dataset_name", "qasper_vi_en")),
        source_split=str(vi_data.get("source_split", "")),
        total_questions=len(items),
        items_with_errors=sum(1 for i in items if i.severity == "error"),
        items_with_warnings=sum(1 for i in items if i.severity == "warning"),
        items_with_info=sum(1 for i in items if i.severity == "info"),
        pending_human_review_count=sum(
            1 for i in items if i.human_review_status == HumanReviewStatus.PENDING_HUMAN_REVIEW
        ),
        human_approved_count=sum(
            1 for i in items if i.human_review_status == HumanReviewStatus.APPROVED_BY_HUMAN
        ),
        correction_required_count=sum(
            1 for i in items if i.human_review_status == HumanReviewStatus.CORRECTION_REQUIRED
        ),
        rejected_count=sum(
            1 for i in items if i.human_review_status == HumanReviewStatus.REJECTED_BY_HUMAN
        ),
        items=items,
    )


def render_vi_en_review_queue_markdown(report: ViEnAuditReport) -> str:
    """Render the human-review queue Markdown document listing all audited entries."""
    lines = [
        "# Vietnamese-English QASPER Translation Review Queue",
        "",
        "> [!IMPORTANT]",
        "> Automated integrity checks verify structural linkage, numerals, acronyms, polarity cues, and question types.",
        "> **Automated audit NEVER marks a translation as human-verified.** Only explicit human reviewer decisions applied via `--apply-decisions` may promote items out of `PENDING_HUMAN_REVIEW`.",
        "",
        "## Summary",
        "",
        f"- **Dataset:** `{report.dataset_name}` (`{report.source_split}`)",
        f"- **Total questions:** {report.total_questions}",
        f"- **Errors:** {report.items_with_errors}",
        f"- **Warnings:** {report.items_with_warnings}",
        f"- **Informational terminology notices:** {report.items_with_info}",
        f"- **PENDING_HUMAN_REVIEW:** {report.pending_human_review_count}",
        f"- **APPROVED_BY_HUMAN:** {report.human_approved_count}",
        f"- **CORRECTION_REQUIRED:** {report.correction_required_count}",
        f"- **REJECTED_BY_HUMAN:** {report.rejected_count}",
        "",
        "## How to Record Human Review Decisions",
        "",
        "Create a JSON decisions file matching:",
        "```json",
        "{",
        '  "reviewer": "Your Name",',
        '  "reviewed_at": "2026-12-10",',
        '  "decisions": [',
        "    {",
        '      "question_id": "52868394eb2b3b37eb5f47f51c06ad53061f4495",',
        '      "status": "APPROVED_BY_HUMAN",',
        '      "corrected_question_vi": null,',
        '      "notes": "Accurate translation preserving dataset terminology"',
        "    }",
        "  ]",
        "}",
        "```",
        "Then apply decisions with:",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe scripts/audit_vi_dataset.py --apply-decisions path\\to\\decisions.json",
        "```",
        "",
        "## Review Queue",
        "",
    ]

    for idx, item in enumerate(report.items, start=1):
        concerns_md = (
            "None"
            if not item.concerns
            else "; ".join(item.concerns)
        )
        suggestion_md = item.suggested_correction or "None"
        lines.extend(
            [
                f"### {idx}. `{item.question_id}` (Paper `{item.paper_id}`)",
                "",
                f"- **Paper Title:** {item.paper_title}",
                f"- **Answer Type:** `{item.answer_type}`",
                f"- **Human Review Status:** `{item.human_review_status.value}`",
                f"- **Dataset Verification Label:** `{item.verification_status}`",
                f"- **Original English Question:** {item.question_en}",
                f"- **Existing Vietnamese Question:** {item.question_vi}",
                f"- **Expected Answer Preview:** {item.expected_answer_preview}",
                f"- **Relevant Evidence Reference ({item.evidence_count} spans):** {item.evidence_preview}",
                f"- **Automatically Identified Concerns:** {concerns_md}",
                f"- **Suggested Correction:** {suggestion_md}",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def apply_human_review_decisions(
    vi_dataset_path: Path,
    decisions_path: Path,
) -> dict[str, int]:
    """Apply explicit human-authored review decisions without permitting autonomous approval."""
    decisions_payload = json.loads(decisions_path.read_text(encoding="utf-8"))
    reviewer = str(decisions_payload.get("reviewer", "")).strip()
    if not reviewer or reviewer.lower() in {"ai", "bot", "auto", "automated", "assistant", "llm"}:
        raise ValueError(
            "Explicit non-automated human `reviewer` identity is required to update human review status."
        )

    vi_payload = json.loads(vi_dataset_path.read_text(encoding="utf-8"))
    by_qid = {str(d["question_id"]): d for d in decisions_payload.get("decisions", [])}

    updated = 0
    approved = 0
    for row in vi_payload.get("questions", []):
        qid = str(row.get("question_id", ""))
        decision = by_qid.get(qid)
        if not decision:
            continue
        status = _map_human_status(str(decision.get("status", "")))
        row["human_review_status"] = status.value
        row["reviewed_by"] = reviewer
        if decision.get("corrected_question_vi"):
            row["question_vi"] = str(decision["corrected_question_vi"]).strip()
        if decision.get("notes"):
            row["review_notes"] = str(decision["notes"])
        if status == HumanReviewStatus.APPROVED_BY_HUMAN:
            row["verification_status"] = "human_verified"
            approved += 1
        else:
            row["verification_status"] = "ai_authored_pending_human_review"
        updated += 1

    # Only mark dataset-level verification_note as partially/fully reviewed if rows are approved.
    total = len(vi_payload.get("questions", []))
    total_approved = sum(
        1
        for r in vi_payload.get("questions", [])
        if r.get("human_review_status") == HumanReviewStatus.APPROVED_BY_HUMAN.value
    )
    vi_payload["human_review_progress"] = f"{total_approved}/{total}"
    vi_dataset_path.write_text(
        json.dumps(vi_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"updated": updated, "approved": approved, "total_approved": total_approved}
