from __future__ import annotations

import hashlib
import json
import random
import tarfile
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.domain.models import (
    DocumentBlock,
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
    SourceLocation,
)

logger = get_logger(__name__)

QASPER_VERSION = "0.3.0"
QASPER_LICENSE = "CC BY 4.0"
QASPER_TRAIN_DEV_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
QASPER_TEST_URL = (
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"
)


class QasperQuestion(BaseModel):
    """Normalized QASPER question preserving paper/question IDs, references, and evidence."""

    question_id: str
    paper_id: str
    paper_title: str | None = None
    question: str
    reference_answers: list[str] = Field(default_factory=list)
    annotated_evidence: list[str] = Field(default_factory=list)
    unanswerable: bool = False
    answer_types: list[str] = Field(default_factory=list)


class QasperDatasetSplit(BaseModel):
    """Deterministic paper-level sampled split from QASPER v0.3."""

    split_name: str
    dataset_version: str = QASPER_VERSION
    license: str = QASPER_LICENSE
    seed: int = 42
    total_papers: int
    total_questions: int
    answerable_count: int
    unanswerable_count: int
    paper_ids: list[str] = Field(default_factory=list)
    questions: list[QasperQuestion] = Field(default_factory=list)
    papers: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if not str(member_path).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe tar member path detected: {member.name}")
        tar.extractall(dest_dir, filter="data")


def download_qasper(data_dir: str | Path, *, force: bool = False) -> dict[str, Path]:
    """Download official QASPER v0.3 archives and extract dev/test JSON files."""
    base_dir = Path(data_dir)
    raw_dir = base_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    dev_json = raw_dir / "qasper-dev-v0.3.json"
    test_json = raw_dir / "qasper-test-v0.3.json"
    train_json = raw_dir / "qasper-train-v0.3.json"

    archives = [
        (QASPER_TRAIN_DEV_URL, raw_dir / "qasper-train-dev-v0.3.tgz", dev_json),
        (QASPER_TEST_URL, raw_dir / "qasper-test-and-evaluator-v0.3.tgz", test_json),
    ]

    for url, tgz_path, sentinel in archives:
        if sentinel.exists() and not force:
            logger.info("Using cached QASPER file %s", sentinel)
            continue
        logger.info("Downloading %s -> %s", url, tgz_path)
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with tgz_path.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    handle.write(chunk)
        _safe_extract_tar(tgz_path, raw_dir)

    return {
        "train": train_json,
        "dev": dev_json,
        "test": test_json,
    }


def _extract_answer_payload(
    qa_entry: dict[str, Any],
) -> tuple[bool | None, list[str], list[str], list[str]]:
    """Extract consensus answerability, reference answer strings, evidence, and types."""
    answers = qa_entry.get("answers") or []
    if not answers:
        return None, [], [], []

    unanswerable_flags: list[bool] = []
    references: list[str] = []
    evidences: list[str] = []
    answer_types: list[str] = []

    for item in answers:
        ans = item.get("answer") or {}
        is_unans = bool(ans.get("unanswerable", False))
        unanswerable_flags.append(is_unans)
        if is_unans:
            continue

        spans = [s.strip() for s in (ans.get("extractive_spans") or []) if s and s.strip()]
        free_form = (ans.get("free_form_answer") or "").strip()
        yes_no = ans.get("yes_no")

        if spans:
            references.append(" ".join(spans))
            answer_types.append("extractive")
        if free_form:
            references.append(free_form)
            answer_types.append("abstractive")
        if yes_no is True:
            references.append("Yes")
            answer_types.append("boolean")
        elif yes_no is False:
            references.append("No")
            answer_types.append("boolean")

        for ev in (ans.get("evidence") or []) + (ans.get("highlighted_evidence") or []):
            cleaned = (ev or "").strip()
            if cleaned and cleaned not in evidences:
                evidences.append(cleaned)

    if all(unanswerable_flags):
        return True, [], [], ["unanswerable"]

    # Keep clear answerable annotations that have at least one reference answer and evidence
    if not any(unanswerable_flags) and references and evidences:
        dedup_refs = list(dict.fromkeys(references))
        dedup_types = list(dict.fromkeys(answer_types))
        return False, dedup_refs, evidences, dedup_types

    # Mixed annotator unanswerable disagreement or missing evidence: exclude from benchmark
    return None, [], [], []


def sample_qasper_subset(
    json_path: str | Path,
    *,
    split_name: str,
    max_answerable: int,
    max_unanswerable: int,
    seed: int = 42,
    excluded_paper_ids: set[str] | None = None,
    excluded_question_ids: set[str] | None = None,
) -> QasperDatasetSplit:
    """Deterministically sample answerable and unanswerable QAs at the paper level."""
    raw_text = Path(json_path).read_text(encoding="utf-8")
    raw_papers: dict[str, dict[str, Any]] = json.loads(raw_text)

    blocked_papers = excluded_paper_ids or set()
    blocked_qids = excluded_question_ids or set()

    ordered_pids = [pid for pid in sorted(raw_papers.keys()) if pid not in blocked_papers]
    rng = random.Random(seed)
    rng.shuffle(ordered_pids)

    selected_questions: list[QasperQuestion] = []
    selected_papers: dict[str, dict[str, Any]] = {}
    ans_count = 0
    unans_count = 0

    for pid in ordered_pids:
        if ans_count >= max_answerable and unans_count >= max_unanswerable:
            break

        paper = raw_papers[pid]
        paper_copy = dict(paper)
        paper_copy["id"] = pid
        paper_title = (paper.get("title") or "").strip() or None
        paper_used = False

        for qa in paper.get("qas") or []:
            qid = str(qa.get("question_id") or "")
            q_text = (qa.get("question") or "").strip()
            if not qid or not q_text or qid in blocked_qids:
                continue

            is_unans, refs, evidences, a_types = _extract_answer_payload(qa)
            if is_unans is None:
                continue

            if is_unans and unans_count < max_unanswerable:
                selected_questions.append(
                    QasperQuestion(
                        question_id=qid,
                        paper_id=pid,
                        paper_title=paper_title,
                        question=q_text,
                        reference_answers=[],
                        annotated_evidence=[],
                        unanswerable=True,
                        answer_types=a_types,
                    )
                )
                unans_count += 1
                paper_used = True
            elif not is_unans and ans_count < max_answerable:
                selected_questions.append(
                    QasperQuestion(
                        question_id=qid,
                        paper_id=pid,
                        paper_title=paper_title,
                        question=q_text,
                        reference_answers=refs,
                        annotated_evidence=evidences,
                        unanswerable=False,
                        answer_types=a_types,
                    )
                )
                ans_count += 1
                paper_used = True

            if ans_count >= max_answerable and unans_count >= max_unanswerable:
                break

        if paper_used:
            selected_papers[pid] = paper_copy

    return QasperDatasetSplit(
        split_name=split_name,
        seed=seed,
        total_papers=len(selected_papers),
        total_questions=len(selected_questions),
        answerable_count=ans_count,
        unanswerable_count=unans_count,
        paper_ids=list(selected_papers.keys()),
        questions=selected_questions,
        papers=selected_papers,
    )


def save_qasper_split(split: QasperDatasetSplit, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(split.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_qasper_split(split_path: str | Path) -> QasperDatasetSplit:
    raw = Path(split_path).read_text(encoding="utf-8")
    return QasperDatasetSplit.model_validate_json(raw)


def map_evidence_to_block_ids(
    paper_doc: ParsedDocument,
    evidence_list: list[str],
    *,
    min_substring_chars: int = 40,
) -> dict[int, set[str]]:
    """Map annotated evidence passages to source block_ids inside the same ParsedDocument."""
    from app.evaluation.matching import normalize_text

    normalized_blocks = [
        (block.block_id, normalize_text(block.text))
        for block in paper_doc.blocks
        if block.text and block.text.strip()
    ]
    mapping: dict[int, set[str]] = {}
    for ev_idx, ev_text in enumerate(evidence_list):
        norm_ev = normalize_text(ev_text)
        if not norm_ev:
            continue
        matched_ids: set[str] = set()
        for block_id, norm_blk in normalized_blocks:
            if not norm_blk:
                continue
            if (
                norm_ev == norm_blk
                or (len(norm_ev) >= min_substring_chars and norm_ev in norm_blk)
                or (len(norm_blk) >= min_substring_chars and norm_blk in norm_ev)
            ):
                matched_ids.add(block_id)
        if matched_ids:
            mapping[ev_idx] = matched_ids
    return mapping


def _answer_type_distribution(split: QasperDatasetSplit) -> dict[str, int]:
    counts: dict[str, int] = {}
    for q in split.questions:
        for t in q.answer_types:
            counts[t] = counts.get(t, 0) + 1
    return dict(sorted(counts.items()))


def build_split_manifest(
    splits: dict[str, tuple[Path, str, str]],
) -> dict[str, Any]:
    """Verify strict paper & question-ID isolation across splits and emit manifest metadata."""
    loaded: dict[str, tuple[QasperDatasetSplit, Path, str, str]] = {}
    seen_papers: dict[str, str] = {}
    seen_qids: dict[str, str] = {}

    for label, (path, role, note) in splits.items():
        sp = load_qasper_split(path)
        for pid in sp.paper_ids:
            if pid in seen_papers:
                raise RuntimeError(
                    f"Paper overlap detected between '{seen_papers[pid]}' and '{label}': {pid}"
                )
            seen_papers[pid] = label
        for q in sp.questions:
            if q.question_id in seen_qids:
                raise RuntimeError(
                    f"Question ID overlap between '{seen_qids[q.question_id]}' and '{label}': {q.question_id}"
                )
            seen_qids[q.question_id] = label
        loaded[label] = (sp, path, role, note)

    entries: dict[str, Any] = {}
    for label, (sp, path, role, note) in loaded.items():
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        entries[label] = {
            "path": str(path).replace("\\", "/"),
            "role": role,
            "note": note,
            "dataset_version": sp.dataset_version,
            "license": sp.license,
            "seed": sp.seed,
            "sha256": sha256,
            "total_papers": sp.total_papers,
            "total_questions": sp.total_questions,
            "answerable_count": sp.answerable_count,
            "unanswerable_count": sp.unanswerable_count,
            "answer_type_distribution": _answer_type_distribution(sp),
        }

    return {
        "dataset_name": "allenai/qasper",
        "dataset_version": QASPER_VERSION,
        "license": QASPER_LICENSE,
        "paper_overlap_verified_zero": True,
        "question_id_overlap_verified_zero": True,
        "inclusion_criteria": (
            "Questions with unanimous annotator answerability and at least one reference answer + evidence "
            "for answerable entries, or unanimous unanswerable=True."
        ),
        "exclusion_criteria": (
            "Mixed annotator disagreement on answerability or answerable entries missing reference/evidence."
        ),
        "splits": entries,
    }


def qasper_paper_to_parsed_document(
    paper: dict[str, Any], paper_id: str | None = None
) -> ParsedDocument:
    """Convert a structured QASPER paper JSON object into a normalized ParsedDocument."""
    pid = paper_id or str(paper.get("id") or "unknown_paper")
    title = (paper.get("title") or "").strip() or None
    abstract = (paper.get("abstract") or "").strip() or None

    blocks: list[DocumentBlock] = []
    sections: list[DocumentSection] = []
    order_idx = 0

    if abstract:
        abstract_block = DocumentBlock(
            block_id=f"{pid}_abstract",
            block_type="abstract",
            text=abstract,
            section_path=["Abstract"],
            location=SourceLocation(page_start=None, page_end=None),
            order_index=order_idx,
        )
        order_idx += 1
        blocks.append(abstract_block)
        sections.append(
            DocumentSection(
                section_id=f"{pid}_sec_abstract",
                title="Abstract",
                level=1,
                path=["Abstract"],
                blocks=[abstract_block],
            )
        )

    for sec_idx, sec in enumerate(paper.get("full_text") or []):
        sec_name = (sec.get("section_name") or "").strip() or f"Section {sec_idx + 1}"
        sec_path = [sec_name]
        sec_blocks: list[DocumentBlock] = []

        for p_idx, para in enumerate(sec.get("paragraphs") or []):
            text = (para or "").strip()
            if not text:
                continue
            blk = DocumentBlock(
                block_id=f"{pid}_s{sec_idx}_p{p_idx}",
                block_type="paragraph",
                text=text,
                section_path=sec_path,
                location=SourceLocation(page_start=None, page_end=None),
                order_index=order_idx,
            )
            order_idx += 1
            blocks.append(blk)
            sec_blocks.append(blk)

        if sec_blocks:
            sections.append(
                DocumentSection(
                    section_id=f"{pid}_sec_{sec_idx}",
                    title=sec_name,
                    level=1,
                    path=sec_path,
                    blocks=sec_blocks,
                )
            )

    caption_blocks: list[DocumentBlock] = []
    for fig_idx, fig in enumerate(paper.get("figures_and_tables") or []):
        caption = (fig.get("caption") or "").strip()
        if not caption:
            continue
        blk = DocumentBlock(
            block_id=f"{pid}_fig_{fig_idx}",
            block_type="figure_caption",
            text=caption,
            section_path=["Figures and Tables"],
            location=SourceLocation(page_start=None, page_end=None),
            order_index=order_idx,
        )
        order_idx += 1
        blocks.append(blk)
        caption_blocks.append(blk)

    if caption_blocks:
        sections.append(
            DocumentSection(
                section_id=f"{pid}_sec_figures_tables",
                title="Figures and Tables",
                level=1,
                path=["Figures and Tables"],
                blocks=caption_blocks,
            )
        )

    return ParsedDocument(
        document_id=pid,
        content_hash=f"qasper:{pid}",
        source_filename=f"{pid}.qasper.json",
        title=title,
        abstract=abstract,
        sections=sections,
        blocks=blocks,
        parser_type="qasper_structured",
        warnings=[],
        metadata=DocumentMetadata(
            source_url="https://allenai.org/data/qasper",
            extra={"license": QASPER_LICENSE, "version": QASPER_VERSION},
        ),
    )
