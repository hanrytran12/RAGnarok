from __future__ import annotations

import json
from pathlib import Path

from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.exceptions import LLMProviderError
from app.domain.models import DocumentChunk, RetrievedChunk
from app.evaluation.matching import (
    evaluate_indexing_coverage,
    match_chunk_to_evidence,
    render_fuzzy_match_audit_markdown,
    resolve_document_paper_id,
)
from app.evaluation.metrics import compute_retrieval_metrics
from app.evaluation.qasper import (
    QasperQuestion,
    map_evidence_to_block_ids,
    qasper_paper_to_parsed_document,
    sample_qasper_subset,
)
from app.evaluation.runner import _evaluate_candidates_against_qasper, run_stage2_qa_for_config
from app.services.llm_provider import LLMResponse


def _make_chunk(
    cid: str,
    doc_id: str,
    text: str,
    *,
    source_block_ids: list[str] | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        document_id=doc_id,
        document_title=f"Title {doc_id}",
        text=text,
        section_path=["Section 1"],
        source_block_ids=source_block_ids or [],
        source_filename=f"{doc_id}.qasper.json",
        parser_type="qasper_structured",
        chunk_index=0,
    )


def test_wrong_paper_evidence_match_is_rejected_even_with_identical_text():
    identical_evidence = (
        "We train BGE-M3 using hybrid dense and sparse objectives across 100 languages."
    )
    wrong_paper_chunk = _make_chunk("c_wrong", "paper_B", identical_evidence)
    right_paper_chunk = _make_chunk("c_right", "paper_A", identical_evidence)

    assert resolve_document_paper_id("doc_pdf_123", {"doc_pdf_123": "paper_A"}) == "paper_A"

    wrong_detail = match_chunk_to_evidence(
        wrong_paper_chunk,
        expected_paper_id="paper_A",
        evidence_list=[identical_evidence],
    )
    assert wrong_detail.wrong_paper is True
    assert wrong_detail.matched_indices == set()

    right_detail = match_chunk_to_evidence(
        right_paper_chunk,
        expected_paper_id="paper_A",
        evidence_list=[identical_evidence],
    )
    assert right_detail.wrong_paper is False
    assert right_detail.matched_indices == {0}

    # Corpus-wide runner helper must also enforce paper identity
    question = QasperQuestion(
        question_id="q_cross",
        paper_id="paper_A",
        question="How is BGE-M3 trained?",
        reference_answers=["hybrid dense and sparse"],
        annotated_evidence=[identical_evidence],
        unanswerable=False,
    )
    summary, cov = _evaluate_candidates_against_qasper(
        [question],
        {
            "q_cross": [
                RetrievedChunk(chunk=wrong_paper_chunk, final_score=0.95, final_rank=1),
            ]
        },
        ks=(1, 5),
    )
    assert summary["recall@5"] == 0.0
    assert cov["wrong_paper_candidates_filtered"] == 1


def test_duplicate_overlapping_chunks_do_not_inflate_recall_or_ndcg():
    # Single gold evidence covered twice at ranks 1 and 2; no second gold item retrieved
    ranked_matches = [{0}, {0}, set(), set(), set()]
    metrics = compute_retrieval_metrics(ranked_matches, total_relevant=2, ks=(1, 3, 5))

    assert metrics["evidence_recall@5"] == 0.5
    assert metrics["recall@5"] == 0.5
    # Novel precision counts only chunks introducing new uncovered evidence (1/5), not duplicate (2/5)
    assert metrics["novel_precision@5"] == 0.2
    # Only 1 of 2 unique relevant items covered -> nDCG@5 must be strictly < 1.0 (1.0 / (1.0 + 0.6309))
    assert 0.5 < metrics["ndcg@5"] < 0.7


def test_provenance_block_ids_and_indexing_coverage(tmp_path: Path):
    paper = {
        "id": "paper_1",
        "title": "Test Paper",
        "abstract": "Short abstract.",
        "full_text": [
            {
                "section_name": "Method",
                "paragraphs": ["We use RRF fusion with k=60 across 10 datasets."],
            }
        ],
        "figures_and_tables": [],
    }
    parsed = qasper_paper_to_parsed_document(paper, paper_id="paper_1")
    chunks = StructureAwareTokenChunker(chunk_tokens=512, overlap_tokens=64).chunk(parsed)
    assert any("paper_1_s0_p0" in c.source_block_ids for c in chunks)

    ev_list = ["We use RRF fusion with k=60 across 10 datasets.", "Short"]
    block_map = map_evidence_to_block_ids(parsed, ev_list)
    assert 0 in block_map and "paper_1_s0_p0" in block_map[0]

    detail = match_chunk_to_evidence(
        chunks[-1],
        expected_paper_id="paper_1",
        evidence_list=ev_list,
        evidence_block_map=block_map,
    )
    assert 0 in detail.matched_indices
    assert detail.match_methods[0] == "block_provenance"

    idx_cov = evaluate_indexing_coverage(
        chunks, expected_paper_id="paper_1", evidence_list=ev_list, evidence_block_map=block_map
    )
    assert idx_cov.total_gold == 2

    audit_md = render_fuzzy_match_audit_markdown(
        [{"question_id": "q1", "paper_id": "paper_1", "evidence": ev_list[1], "method": "token_recall", "ambiguous": True, "chunk_preview": "Short"}]
    )
    assert "AWAITING HUMAN INSPECTION" in audit_md.upper()


async def test_strict_qa_denominators_cover_abstention_failures_and_missing_citations():
    def _q(qid: str, unans: bool = False, ans_type: str = "extractive", ref: str = "BGE-M3"):
        return QasperQuestion(
            question_id=qid,
            paper_id="p1",
            question=f"Question {qid}?",
            reference_answers=[] if unans else [ref],
            annotated_evidence=[] if unans else [f"{ref} is used."],
            unanswerable=unans,
            answer_types=["unanswerable"] if unans else [ans_type],
        )

    questions = [
        _q("q_ans_ok", False, "extractive", "BGE-M3"),
        _q("q_ans_pre_abstain", False, "extractive", "BM25"),
        _q("q_ans_post_abstain", False, "abstractive", "RRF merges lists"),
        _q("q_ans_missing_cit", False, "boolean", "Yes"),
        _q("q_ans_invalid_cit", False, "boolean", "No"),
        _q("q_ans_llm_fail", False, "extractive", "CUDA"),
        _q("q_unans_ok", True),
        _q("q_unans_false_ans", True),
        _q("q_unans_llm_fail", True),
    ]
    c_good = _make_chunk("c1", "p1", "BGE-M3 merges lists.")
    candidates_by_qid = {
        q.question_id: (
            []
            if q.question_id == "q_ans_pre_abstain"
            else [RetrievedChunk(chunk=c_good, final_score=0.9, final_rank=1)]
        )
        for q in questions
    }

    replies = {
        "Question q_ans_ok?": LLMResponse(content="BGE-M3 [C1].", model="stub", provider="stub"),
        "Question q_ans_post_abstain?": LLMResponse(
            content="INSUFFICIENT_EVIDENCE: Missing RRF detail.", model="stub", provider="stub"
        ),
        "Question q_ans_missing_cit?": LLMResponse(
            content="Yes, definitely.", model="stub", provider="stub"
        ),
        "Question q_ans_invalid_cit?": LLMResponse(
            content="No [C99].", model="stub", provider="stub"
        ),
        "Question q_ans_llm_fail?": LLMProviderError("HTTP 502"),
        "Question q_unans_ok?": LLMResponse(
            content="INSUFFICIENT_EVIDENCE: Not discussed.", model="stub", provider="stub"
        ),
        "Question q_unans_false_ans?": LLMResponse(
            content="42 GPUs [C1].", model="stub", provider="stub"
        ),
        "Question q_unans_llm_fail?": LLMProviderError("timeout"),
    }

    class _ScriptedLLM:
        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            for key, outcome in replies.items():
                if key in user_prompt:
                    if isinstance(outcome, Exception):
                        raise outcome
                    return outcome
            raise AssertionError(f"Unexpected prompt: {user_prompt}")

    summary = await run_stage2_qa_for_config(
        config_name="strict_test",
        questions=questions,
        candidates_by_qid=candidates_by_qid,
        llm_provider=_ScriptedLLM(),
        abstention_threshold=0.5,
    )

    assert summary["total_questions"] == 9
    assert summary["attempted_llm_requests"] == 8  # q_ans_pre_abstain skipped LLM call
    assert summary["failed_requests"] == 2
    assert summary["denominators"]["total_answerable"] == 6
    assert summary["denominators"]["total_unanswerable"] == 3

    # Only 1 of 6 answerable questions passed validly cited; others (pre/post abstain, missing/invalid cit, fail) score 0
    assert summary["conditional_answerable_count"] == 1
    assert summary["conditional_token_f1"] == 1.0
    assert abs(summary["strict_token_f1"] - (1.0 / 6.0)) < 1e-3

    # Requests failures must NEVER count as successful abstentions (only 1 of 3 unans succeeded)
    abst = summary["abstention_metrics"]
    assert abs(abst["unanswerable_recall"] - (1.0 / 3.0)) < 1e-3
    assert abs(summary["request_success_rate"] - (6.0 / 8.0)) < 1e-3
    assert summary["citation_metrics"]["missing_citation_rate"] > 0.0
    assert summary["citation_metrics"]["invalid_citation_rate"] > 0.0
    assert sum(summary["outcome_counts"].values()) == 9
    assert "extractive" in summary["by_answer_type"]
    assert "boolean" in summary["by_answer_type"]


def test_qasper_exclusion_prevents_dev_or_inspected_paper_overlap(tmp_path: Path):
    raw_papers = {}
    for idx in range(12):
        pid = f"p_{idx:02d}"
        raw_papers[pid] = {
            "title": f"Paper {idx}",
            "abstract": "Abstract",
            "full_text": [{"section_name": "S1", "paragraphs": [f"Text for {pid}"]}],
            "figures_and_tables": [],
            "qas": [
                {
                    "question_id": f"{pid}_q1",
                    "question": "What?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["Text"],
                                "yes_no": None,
                                "free_form_answer": "",
                                "evidence": [f"Text for {pid}"],
                                "highlighted_evidence": [],
                            }
                        }
                    ],
                }
            ],
        }
    raw_path = tmp_path / "raw_test.json"
    raw_path.write_text(json.dumps(raw_papers), encoding="utf-8")

    inspected = sample_qasper_subset(
        raw_path, split_name="test", max_answerable=4, max_unanswerable=0, seed=42
    )
    fresh = sample_qasper_subset(
        raw_path,
        split_name="fresh_test",
        max_answerable=4,
        max_unanswerable=0,
        seed=2026,
        excluded_paper_ids=set(inspected.paper_ids),
        excluded_question_ids={q.question_id for q in inspected.questions},
    )
    assert set(inspected.paper_ids).isdisjoint(set(fresh.paper_ids))
    assert len(fresh.questions) == 4
