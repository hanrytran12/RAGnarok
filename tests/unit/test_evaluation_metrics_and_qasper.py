from __future__ import annotations

import json
from pathlib import Path

from app.evaluation.matching import (
    chunk_matches_evidence,
    evaluate_evidence_coverage,
    normalize_text,
)
from app.evaluation.metrics import (
    compute_abstention_metrics,
    compute_answer_metrics,
    compute_latency_summary,
    compute_retrieval_metrics,
    strip_citation_tags,
)
from app.evaluation.qasper import qasper_paper_to_parsed_document, sample_qasper_subset


def _build_synthetic_qasper(num_papers: int = 8) -> dict[str, dict]:
    papers: dict[str, dict] = {}
    for idx in range(num_papers):
        pid = f"paper_{idx:03d}"
        papers[pid] = {
            "title": f"Scientific Study {idx}",
            "abstract": f"Abstract of study {idx} showing neural retrieval gains.",
            "full_text": [
                {
                    "section_name": "Introduction",
                    "paragraphs": [
                        f"Paper {idx} introduces HybridSearch with BGE-M3 embeddings and BM25.",
                        "Retrieval quality is measured on scientific question answering.",
                    ],
                },
                {
                    "section_name": "Experiments",
                    "paragraphs": [
                        f"Model {idx} achieved 84.2 F1 on the benchmark dataset with 32 layers.",
                    ],
                },
            ],
            "figures_and_tables": [
                {"caption": f"Table 1: Ablation results for study {idx}.", "file": "t1.png"}
            ],
            "qas": [
                {
                    "question_id": f"{pid}_q_ans_1",
                    "question": "Which retrieval model does the paper introduce?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["HybridSearch with BGE-M3 embeddings and BM25"],
                                "yes_no": None,
                                "free_form_answer": "",
                                "evidence": [
                                    f"Paper {idx} introduces HybridSearch with BGE-M3 embeddings and BM25."
                                ],
                                "highlighted_evidence": [],
                            }
                        }
                    ],
                },
                {
                    "question_id": f"{pid}_q_ans_2",
                    "question": "What F1 score did the model achieve?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["84.2 F1"],
                                "yes_no": None,
                                "free_form_answer": "",
                                "evidence": [
                                    f"Model {idx} achieved 84.2 F1 on the benchmark dataset with 32 layers."
                                ],
                                "highlighted_evidence": [],
                            }
                        }
                    ],
                },
                {
                    "question_id": f"{pid}_q_unans",
                    "question": "How much CO2 was emitted during pretraining?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": True,
                                "extractive_spans": [],
                                "yes_no": None,
                                "free_form_answer": "",
                                "evidence": [],
                                "highlighted_evidence": [],
                            }
                        }
                    ],
                },
            ],
        }
    return papers


def test_qasper_deterministic_paper_level_sampling_and_conversion(tmp_path: Path):
    data_file = tmp_path / "qasper-sample.json"
    data_file.write_text(json.dumps(_build_synthetic_qasper(10)), encoding="utf-8")

    s1 = sample_qasper_subset(
        data_file, split_name="dev", max_answerable=6, max_unanswerable=2, seed=42
    )
    s2 = sample_qasper_subset(
        data_file, split_name="dev", max_answerable=6, max_unanswerable=2, seed=42
    )
    assert s1.questions == s2.questions
    assert sum(1 for q in s1.questions if not q.unanswerable) == 6
    assert sum(1 for q in s1.questions if q.unanswerable) == 2
    assert len(s1.paper_ids) > 0

    parsed = qasper_paper_to_parsed_document(s1.papers[s1.paper_ids[0]])
    assert parsed.parser_type == "qasper_structured"
    assert parsed.title is not None
    assert any(b.section_path == ["Introduction"] for b in parsed.blocks)
    assert any(b.block_type == "figure_caption" for b in parsed.blocks)
    # Structured QASPER has no PDF page numbers -> must stay None
    assert all(b.location.page_start is None for b in parsed.blocks)


def test_evidence_matching_substring_and_token_recall():
    evidences = [
        "We train BGE-M3 using dense, sparse, and multi-vector retrieval objectives on 100 languages.",
        "FLOAT SELECTED: Table 2 shows recall improves from 0.61 to 0.78 after reranking.",
    ]
    chunk_sub = "In Section 3, we train BGE-M3 using dense, sparse, and multi-vector retrieval objectives on 100 languages."
    matched_sub = chunk_matches_evidence(chunk_sub, evidences)
    assert matched_sub == {0}

    chunk_partial = "Table 2 shows recall improves from 0.61 to 0.78 after cross-encoder reranking step."
    matched_partial = chunk_matches_evidence(chunk_partial, evidences)
    assert 1 in matched_partial

    coverage = evaluate_evidence_coverage([chunk_sub], evidences)
    assert coverage.matched_indices == {0}
    assert coverage.unmatched_indices == {1}
    assert normalize_text("Hello,   WORLD!") == "hello world"


def test_retrieval_and_answer_metrics_exact_calculations():
    # Two relevant evidence items total; chunk ranks: [miss, hit(ev0), hit(ev1), miss, miss]
    ranked_matches = [set(), {0}, {1}, set(), set()]
    metrics = compute_retrieval_metrics(ranked_matches, total_relevant=2, ks=(1, 3, 5))

    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 1.0
    assert metrics["recall@5"] == 1.0
    assert metrics["hit_rate@1"] == 0.0
    assert metrics["hit_rate@3"] == 1.0
    assert round(metrics["precision@3"], 4) == round(2 / 3, 4)
    assert round(metrics["precision@5"], 4) == round(2 / 5, 4)
    assert round(metrics["mrr@3"], 4) == 0.5
    assert 0.0 < metrics["ndcg@3"] <= 1.0

    cleaned = strip_citation_tags("The model achieved 84.2 F1 [C1] on dev [C2, C3].")
    assert "[C" not in cleaned
    ans_metrics = compute_answer_metrics(
        "The model achieved 84.2 F1 [C1].",
        ["84.2 F1"],
    )
    assert ans_metrics["token_f1"] > 0.5
    assert ans_metrics["rouge_l"] > 0.4

    abst = compute_abstention_metrics([False, True, True, False], [False, True, False, True])
    assert abst["abstention_accuracy"] == 0.5
    assert abst["unanswerable_precision"] == 0.5
    assert abst["unanswerable_recall"] == 0.5

    lat = compute_latency_summary([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat["p50_ms"] == 30.0
    assert lat["p95_ms"] >= 40.0
