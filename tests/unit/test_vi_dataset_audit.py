from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation.qasper import QasperDatasetSplit, QasperQuestion
from app.evaluation.vi_audit import (
    HumanReviewStatus,
    apply_human_review_decisions,
    audit_vi_en_dataset,
    render_vi_en_review_queue_markdown,
)


def _sample_split() -> QasperDatasetSplit:
    return QasperDatasetSplit(
        split_name="test",
        dataset_version="0.3.0",
        license="CC BY 4.0",
        seed=42,
        total_papers=1,
        total_questions=2,
        answerable_count=2,
        unanswerable_count=0,
        paper_ids=["p1"],
        questions=[
            QasperQuestion(
                question_id="q1",
                paper_id="p1",
                paper_title="Paper One",
                question="How many layers does BiLSTM use in 2020?",
                reference_answers=["2 layers"],
                annotated_evidence=["We use a 2-layer BiLSTM encoder."],
                unanswerable=False,
                answer_types=["extractive"],
            ),
            QasperQuestion(
                question_id="q2",
                paper_id="p1",
                paper_title="Paper One",
                question="Did they omit dropout during training?",
                reference_answers=["Yes"],
                annotated_evidence=["We omitted dropout in fine-tuning."],
                unanswerable=False,
                answer_types=["boolean"],
            ),
        ],
    )


def test_audit_detects_missing_ids_duplicates_numbers_polarity_and_qtype():
    split = _sample_split()
    vi_data = {
        "dataset_name": "test_vi",
        "source_split": "splits/test.json",
        "questions": [
            {
                "question_id": "q1",
                "paper_id": "p1",
                "paper_title": "Paper One",
                "question_en": "How many layers does BiLSTM use in 2020?",
                "question_vi": "Mô hình dùng năm 2019?",  # missing BiLSTM, missing 2020, missing bao nhiêu
                "reference_answers": ["2 layers"],
                "annotated_evidence": ["We use a 2-layer BiLSTM encoder."],
                "verification_status": "ai_authored_pending_human_review",
            },
            {
                "question_id": "q1",  # duplicate
                "paper_id": "wrong_paper",
                "paper_title": "Paper One",
                "question_en": "Did they omit dropout during training?",  # mismatches q1 in split
                "question_vi": "Họ không sử dụng dropout đúng không?",  # extra negation vs positive EN boolean
                "reference_answers": ["Yes"],
                "annotated_evidence": [],  # missing evidence
                "verification_status": "ai_authored_pending_human_review",
            },
        ],
    }

    report = audit_vi_en_dataset(vi_data, split)
    assert report.total_questions == 2
    assert report.pending_human_review_count == 2
    assert report.human_approved_count == 0
    assert report.items[0].severity == "warning"
    assert any("numeric value mismatch" in c for c in report.items[0].concerns)
    assert any("BiLSTM" in c for c in report.items[0].concerns)
    assert any("bao nhiêu" in c for c in report.items[0].concerns)

    assert report.items[1].severity == "error"
    assert any("duplicate question_id" in c for c in report.items[1].concerns)
    assert any("paper_id" in c for c in report.items[1].concerns)
    assert any("missing annotated_evidence" in c for c in report.items[1].concerns)
    assert any("Polarity check" in c for c in report.items[1].concerns)

    md = render_vi_en_review_queue_markdown(report)
    assert "PENDING_HUMAN_REVIEW" in md
    assert "q1" in md


def test_audit_valid_boolean_translation_does_not_flag_false_polarity():
    split = _sample_split()
    vi_data = {
        "dataset_name": "test_vi",
        "source_split": "splits/test.json",
        "questions": [
            {
                "question_id": "q2",
                "paper_id": "p1",
                "paper_title": "Paper One",
                "question_en": "Did they omit dropout during training?",
                "question_vi": "Họ có bỏ qua dropout trong quá trình huấn luyện không?",
                "reference_answers": ["Yes"],
                "annotated_evidence": ["We omitted dropout in fine-tuning."],
                "verification_status": "ai_authored_pending_human_review",
            }
        ],
    }

    report = audit_vi_en_dataset(vi_data, split)
    assert report.items_with_errors == 0
    assert report.items_with_warnings == 0
    assert report.items[0].human_review_status == HumanReviewStatus.PENDING_HUMAN_REVIEW


def test_apply_human_decisions_rejects_automated_reviewer_and_applies_real_human(tmp_path: Path):
    ds_path = tmp_path / "vi.json"
    ds_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "question_id": "q1",
                        "question_vi": "Cũ",
                        "verification_status": "ai_authored_pending_human_review",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    bad_dec = tmp_path / "bad.json"
    bad_dec.write_text(
        json.dumps({"reviewer": "ai", "decisions": [{"question_id": "q1", "status": "APPROVED_BY_HUMAN"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Explicit non-automated human"):
        apply_human_review_decisions(ds_path, bad_dec)

    good_dec = tmp_path / "good.json"
    good_dec.write_text(
        json.dumps(
            {
                "reviewer": "Hanry Tran",
                "decisions": [
                    {
                        "question_id": "q1",
                        "status": "APPROVED_BY_HUMAN",
                        "corrected_question_vi": "Bản đã duyệt",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res = apply_human_review_decisions(ds_path, good_dec)
    assert res["approved"] == 1
    updated = json.loads(ds_path.read_text(encoding="utf-8"))
    assert updated["questions"][0]["human_review_status"] == "APPROVED_BY_HUMAN"
    assert updated["questions"][0]["verification_status"] == "human_verified"
    assert updated["questions"][0]["question_vi"] == "Bản đã duyệt"
