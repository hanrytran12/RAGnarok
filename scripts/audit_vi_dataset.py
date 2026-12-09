from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.evaluation.qasper import load_qasper_split
from app.evaluation.vi_audit import (
    apply_human_review_decisions,
    audit_vi_en_dataset,
    render_vi_en_review_queue_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Vietnamese-English QASPER evaluation dataset and generate human-review queue."
    )
    parser.add_argument(
        "--dataset",
        default="data/eval/qasper_vi_en.json",
        help="Path to Vietnamese-English dataset JSON.",
    )
    parser.add_argument(
        "--source-split",
        default=None,
        help="Override source QASPER split path (defaults to dataset's source_split).",
    )
    parser.add_argument(
        "--out-md",
        default="reports/validation/vi_en_review_queue.md",
        help="Markdown review queue output path.",
    )
    parser.add_argument(
        "--out-json",
        default="reports/validation/vi_en_audit_summary.json",
        help="Machine-readable audit summary output path.",
    )
    parser.add_argument(
        "--apply-decisions",
        default=None,
        help="Optional explicit human review decisions JSON path to apply before re-generating the queue.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if args.apply_decisions:
        result = apply_human_review_decisions(dataset_path, Path(args.apply_decisions))
        print(f"Applied human review decisions: {result}")

    vi_payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    split_path = Path(args.source_split or vi_payload.get("source_split", "data/qasper/splits/test.json"))
    source_split = load_qasper_split(split_path)
    report = audit_vi_en_dataset(vi_payload, source_split)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_vi_en_review_queue_markdown(report), encoding="utf-8")

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(
        f"Audited {report.total_questions} questions | errors={report.items_with_errors}, "
        f"warnings={report.items_with_warnings}, info={report.items_with_info}, "
        f"pending_human={report.pending_human_review_count}"
    )


if __name__ == "__main__":
    main()
