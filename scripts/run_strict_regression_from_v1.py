from __future__ import annotations

import argparse
import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.evaluation.metrics import OUTCOME_CATEGORIES, compute_strict_qa_metrics
from app.evaluation.qasper import load_qasper_split


def _prepare_record(raw: dict[str, Any]) -> dict[str, Any]:
    rec = copy.deepcopy(raw)
    if "pre_generation_abstained" not in rec:
        rec["pre_generation_abstained"] = bool(
            rec.get("abstained_pred")
            and float(rec.get("latency_ms", 0.0) or 0.0) == 0.0
            and not rec.get("failed")
        )
    return rec


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# V1 -> V2 Offline Strict R01 Regression Re-Scoring (`inspected_regression`: `test.json`)",
        "",
        "> [!NOTE]",
        "> Zero new LLM calls were run. All 300 saved Stage 2 responses (`A`, `D`, `E` x 100 Qs) from preserved `reports/benchmarks/qasper_ablation_v1.json` were re-scored using `compute_strict_qa_metrics` so pre/post abstentions, missing citations, invalid citations, and request failures cannot silently drop from denominators.",
        "",
        "## V1 Historical Lenient vs V2 Strict Comparison",
        "",
        "| Config | V1 Lenient F1 | V2 Strict F1 | V2 Cond F1 (N) | Answerable Resp Rate | Abs Acc | False Abst Rate | False Ans Unans | Cit ID Validity | Cit Coverage | Validly Cited Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg_name, row in report["configs"].items():
        v1 = row["v1_reported"]
        s2 = row["v2_strict"]
        abst = s2["abstention_metrics"]
        cit = s2["citation_metrics"]
        lines.append(
            f"| `{cfg_name}` | {v1['answerable_token_f1']:.4f} | {s2['strict_token_f1']:.4f} | "
            f"{s2['conditional_token_f1']:.4f} ({s2['conditional_answerable_count']}) | "
            f"{s2['answerable_response_rate']:.4f} | {abst['abstention_accuracy']:.4f} | "
            f"{abst['false_abstention_rate']:.4f} | {abst['false_answer_rate_unanswerable']:.4f} | "
            f"{cit['citation_id_validity']:.4f} | {cit['citation_coverage']:.4f} | "
            f"{cit['validly_cited_answer_rate']:.4f} |"
        )

    lines.extend(["", "## 9-Category Outcome Distribution", ""])
    header = "| Config | " + " | ".join(OUTCOME_CATEGORIES) + " |"
    sep = "|---|" + "|".join(["---:"] * len(OUTCOME_CATEGORIES)) + "|"
    lines.extend([header, sep])
    for cfg_name, row in report["configs"].items():
        counts = row["v2_strict"]["outcome_counts"]
        vals = " | ".join(str(counts.get(cat, 0)) for cat in OUTCOME_CATEGORIES)
        lines.append(f"| `{cfg_name}` | {vals} |")

    lines.extend(["", "## Per-Answer-Type Strict Breakdown", ""])
    lines.append("| Config | Answer Type | Count | Conditional N | Resp Rate | False Abst | Strict F1 | Cond F1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for cfg_name, row in report["configs"].items():
        for atype, stats in row["v2_strict"]["by_answer_type"].items():
            lines.append(
                f"| `{cfg_name}` | `{atype}` | {stats['count']} | {stats['conditional_answered_count']} | "
                f"{stats['answerable_response_rate']:.4f} | {stats['false_abstention_rate']:.4f} | "
                f"{stats['strict_token_f1']:.4f} | {stats['conditional_token_f1']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Explicit Metric Denominators",
            "",
            "- **Strict Token F1 / ROUGE-L / EM:** `total_answerable` (all answerable questions with reference answers; false abstentions, missing/invalid citations, empty outputs, and LLM failures score `0.0`).",
            "- **Conditional Token F1 / ROUGE-L / EM:** `conditional_answerable_count` (only validly cited non-abstained answerable responses).",
            "- **Citation ID Validity:** `valid_tags / (valid_tags + invalid_tags)` across all non-abstained valid responses.",
            "- **Citation Coverage:** `responses_with_any_valid_cit / non_abstained_valid_responses`.",
            "- **Validly Cited Answer Rate:** `responses_with_>=1_valid_cit_AND_0_invalid_cit / non_abstained_valid_responses`.",
            "- **False Abstention Rate:** `false_abstentions / total_answerable`.",
            "- **False Answer Rate (Unanswerable):** `false_answers_unanswerable / total_unanswerable`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-score saved V1 Stage 2 records offline using strict R01 metrics."
    )
    parser.add_argument("--v1-json", type=Path, default=Path("reports/benchmarks/qasper_ablation_v1.json"))
    parser.add_argument("--test-split", type=Path, default=Path("data/qasper/splits/test.json"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("reports/benchmarks/strict_qa_v2_regression.json"),
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("reports/benchmarks/strict_qa_v2_regression.md"),
    )
    args = parser.parse_args()

    v1 = json.loads(args.v1_json.read_text(encoding="utf-8"))
    test_split = load_qasper_split(args.test_split)

    configs_out: dict[str, Any] = {}
    for cfg_name, s2 in v1.get("stage2_qa_results", {}).items():
        raw_records = [_prepare_record(r) for r in s2.get("records", [])]
        strict_metrics = compute_strict_qa_metrics(raw_records, test_split.questions)
        configs_out[cfg_name] = {
            "v1_reported": {
                "answerable_token_f1": s2.get("answerable_token_f1"),
                "answerable_rouge_l": s2.get("answerable_rouge_l"),
                "answerable_exact_match": s2.get("answerable_exact_match"),
                "citation_id_validity_rate": s2.get("citation_id_validity_rate"),
                "abstention_metrics": s2.get("abstention_metrics"),
                "failed_requests": s2.get("failed_requests"),
            },
            "v2_strict": strict_metrics,
        }

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_v1_artifact": str(args.v1_json),
        "split": str(args.test_split),
        "split_role": "inspected_regression",
        "zero_new_llm_calls": True,
        "configs": configs_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved offline strict R01 regression report -> {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
