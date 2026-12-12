from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.models import RetrievedChunk
from app.evaluation.metrics import OUTCOME_CATEGORIES
from app.evaluation.qasper import load_qasper_split
from app.evaluation.runner import run_stage2_qa_for_config
from app.generation.abstention_profiles import AbstentionProfileRegistry
from app.services.llm_provider import create_llm_provider

logger = get_logger(__name__)

PROFILE_ID_BY_CONFIG = {
    "A_minilm_dense_baseline": "all_minilm_l6_v2_dense_norerank_structure_512",
    "D_bgem3_hybrid_rrf": "bge_m3_hybrid_norerank_structure_512",
    "E_bgem3_hybrid_rerank": "bge_m3_hybrid_rerank_structure_512",
}


def _collect_qualitative_examples(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Collect a small bounded set of failure/edge cases for error analysis."""
    wanted = [
        "answerable_false_abstention",
        "unanswerable_false_answer",
        "missing_citation",
        "invalid_citation",
        "llm_request_failure",
        "answerable_answered_incorrect",
    ]
    examples: list[dict[str, str]] = []
    for cat in wanted:
        for rec in records:
            if rec.get("outcome_category") == cat:
                examples.append(
                    {
                        "category": cat,
                        "question_id": str(rec.get("question_id", ""))[:12],
                        "paper_id": str(rec.get("paper_id", "")),
                        "question": str(rec.get("question", ""))[:160],
                        "answer_preview": str(rec.get("answer") or rec.get("error") or "")[:200],
                    }
                )
                break
    return examples


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PaperLens V2 — Live Grounded QA Evaluation on Untouched Held-Out Split (`fresh_test.json`)",
        "",
        f"- **Generated At:** {report['generated_at']}",
        f"- **Split Evaluated:** `{report['split_path']}` (`{report['total_papers']}` papers, `{report['total_questions']}` Qs = `{report['answerable_count']}` answerable, `{report['unanswerable_count']}` unanswerable, ZERO overlap with `dev.json` or inspected `test.json`)",
        f"- **LLM Model:** `{report['llm_model']}` (`request_delay={report['request_delay_seconds']}s`)",
        f"- **Frozen Baseline Reference:** `{report['freeze_manifest_git_sha']}`",
        "",
        "## Strict vs Conditional QA, Citation & Abstention Metrics",
        "",
        "| Config | Threshold (`min_false_abstention`) | Strict F1 | Cond F1 (N) | Strict ROUGE-L | Cond ROUGE-L | Ans Resp Rate | Req Success | Abs Acc | False Abst | False Ans Unans | Cit ID Validity | Cit Coverage | Validly Cited Rate | P50 Gen (ms) | P95 Gen (ms) | Total Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg_name, s2 in report["configs"].items():
        abst = s2["abstention_metrics"]
        cit = s2["citation_metrics"]
        lat = s2["generation_latency"]
        tok = s2["token_usage"]["total_tokens"]
        thresh = s2["abstention_threshold"]
        thresh_str = f"{thresh:.4f}" if thresh is not None else "None"
        lines.append(
            f"| `{cfg_name}` | {thresh_str} | {s2['strict_token_f1']:.4f} | "
            f"{s2['conditional_token_f1']:.4f} ({s2['conditional_answerable_count']}) | "
            f"{s2['strict_rouge_l']:.4f} | {s2['conditional_rouge_l']:.4f} | "
            f"{s2['answerable_response_rate']:.4f} | {s2['request_success_rate']:.4f} | "
            f"{abst['abstention_accuracy']:.4f} | {abst['false_abstention_rate']:.4f} | "
            f"{abst['false_answer_rate_unanswerable']:.4f} | {cit['citation_id_validity']:.4f} | "
            f"{cit['citation_coverage']:.4f} | {cit['validly_cited_answer_rate']:.4f} | "
            f"{lat.get('p50_ms', 0.0):.1f} | {lat.get('p95_ms', 0.0):.1f} | {tok} |"
        )

    lines.extend(["", "## 9-Category Outcome Distribution", ""])
    header = "| Config | " + " | ".join(OUTCOME_CATEGORIES) + " |"
    sep = "|---|" + "|".join(["---:"] * len(OUTCOME_CATEGORIES)) + "|"
    lines.extend([header, sep])
    for cfg_name, s2 in report["configs"].items():
        counts = s2["outcome_counts"]
        vals = " | ".join(str(counts.get(cat, 0)) for cat in OUTCOME_CATEGORIES)
        lines.append(f"| `{cfg_name}` | {vals} |")

    lines.extend(
        [
            "",
            "## Per-Answer-Type Strict Breakdown",
            "",
            "| Config | Answer Type | Count | Cond N | Resp Rate | False Abst | Strict F1 | Cond F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cfg_name, s2 in report["configs"].items():
        for atype, stats in s2["by_answer_type"].items():
            lines.append(
                f"| `{cfg_name}` | `{atype}` | {stats['count']} | {stats['conditional_answered_count']} | "
                f"{stats['answerable_response_rate']:.4f} | {stats['false_abstention_rate']:.4f} | "
                f"{stats['strict_token_f1']:.4f} | {stats['conditional_token_f1']:.4f} |"
            )

    lines.extend(["", "## Qualitative Failure & Edge-Case Samples (`E_bgem3_hybrid_rerank`)", ""])
    e_cfg = report["configs"].get("E_bgem3_hybrid_rerank")
    if e_cfg:
        for ex in _collect_qualitative_examples(e_cfg.get("records", [])):
            lines.append(
                f"- **`{ex['category']}`** (`{ex['question_id']}` / `{ex['paper_id']}`): "
                f"Q: *{ex['question']}* -> `{ex['answer_preview']}`"
            )

    lines.extend(
        [
            "",
            "## Explicit Metric Denominators",
            "",
            "- **Strict Answer Metrics (`strict_token_f1`, `strict_rouge_l`, `strict_exact_match`):** averaged over all `80` eligible answerable questions (`pre_generation_abstained`, `post_generation_abstained`, `missing_citation`, `invalid_citation`, `invalid_response`, and `llm_request_failure` score `0.0`).",
            "- **Conditional Answer Metrics:** averaged only over validly cited, non-abstained answerable responses (`conditional_answerable_count`).",
            "- **Citation Metrics:** `citation_id_validity = valid_tags / (valid_tags + invalid_tags)`; `citation_coverage = responses_with_>=1_valid_cit / non_abstained_valid_responses`; `validly_cited_answer_rate = responses_with_>=1_valid_cit_and_0_invalid_cit / non_abstained_valid_responses`.",
            "",
        ]
    )
    return "\n".join(lines)


async def _run_all(args: argparse.Namespace) -> dict[str, Any]:
    get_settings.cache_clear()
    settings = get_settings().model_copy(update={"llm_max_retries": 5})
    configure_logging(settings.log_level)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    fresh_split = load_qasper_split(suite["fresh_split_path"])
    candidates_all = json.loads(args.candidates.read_text(encoding="utf-8"))
    prof_reg = AbstentionProfileRegistry.from_json_file(suite["abstention_profiles_path"])
    prof_by_id = {p.profile_id: p for p in prof_reg.profiles}

    freeze_sha = "unknown"
    if args.freeze_manifest.exists():
        freeze_sha = json.loads(args.freeze_manifest.read_text(encoding="utf-8")).get(
            "git_commit_sha", "unknown"
        )

    llm_provider = create_llm_provider(settings)
    llm_model = (
        settings.openai_model
        if settings.llm_provider == "openai_compatible"
        else settings.ollama_model
    )

    target_configs = [c["name"] for c in suite["ablation_configs"] if c.get("run_stage2_qa")]
    configs_out: dict[str, Any] = {}

    for cfg_name in target_configs:
        pid = PROFILE_ID_BY_CONFIG.get(cfg_name)
        threshold = prof_by_id[pid].threshold if (pid and pid in prof_by_id) else None
        raw_cands = candidates_all.get(cfg_name, {})
        cands_map = {
            qid: [RetrievedChunk.model_validate(item) for item in items]
            for qid, items in raw_cands.items()
        }
        ckpt_path = args.checkpoint_dir / f"{cfg_name}.json"
        logger.info(
            "Running Stage 2 live QA on fresh_test for %s (profile=%s, threshold=%s)",
            cfg_name,
            pid,
            threshold,
        )
        qa_summary = await run_stage2_qa_for_config(
            config_name=cfg_name,
            questions=fresh_split.questions,
            candidates_by_qid=cands_map,
            llm_provider=llm_provider,
            abstention_threshold=threshold,
            max_context_tokens=settings.max_context_tokens,
            request_delay_seconds=args.request_delay,
            checkpoint_path=ckpt_path,
        )
        qa_summary["abstention_profile_id"] = pid
        configs_out[cfg_name] = qa_summary

        # Detect persistent daily quota exhaustion cleanly without burning subsequent configs
        quota_fails = [
            f
            for f in qa_summary.get("failures", [])
            if "429" in str(f.get("error", "")) or "quota" in str(f.get("error", "")).lower()
        ]
        if len(quota_fails) >= 5:
            raise RuntimeError(
                f"Persistent quota/429 failures during {cfg_name} ({len(quota_fails)} quota errors); "
                f"progress saved at {ckpt_path}."
            )

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "split_path": str(suite["fresh_split_path"]),
        "split_role": "fresh_held_out",
        "total_papers": fresh_split.total_papers,
        "total_questions": fresh_split.total_questions,
        "answerable_count": fresh_split.answerable_count,
        "unanswerable_count": fresh_split.unanswerable_count,
        "freeze_manifest_git_sha": freeze_sha,
        "llm_model": llm_model,
        "request_delay_seconds": args.request_delay,
        "configs": configs_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run live V2 Stage 2 grounded QA benchmark on fresh_test.json with strict R01 metrics."
    )
    parser.add_argument("--suite", type=Path, default=Path("configs/benchmarks/ablation_suite_v2.json"))
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("reports/benchmarks/qasper_ablation_v2_fresh_candidates.json"),
    )
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=Path("reports/validation/benchmark_freeze_manifest.json"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path(".cache/strict_qa_v2_checkpoints"),
    )
    parser.add_argument("--request-delay", type=float, default=4.5)
    parser.add_argument("--out-json", type=Path, default=Path("reports/benchmarks/strict_qa_v2.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/benchmarks/strict_qa_v2.md"))
    args = parser.parse_args()

    report = asyncio.run(_run_all(args))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved strict QA V2 report -> {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
