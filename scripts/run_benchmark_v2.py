from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.index_fingerprint import compute_index_fingerprint
from app.core.logging import configure_logging, get_logger
from app.evaluation.matching import render_fuzzy_match_audit_markdown
from app.evaluation.qasper import QasperDatasetSplit, load_qasper_split
from app.evaluation.runner import (
    AblationExperimentConfig,
    BenchmarkRunner,
    ChunkingSpec,
)
from app.generation.abstention_profiles import AbstentionProfileRegistry

logger = get_logger(__name__)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _build_freeze_manifest(
    suite_path: Path,
    suite: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    settings = get_settings()
    dev_path = Path(suite["dev_split_path"])
    reg_path = Path(suite["regression_split_path"])
    fresh_path = Path(suite["fresh_split_path"])
    prof_path = Path(suite["abstention_profiles_path"])

    # Compute fingerprints for all evaluated runtime/benchmark configurations.
    fp_bgem3_512 = compute_index_fingerprint(
        settings.model_copy(
            update={
                "embedding_model_name": "BAAI/bge-m3",
                "chunking_strategy": "structure_aware",
                "structure_chunk_tokens": 512,
                "structure_chunk_overlap_tokens": 64,
            }
        ),
        embedding_dim=1024,
    )
    fp_minilm_512 = compute_index_fingerprint(
        settings.model_copy(
            update={
                "embedding_model_name": "all-MiniLM-L6-v2",
                "chunking_strategy": "structure_aware",
                "structure_chunk_tokens": 512,
                "structure_chunk_overlap_tokens": 64,
            }
        ),
        embedding_dim=384,
    )
    fp_minilm_rec = compute_index_fingerprint(
        settings.model_copy(
            update={
                "embedding_model_name": "all-MiniLM-L6-v2",
                "chunking_strategy": "recursive",
                "chunk_size": 1000,
                "chunk_overlap": 200,
            }
        ),
        embedding_dim=384,
    )

    manifest = {
        "frozen_at": datetime.now(UTC).isoformat(),
        "git_commit_sha": _git_head(),
        "suite_config_path": str(suite_path),
        "suite_config_sha256": _sha256_file(suite_path),
        "abstention_profiles_sha256": _sha256_file(prof_path),
        "dataset_splits_sha256": {
            "dev": _sha256_file(dev_path),
            "inspected_regression": _sha256_file(reg_path),
            "fresh_held_out": _sha256_file(fresh_path),
        },
        "model_identifiers": {
            "baseline_embedding": "all-MiniLM-L6-v2",
            "multilingual_embedding": "BAAI/bge-m3",
            "reranker": "BAAI/bge-reranker-v2-m3",
            "llm_provider": settings.llm_provider,
            "llm_model": (
                settings.openai_model
                if settings.llm_provider == "openai_compatible"
                else settings.ollama_model
            ),
        },
        "index_fingerprints": {
            "bgem3_structure_512": fp_bgem3_512.model_dump(mode="json"),
            "minilm_structure_512": fp_minilm_512.model_dump(mode="json"),
            "minilm_recursive_1000_200": fp_minilm_rec.model_dump(mode="json"),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _verify_split_disjointness(
    dev_split: QasperDatasetSplit,
    reg_split: QasperDatasetSplit,
    fresh_split: QasperDatasetSplit,
) -> None:
    d_p, r_p, f_p = set(dev_split.paper_ids), set(reg_split.paper_ids), set(fresh_split.paper_ids)
    assert not (d_p & r_p), f"Overlap dev & reg papers: {d_p & r_p}"
    assert not (d_p & f_p), f"Overlap dev & fresh papers: {d_p & f_p}"
    assert not (r_p & f_p), f"Overlap reg & fresh papers: {r_p & f_p}"

    d_q = {q.question_id for q in dev_split.questions}
    r_q = {q.question_id for q in reg_split.questions}
    f_q = {q.question_id for q in fresh_split.questions}
    assert not (d_q & r_q) and not (d_q & f_q) and not (r_q & f_q), "Question ID overlap detected"


def _attach_calibrated_profiles(
    ablation_results: dict[str, Any],
    prof_reg: AbstentionProfileRegistry,
) -> None:
    profile_id_by_cfg = {
        "H0_minilm_recursive_1000_200": None,
        "A_minilm_dense_baseline": "all_minilm_l6_v2_dense_norerank_structure_512",
        "B_bgem3_dense": "bge_m3_dense_norerank_structure_512",
        "C_bm25_sparse": "sparse_sparse_norerank_structure_512",
        "D_bgem3_hybrid_rrf": "bge_m3_hybrid_norerank_structure_512",
        "E_bgem3_hybrid_rerank": "bge_m3_hybrid_rerank_structure_512",
    }
    by_id = {p.profile_id: p for p in prof_reg.profiles}
    for cfg_name, res in ablation_results.items():
        pid = profile_id_by_cfg.get(cfg_name)
        if pid and pid in by_id:
            res["runtime_abstention_profile_id"] = pid
            res["runtime_calibrated_threshold"] = by_id[pid].threshold
        else:
            res["runtime_abstention_profile_id"] = None
            res["runtime_calibrated_threshold"] = res.get("calibrated_threshold")


def _run_split_stage1(
    *,
    settings: Any,
    dev_split: QasperDatasetSplit,
    eval_split: QasperDatasetSplit,
    split_tag: str,
    suite: dict[str, Any],
    prof_reg: AbstentionProfileRegistry,
    include_chunking_study: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    final_top_k = int(suite.get("final_top_k", 5))
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    h0_raw = suite["historical_baseline"]
    h0_chunk_cfg = h0_raw["chunking"]
    h0_spec = ChunkingSpec(**h0_chunk_cfg)
    h0_cfg = AblationExperimentConfig.model_validate(h0_raw)

    struct_spec = ChunkingSpec(**suite["structure_chunking"])
    configs = [AblationExperimentConfig.model_validate(c) for c in suite["ablation_configs"]]

    # 1. Historical recursive baseline architecture (separate from constant structure_512 A-E)
    logger.info("[%s] Running H0 historical recursive baseline architecture", split_tag)
    h0_runner = BenchmarkRunner(
        work_dir=f".cache/bench_v2_{split_tag}_h0_{ts}", settings=settings
    )
    h0_report = h0_runner.run_stage1_suite(
        dev_split=dev_split,
        test_split=eval_split,
        ablation_configs=[h0_cfg],
        chunking_spec=h0_spec,
        final_top_k=final_top_k,
        run_chunking_study=False,
    )

    # 2. Optional dev-only chunking comparison recorded once without altering frozen structure_512
    chunking_study = []
    if include_chunking_study:
        study_runner = BenchmarkRunner(
            work_dir=f".cache/bench_v2_{split_tag}_study_{ts}", settings=settings
        )
        chunking_study, _ = study_runner.run_chunking_study(
            dev_split=dev_split, final_top_k=final_top_k
        )

    # 3. Main constant-chunking ablation A-E
    logger.info("[%s] Running constant structure_512 A-E ablation", split_tag)
    ae_runner = BenchmarkRunner(
        work_dir=f".cache/bench_v2_{split_tag}_ae_{ts}", settings=settings
    )
    ae_report = ae_runner.run_stage1_suite(
        dev_split=dev_split,
        test_split=eval_split,
        ablation_configs=configs,
        chunking_spec=struct_spec,
        final_top_k=final_top_k,
        run_chunking_study=False,
    )

    combined_results = {}
    combined_results.update(h0_report["ablation_results"])
    combined_results.update(ae_report["ablation_results"])
    _attach_calibrated_profiles(combined_results, prof_reg)

    combined_candidates = {}
    combined_candidates.update(h0_report["stage1_candidates"])
    combined_candidates.update(ae_report["stage1_candidates"])

    split_summary = {
        "split_role": split_tag,
        "dataset": ae_report["dataset"],
        "selected_chunking": ae_report["selected_chunking"],
        "chunking_study_dev": chunking_study,
        "ablation_results": combined_results,
    }
    return split_summary, combined_candidates


def _render_md(report: dict[str, Any]) -> str:
    manifest = report["freeze_manifest"]
    lines = [
        "# PaperLens V2 — Corrected QASPER Stage 1 Retrieval Ablation Report",
        "",
        "> [!IMPORTANT]",
        "> V2 enforces R02 document-aware matching (`resolved_paper_id == expected_paper_id`), provenance block IDs where matched, novelty-gain deduplication (overlapping duplicate hits cannot inflate recall or nDCG > 1.0), and separate reporting of `H0` (`recursive_1000_200`) vs constant `structure_512` `A`–`E`.",
        "",
        f"- **Frozen Commit SHA:** `{manifest['git_commit_sha']}`",
        f"- **Dev Split:** `data/qasper/splits/dev.json` (`sha256:{manifest['dataset_splits_sha256']['dev'][:12]}`)",
        f"- **Inspected Regression Split:** `data/qasper/splits/test.json` (`sha256:{manifest['dataset_splits_sha256']['inspected_regression'][:12]}`)",
        f"- **Fresh Held-Out Split:** `data/qasper/splits/fresh_test.json` (`sha256:{manifest['dataset_splits_sha256']['fresh_held_out'][:12]}`)",
        "- **Disjointness:** 0 overlapping paper IDs and 0 overlapping question IDs across dev, regression, and fresh splits.",
        "",
    ]

    for split_key, title in [
        ("fresh_held_out", "Fresh Held-Out Split (`fresh_test.json` — Untouched Final Retrieval Benchmark)"),
        ("inspected_regression", "Inspected Regression Split (`test.json` — Same Questions as V1 Under R02 Rules)"),
    ]:
        sp = report["splits"][split_key]
        lines.extend(
            [
                f"## {title}",
                "",
                f"- Papers: `{sp['dataset']['test_papers']}` | Questions: `{sp['dataset']['test_questions']}` (`{sp['dataset']['test_answerable']}` answerable, `{sp['dataset']['test_unanswerable']}` unanswerable)",
                "",
                "### Paper-Scoped Retrieval Metrics (`@5` & Indexing Coverage)",
                "",
                "| Config | Chunking | Recall@1 | Recall@3 | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Idx Cov | Top-5 Cov | Mean Latency (ms) | Peak VRAM (MB) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cfg_name, row in sp["ablation_results"].items():
            m = row["paper_scoped_metrics"]
            cov = row["paper_scoped_coverage"]
            lat = row["paper_scoped_latency"]["warmed_total_latency"]["mean_ms"]
            chk = row["chunking"]["name"]
            lines.append(
                f"| `{cfg_name}` | `{chk}` | {m.get('recall@1', 0):.4f} | {m.get('recall@3', 0):.4f} | "
                f"{m.get('recall@5', 0):.4f} | {m.get('novel_precision@5', 0):.4f} | {m.get('mrr@5', 0):.4f} | "
                f"{m.get('ndcg@5', 0):.4f} | {cov.get('indexing_gold_evidence_coverage_rate', 0):.4f} | "
                f"{cov.get('gold_evidence_coverage_rate', 0):.4f} | {lat:.1f} | {row.get('peak_vram_mb', 0):.1f} |"
            )

        lines.extend(
            [
                "",
                "### Corpus-Wide Retrieval Metrics (Cross-Paper Candidates Filtered by R02 Identity Check)",
                "",
                "| Config | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Wrong-Paper Filtered | Mean Latency (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cfg_name, row in sp["ablation_results"].items():
            m = row["corpus_wide_metrics"]
            cov = row["corpus_wide_coverage"]
            lat = row["corpus_wide_latency"]["warmed_total_latency"]["mean_ms"]
            lines.append(
                f"| `{cfg_name}` | {m.get('recall@1', 0):.4f} | {m.get('recall@3', 0):.4f} | "
                f"{m.get('recall@5', 0):.4f} | {m.get('mrr@5', 0):.4f} | {m.get('ndcg@5', 0):.4f} | "
                f"{cov.get('wrong_paper_candidates_filtered', 0)} | {lat:.1f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2 Stage 1 benchmarks with freeze manifest and R02 audit.")
    parser.add_argument("--suite", type=Path, default=Path("configs/benchmarks/ablation_suite_v2.json"))
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=Path("reports/validation/benchmark_freeze_manifest.json"),
    )
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/benchmarks"))
    parser.add_argument(
        "--fuzzy-audit-out",
        type=Path,
        default=Path("reports/validation/fuzzy_match_audit.md"),
    )
    args = parser.parse_args()

    settings = get_settings()
    settings.apply_cache_env()
    configure_logging(settings.log_level)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    manifest = _build_freeze_manifest(args.suite, suite, args.freeze_manifest)
    logger.info("Wrote freeze manifest -> %s (git=%s)", args.freeze_manifest, manifest["git_commit_sha"])
    if args.freeze_only:
        return

    dev_split = load_qasper_split(suite["dev_split_path"])
    reg_split = load_qasper_split(suite["regression_split_path"])
    fresh_split = load_qasper_split(suite["fresh_split_path"])
    _verify_split_disjointness(dev_split, reg_split, fresh_split)

    prof_reg = AbstentionProfileRegistry.from_json_file(suite["abstention_profiles_path"])

    reg_summary, reg_cands = _run_split_stage1(
        settings=settings,
        dev_split=dev_split,
        eval_split=reg_split,
        split_tag="inspected_regression",
        suite=suite,
        prof_reg=prof_reg,
        include_chunking_study=True,
    )
    fresh_summary, fresh_cands = _run_split_stage1(
        settings=settings,
        dev_split=dev_split,
        eval_split=fresh_split,
        split_tag="fresh_held_out",
        suite=suite,
        prof_reg=prof_reg,
        include_chunking_study=False,
    )

    # Collect bounded fuzzy-match samples for human audit artifact (never claimed completed automatically)
    audit_samples: list[dict[str, Any]] = []
    for sp_summary in (reg_summary, fresh_summary):
        for cfg_row in sp_summary["ablation_results"].values():
            for cov_key in ("paper_scoped_coverage", "corpus_wide_coverage"):
                audit_samples.extend(cfg_row.get(cov_key, {}).get("fuzzy_audit_samples", []))
    dedup_audit: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for s in audit_samples:
        key = (str(s.get("question_id")), str(s.get("method")))
        if key not in seen_pairs:
            seen_pairs.add(key)
            dedup_audit.append(s)
        if len(dedup_audit) >= 40:
            break

    args.fuzzy_audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.fuzzy_audit_out.write_text(
        render_fuzzy_match_audit_markdown(dedup_audit), encoding="utf-8"
    )

    # Strip large fuzzy_audit_samples list from ablation JSON once exported cleanly to fuzzy_match_audit.md
    for sp_summary in (reg_summary, fresh_summary):
        for cfg_row in sp_summary["ablation_results"].values():
            for cov_key in ("paper_scoped_coverage", "corpus_wide_coverage"):
                cfg_row.get(cov_key, {}).pop("fuzzy_audit_samples", None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "qasper_ablation_v2_regression_candidates.json").write_text(
        json.dumps(reg_cands, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "qasper_ablation_v2_fresh_candidates.json").write_text(
        json.dumps(fresh_cands, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "run_id": suite["run_id"],
        "freeze_manifest": manifest,
        "splits": {
            "inspected_regression": reg_summary,
            "fresh_held_out": fresh_summary,
        },
    }
    json_path = args.out_dir / "qasper_ablation_v2.json"
    md_path = args.out_dir / "qasper_ablation_v2.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_md(report), encoding="utf-8")
    logger.info("Saved V2 Stage 1 reports -> %s, %s, and %s", json_path, md_path, args.fuzzy_audit_out)


if __name__ == "__main__":
    main()
