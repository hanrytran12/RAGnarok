from __future__ import annotations

import argparse
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.evaluation.qasper import load_qasper_split
from app.evaluation.runner import (
    AblationExperimentConfig,
    BenchmarkRunner,
    ChunkingSpec,
    _build_retriever,
    _chunk_split,
)
from app.generation.abstention_profiles import (
    AbstentionProfile,
    evaluate_calibration_objectives,
)
from app.retrieval.reranker import NoOpReranker

logger = get_logger(__name__)


def _distribution_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "max": 0.0, "mean": 0.0}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "min": round(ordered[0], 6),
        "p25": round(ordered[max(0, int(0.25 * (n - 1)))], 6),
        "median": round(statistics.median(ordered), 6),
        "p75": round(ordered[max(0, int(0.75 * (n - 1)))], 6),
        "max": round(ordered[-1], 6),
        "mean": round(statistics.fmean(ordered), 6),
    }


def _profile_id_for_cfg(cfg: AblationExperimentConfig, chunking_name: str) -> str:
    emb_short = (
        "sparse"
        if not cfg.embedding_model
        else cfg.embedding_model.split("/")[-1].lower().replace("-", "_")
    )
    rr = "rerank" if cfg.reranker_enabled else "norerank"
    return f"{emb_short}_{cfg.retrieval_mode}_{rr}_{chunking_name}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate runtime abstention profiles exclusively on QASPER dev split (0 LLM calls)."
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("configs/benchmarks/ablation_suite.json"),
    )
    parser.add_argument(
        "--objective",
        default="min_false_abstention",
        choices=[
            "answerable_f1",
            "unanswerable_f1",
            "min_false_abstention",
            "min_false_answer",
            "selective_risk_coverage",
        ],
        help="Calibration objective selected for runtime abstention policy.",
    )
    parser.add_argument(
        "--out-profiles",
        type=Path,
        default=Path("configs/abstention_profiles.json"),
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("reports/validation/abstention_calibration_dev.json"),
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    dev_split = load_qasper_split(suite["dev_split_path"])
    final_top_k = int(suite.get("final_top_k", 5))
    configs = [AblationExperimentConfig.model_validate(c) for c in suite["ablation_configs"]]

    chunking_spec = ChunkingSpec(
        name="structure_512",
        strategy="structure_aware",
        chunk_tokens=settings.structure_chunk_tokens,
        overlap_tokens=settings.structure_chunk_overlap_tokens,
    )
    dev_chunks, _ = _chunk_split(dev_split, chunking_spec)

    runner = BenchmarkRunner(work_dir=".cache/calibration_indexes", settings=settings)
    embedder_cache: dict[str, Any] = {}
    dev_stores: dict[str, Any] = {}

    profiles: list[AbstentionProfile] = []
    calibration_details: dict[str, Any] = {}

    try:
        for cfg in configs:
            need_dense = cfg.retrieval_mode in {"dense", "hybrid"}
            emb_key = cfg.embedding_model or "__sparse_only__"

            for existing_key in list(embedder_cache.keys()):
                if existing_key != emb_key:
                    embedder_cache.pop(existing_key).unload()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            embedder = None
            if need_dense:
                assert cfg.embedding_model is not None
                if emb_key not in embedder_cache:
                    embedder_cache[emb_key] = runner._embedding_factory(
                        cfg.embedding_model,
                        device=settings.embedding_device,
                        batch_size=cfg.batch_size,
                        use_fp16=cfg.use_fp16,
                    )
                embedder = embedder_cache[emb_key]

            if emb_key not in dev_stores:
                dev_stores[emb_key] = runner._build_indexes(
                    split_label="dev",
                    chunks=dev_chunks,
                    chunking_name=f"{chunking_spec.name}_{emb_key.replace('/', '_')}",
                    embedder=embedder,
                    build_dense=embedder is not None,
                    build_sparse=True,
                )

            dev_vstore, dev_bstore, _ = dev_stores[emb_key]
            reranker: Any = (
                runner._reranker_factory(
                    cfg.reranker_model,
                    device=settings.reranker_device,
                    batch_size=cfg.batch_size,
                    max_length=settings.reranker_max_length,
                    use_fp16=cfg.use_fp16,
                )
                if cfg.reranker_enabled
                else NoOpReranker()
            )
            cand_k = (
                max(final_top_k, cfg.dense_top_k, cfg.sparse_top_k)
                if cfg.reranker_enabled
                else final_top_k
            )

            try:
                retriever = _build_retriever(cfg, embedder, dev_vstore, dev_bstore)
                cands_scoped, _ = runner._run_queries(
                    questions=dev_split.questions,
                    retriever=retriever,
                    reranker=reranker,
                    candidate_k=cand_k,
                    final_top_k=final_top_k,
                    paper_scoped=True,
                )

                scores = [
                    float(cands_scoped[q.question_id][0].final_score)
                    if cands_scoped.get(q.question_id)
                    else 0.0
                    for q in dev_split.questions
                ]
                labels = [not q.unanswerable for q in dev_split.questions]
                ans_scores = [s for s, a in zip(scores, labels, strict=True) if a]
                unans_scores = [s for s, a in zip(scores, labels, strict=True) if not a]

                objectives = evaluate_calibration_objectives(
                    scores, labels, max_false_abstention_guard=0.25
                )
                chosen = objectives[args.objective]
                profile_id = _profile_id_for_cfg(cfg, chunking_spec.name)

                # Sparse-only runtime relies on BM25 over active embedding store; store active embedding or bge-m3 note
                prof = AbstentionProfile(
                    profile_id=profile_id,
                    embedding_model=cfg.embedding_model or settings.embedding_model_name,
                    retrieval_mode=cfg.retrieval_mode,
                    chunking_strategy=chunking_spec.strategy,
                    chunk_tokens=chunking_spec.chunk_tokens,
                    chunk_overlap=chunking_spec.overlap_tokens,
                    similarity_metric="cosine",
                    rrf_k=cfg.rrf_k,
                    rrf_dense_weight=settings.rrf_dense_weight,
                    rrf_sparse_weight=settings.rrf_sparse_weight,
                    reranker_enabled=cfg.reranker_enabled,
                    reranker_model=cfg.reranker_model or settings.reranker_model_name,
                    candidate_k=cand_k,
                    final_top_k=final_top_k,
                    language="en",
                    calibration_dataset=str(suite["dev_split_path"]),
                    calibration_objective=args.objective,
                    threshold=float(chosen["threshold"]),
                    dev_metrics={
                        k: round(float(v), 4) for k, v in chosen.items() if k != "threshold"
                    },
                )
                profiles.append(prof)
                calibration_details[cfg.name] = {
                    "profile_id": profile_id,
                    "selected_objective": args.objective,
                    "selected_threshold": float(chosen["threshold"]),
                    "score_distribution_answerable": _distribution_summary(ans_scores),
                    "score_distribution_unanswerable": _distribution_summary(unans_scores),
                    "objectives": objectives,
                }
                logger.info(
                    "Calibrated %s -> threshold=%.4f (ans_f1=%.3f, unans_f1=%.3f, FAR=%.3f, FAU=%.3f)",
                    profile_id,
                    chosen["threshold"],
                    chosen["answerable_f1"],
                    chosen["unanswerable_f1"],
                    chosen["false_abstention_rate"],
                    chosen["false_answer_rate"],
                )
            finally:
                if hasattr(reranker, "unload"):
                    reranker.unload()
    finally:
        for emb in embedder_cache.values():
            emb.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.out_profiles.parent.mkdir(parents=True, exist_ok=True)
    args.out_profiles.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "calibration_dataset": str(suite["dev_split_path"]),
                "dev_papers": dev_split.total_papers,
                "dev_questions": dev_split.total_questions,
                "dev_answerable": dev_split.answerable_count,
                "dev_unanswerable": dev_split.unanswerable_count,
                "selected_objective": args.objective,
                "objective_rationale": (
                    "Two-stage abstention design: uses `min_false_abstention` (false_abstention_rate <= 0.05 on QASPER dev) "
                    "as a conservative pre-generation guard rejecting low-relevance candidates while delegating "
                    "fine-grained in-paper unanswerability detection to the grounded LLM prompt, avoiding the ~21.7% "
                    "false abstention penalty observed on E_bgem3_hybrid_rerank under `unanswerable_f1`."
                ),
                "profiles": [p.model_dump(mode="json") for p in profiles],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "dataset": str(suite["dev_split_path"]),
                "dev_papers": dev_split.total_papers,
                "dev_questions": dev_split.total_questions,
                "selected_objective": args.objective,
                "details": calibration_details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(profiles)} calibrated profiles to {args.out_profiles}")


if __name__ == "__main__":
    main()
