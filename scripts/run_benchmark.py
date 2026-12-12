from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.models import RetrievedChunk
from app.evaluation.qasper import load_qasper_split
from app.evaluation.runner import (
    AblationExperimentConfig,
    BenchmarkRunner,
    run_stage2_qa_for_config,
)
from app.services.llm_provider import create_llm_provider

logger = get_logger(__name__)


async def _run_stage2(
    *,
    report: dict,
    candidates_by_config: dict[str, dict[str, list[dict]]],
    test_split,
    configs: list[AblationExperimentConfig],
    request_delay: float = 0.35,
) -> None:
    settings = get_settings().model_copy(update={"llm_max_retries": 5})
    llm_provider = create_llm_provider(settings)

    for cfg in configs:
        if not cfg.run_stage2_qa:
            continue
        raw_map = candidates_by_config.get(cfg.name, {})
        cands_map = {
            qid: [RetrievedChunk.model_validate(item) for item in items]
            for qid, items in raw_map.items()
        }
        threshold = report["ablation_results"][cfg.name].get("calibrated_threshold")
        logger.info(
            "Running Stage 2 QA evaluation for %s (threshold=%s, model=%s)",
            cfg.name,
            threshold,
            settings.openai_model if settings.llm_provider == "openai_compatible" else settings.ollama_model,
        )
        qa_summary = await run_stage2_qa_for_config(
            config_name=cfg.name,
            questions=test_split.questions,
            candidates_by_qid=cands_map,
            llm_provider=llm_provider,
            abstention_threshold=threshold,
            max_context_tokens=settings.max_context_tokens,
            request_delay_seconds=request_delay,
        )
        report["stage2_qa_results"][cfg.name] = qa_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PaperLens two-stage QASPER ablation study.")
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("configs/benchmarks/ablation_suite.json"),
    )
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--stage2-only", action="store_true")
    parser.add_argument("--request-delay", type=float, default=0.35)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/benchmarks"))
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    run_id = suite["run_id"]
    dev_split = load_qasper_split(suite["dev_split_path"])
    test_split = load_qasper_split(suite["test_split_path"])
    configs = [AblationExperimentConfig.model_validate(c) for c in suite["ablation_configs"]]

    json_path = args.output_dir / f"{run_id}.json"
    md_path = args.output_dir / f"{run_id}.md"
    cand_path = args.output_dir / f"{run_id}_candidates.json"

    runner = BenchmarkRunner(settings=settings)

    if args.stage2_only:
        report = json.loads(json_path.read_text(encoding="utf-8"))
        candidates = json.loads(cand_path.read_text(encoding="utf-8"))
    else:
        report = runner.run_stage1_suite(
            dev_split=dev_split,
            test_split=test_split,
            ablation_configs=configs,
            final_top_k=int(suite.get("final_top_k", 5)),
            run_chunking_study=bool(suite.get("run_chunking_study", True)),
        )
        candidates = report.get("stage1_candidates", {})
        runner.save_reports(
            report,
            json_path=json_path,
            md_path=md_path,
            candidates_path=cand_path,
        )
        logger.info("Saved Stage 1 benchmark report to %s and %s", json_path, md_path)

    if not args.stage1_only:
        if settings.llm_provider == "openai_compatible" and not settings.resolve_api_key():
            raise RuntimeError(
                "Stage 2 requested but neither OPENAI_API_KEY nor GEMINI_API_KEY is set."
            )
        asyncio.run(
            _run_stage2(
                report=report,
                candidates_by_config=candidates,
                test_split=test_split,
                configs=configs,
                request_delay=args.request_delay,
            )
        )
        runner.save_reports(report, json_path=json_path, md_path=md_path)
        logger.info("Updated benchmark report with Stage 2 QA metrics: %s", md_path)


if __name__ == "__main__":
    main()
