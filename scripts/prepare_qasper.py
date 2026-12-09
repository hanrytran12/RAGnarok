from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.logging import configure_logging, get_logger
from app.evaluation.qasper import (
    build_split_manifest,
    download_qasper,
    load_qasper_split,
    sample_qasper_subset,
    save_qasper_split,
)

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download QASPER v0.3 and build deterministic paper-level splits."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/qasper"))
    parser.add_argument("--dev-answerable", type=int, default=60)
    parser.add_argument("--dev-unanswerable", type=int, default=15)
    parser.add_argument("--test-answerable", type=int, default=80)
    parser.add_argument("--test-unanswerable", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fresh-seed", type=int, default=2026)
    parser.add_argument("--prepare-fresh-test", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    configure_logging("INFO")
    files = download_qasper(args.data_dir, force=args.force_download)
    splits_dir = args.data_dir / "splits"
    dev_path = splits_dir / "dev.json"
    test_path = splits_dir / "test.json"
    fresh_path = splits_dir / "fresh_test.json"

    if not args.prepare_fresh_test or not dev_path.exists() or not test_path.exists():
        dev_split = sample_qasper_subset(
            files["dev"],
            split_name="dev",
            max_answerable=args.dev_answerable,
            max_unanswerable=args.dev_unanswerable,
            seed=args.seed,
        )
        test_split = sample_qasper_subset(
            files["test"],
            split_name="test",
            max_answerable=args.test_answerable,
            max_unanswerable=args.test_unanswerable,
            seed=args.seed,
        )
        overlap = set(dev_split.paper_ids) & set(test_split.paper_ids)
        if overlap:
            raise RuntimeError(f"Paper leakage detected between dev and test splits: {overlap}")
        save_qasper_split(dev_split, dev_path)
        save_qasper_split(test_split, test_path)
        logger.info(
            "Prepared dev split: %d papers, %d questions -> %s",
            dev_split.total_papers,
            dev_split.total_questions,
            dev_path,
        )
        logger.info(
            "Prepared inspected regression test split: %d papers, %d questions -> %s",
            test_split.total_papers,
            test_split.total_questions,
            test_path,
        )
    else:
        dev_split = load_qasper_split(dev_path)
        test_split = load_qasper_split(test_path)

    manifest_specs: dict[str, tuple[Path, str, str]] = {
        "dev": (
            dev_path,
            "development",
            "Used for chunking study and abstention threshold calibration.",
        ),
        "inspected_regression": (
            test_path,
            "inspected_regression",
            "Historical V1 evaluation split; inspected during manual faithfulness audit (no longer untouched held-out).",
        ),
    }

    if args.prepare_fresh_test:
        blocked_papers = set(dev_split.paper_ids) | set(test_split.paper_ids)
        blocked_qids = {q.question_id for q in dev_split.questions} | {
            q.question_id for q in test_split.questions
        }
        fresh_split = sample_qasper_subset(
            files["test"],
            split_name="fresh_test",
            max_answerable=args.test_answerable,
            max_unanswerable=args.test_unanswerable,
            seed=args.fresh_seed,
            excluded_paper_ids=blocked_papers,
            excluded_question_ids=blocked_qids,
        )
        save_qasper_split(fresh_split, fresh_path)
        logger.info(
            "Prepared fresh held-out split: %d papers, %d questions (%d ans, %d unans) -> %s",
            fresh_split.total_papers,
            fresh_split.total_questions,
            fresh_split.answerable_count,
            fresh_split.unanswerable_count,
            fresh_path,
        )
        manifest_specs["fresh_held_out"] = (
            fresh_path,
            "fresh_held_out",
            "Untouched QASPER test papers/questions sampled strictly disjointly from dev and inspected_regression.",
        )

    manifest = build_split_manifest(manifest_specs)
    manifest_path = splits_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved verified QASPER split manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
