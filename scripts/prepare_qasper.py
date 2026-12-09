from __future__ import annotations

import argparse
from pathlib import Path

from app.core.logging import configure_logging, get_logger
from app.evaluation.qasper import download_qasper, sample_qasper_subset, save_qasper_split

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download QASPER v0.3 and build deterministic paper-level dev/test splits."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/qasper"))
    parser.add_argument("--dev-answerable", type=int, default=60)
    parser.add_argument("--dev-unanswerable", type=int, default=15)
    parser.add_argument("--test-answerable", type=int, default=80)
    parser.add_argument("--test-unanswerable", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    configure_logging("INFO")
    files = download_qasper(args.data_dir, force=args.force_download)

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

    dev_out = save_qasper_split(dev_split, args.data_dir / "splits" / "dev.json")
    test_out = save_qasper_split(test_split, args.data_dir / "splits" / "test.json")

    logger.info(
        "Prepared dev split: %d papers, %d questions (%d answerable, %d unanswerable) -> %s",
        dev_split.total_papers,
        dev_split.total_questions,
        dev_split.answerable_count,
        dev_split.unanswerable_count,
        dev_out,
    )
    logger.info(
        "Prepared test split: %d papers, %d questions (%d answerable, %d unanswerable) -> %s",
        test_split.total_papers,
        test_split.total_questions,
        test_split.answerable_count,
        test_split.unanswerable_count,
        test_out,
    )


if __name__ == "__main__":
    main()
