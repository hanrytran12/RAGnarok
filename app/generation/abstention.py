from __future__ import annotations

import itertools
import re

from app.domain.models import RetrievedChunk

_INSUFFICIENT_SENTINEL_RE = re.compile(
    r"(?:^|\b)INSUFFICIENT_EVIDENCE\s*:", re.IGNORECASE | re.MULTILINE
)


def calibrate_threshold(scores: list[float], is_answerable: list[bool]) -> float:
    """Find a threshold maximizing binary answerable vs unanswerable F1 on dev data."""
    if not scores or len(scores) != len(is_answerable):
        return 0.0
    if len(set(is_answerable)) < 2:
        return 0.0

    unique_sorted = sorted(set(scores))
    candidates = [unique_sorted[0] - 1e-6]
    for a, b in itertools.pairwise(unique_sorted):
        candidates.append((a + b) / 2.0)
    candidates.append(unique_sorted[-1] + 1e-6)

    best_f1 = -1.0
    best_thresh = candidates[0]

    for thresh in candidates:
        tp = fp = fn = 0
        for score, answerable in zip(scores, is_answerable, strict=True):
            pred_answerable = score >= thresh
            if pred_answerable and answerable:
                tp += 1
            elif pred_answerable and not answerable:
                fp += 1
            elif not pred_answerable and answerable:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    return float(best_thresh)


class AbstentionPolicy:
    """Controls retrieval-score and LLM-output abstention decisions."""

    def __init__(self, min_evidence_score: float | None = None) -> None:
        self.min_evidence_score = min_evidence_score

    def should_abstain_pre_generation(
        self, retrieved: list[RetrievedChunk]
    ) -> tuple[bool, str | None]:
        if not retrieved:
            return True, "No supporting passages were retrieved from the indexed documents."

        if self.min_evidence_score is not None:
            top_score = float(retrieved[0].final_score)
            if top_score < self.min_evidence_score:
                return (
                    True,
                    (
                        f"Top retrieval evidence score ({top_score:.4f}) fell below "
                        f"calibrated threshold ({self.min_evidence_score:.4f})."
                    ),
                )
        return False, None

    def is_llm_abstention(self, answer_text: str) -> bool:
        stripped = answer_text.strip()
        if not stripped:
            return True
        return bool(_INSUFFICIENT_SENTINEL_RE.search(stripped))
