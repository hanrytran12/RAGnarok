from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import Settings

CalibrationObjective = Literal[
    "answerable_f1",
    "unanswerable_f1",
    "min_false_abstention",
    "min_false_answer",
    "selective_risk_coverage",
]


class AbstentionProfile(BaseModel):
    """Configuration-pinned calibrated abstention threshold profile."""

    profile_id: str
    embedding_model: str
    embedding_revision: str | None = None
    retrieval_mode: str
    chunking_strategy: str
    chunk_tokens: int
    chunk_overlap: int
    similarity_metric: str = "cosine"
    rrf_k: int = 60
    rrf_dense_weight: float = 1.0
    rrf_sparse_weight: float = 1.0
    reranker_enabled: bool
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_revision: str | None = None
    candidate_k: int = 20
    final_top_k: int = 5
    language: str = "en"
    calibration_dataset: str = "qasper_dev_v0.3"
    calibration_objective: str = "unanswerable_f1"
    threshold: float
    dev_metrics: dict[str, float] = Field(default_factory=dict)

    def compatibility_errors(
        self,
        settings: Settings,
        *,
        retrieval_mode: str | None = None,
        reranker_enabled: bool | None = None,
        final_top_k: int | None = None,
        candidate_k: int | None = None,
        reranker_model: str | None = None,
    ) -> list[str]:
        """Return list of mismatches between this calibrated profile and active config."""
        errs: list[str] = []
        active_mode = retrieval_mode or settings.retrieval_mode
        active_rerank = (
            settings.reranker_enabled if reranker_enabled is None else reranker_enabled
        )
        active_top_k = final_top_k or settings.final_top_k
        active_reranker_model = reranker_model or settings.reranker_model_name

        if active_mode != self.retrieval_mode:
            errs.append(f"retrieval_mode({active_mode}!={self.retrieval_mode})")
        if active_mode in {"dense", "hybrid"} and (
            settings.embedding_model_name != self.embedding_model
        ):
            errs.append(
                f"embedding_model({settings.embedding_model_name}!={self.embedding_model})"
            )
        if settings.chunking_strategy != self.chunking_strategy:
            errs.append(
                f"chunking_strategy({settings.chunking_strategy}!={self.chunking_strategy})"
            )
        active_tokens = (
            settings.structure_chunk_tokens
            if settings.chunking_strategy == "structure_aware"
            else settings.chunk_size
        )
        active_overlap = (
            settings.structure_chunk_overlap_tokens
            if settings.chunking_strategy == "structure_aware"
            else settings.chunk_overlap
        )
        if active_tokens != self.chunk_tokens or active_overlap != self.chunk_overlap:
            errs.append(
                f"chunk_params({active_tokens}/{active_overlap}!={self.chunk_tokens}/{self.chunk_overlap})"
            )
        if active_rerank != self.reranker_enabled:
            errs.append(f"reranker_enabled({active_rerank}!={self.reranker_enabled})")
        if active_rerank and active_reranker_model != self.reranker_model:
            errs.append(
                f"reranker_model({active_reranker_model}!={self.reranker_model})"
            )
        if active_mode == "hybrid" and (
            settings.rrf_k != self.rrf_k
            or settings.rrf_dense_weight != self.rrf_dense_weight
            or settings.rrf_sparse_weight != self.rrf_sparse_weight
        ):
            errs.append("rrf_parameters_mismatch")
        if active_top_k != self.final_top_k:
            errs.append(f"final_top_k({active_top_k}!={self.final_top_k})")
        if candidate_k is not None and active_rerank and candidate_k != self.candidate_k:
            errs.append(f"candidate_k({candidate_k}!={self.candidate_k})")
        return errs

    def matches(self, settings: Settings, **kwargs: Any) -> bool:
        return not self.compatibility_errors(settings, **kwargs)


class ResolvedAbstentionProfile(BaseModel):
    """Runtime resolution result exposing whether abstention threshold is calibrated."""

    profile: AbstentionProfile | None = None
    profile_id: str | None = None
    calibrated: bool = False
    threshold: float | None = None
    warning: str | None = None


def _eval_threshold(
    scores: list[float], is_answerable: list[bool], thresh: float
) -> dict[str, float]:
    ans_tp = ans_fp = ans_tn = ans_fn = 0
    for score, answerable in zip(scores, is_answerable, strict=True):
        pred_ans = score >= thresh
        if pred_ans and answerable:
            ans_tp += 1
        elif pred_ans and not answerable:
            ans_fp += 1
        elif not pred_ans and not answerable:
            ans_tn += 1
        else:
            ans_fn += 1

    total_ans = ans_tp + ans_fn
    total_unans = ans_tn + ans_fp
    total = len(scores)

    ans_p = ans_tp / (ans_tp + ans_fp) if (ans_tp + ans_fp) > 0 else 0.0
    ans_r = ans_tp / total_ans if total_ans > 0 else 0.0
    ans_f1 = (2 * ans_p * ans_r) / (ans_p + ans_r) if (ans_p + ans_r) > 0 else 0.0

    un_p = ans_tn / (ans_tn + ans_fn) if (ans_tn + ans_fn) > 0 else 0.0
    un_r = ans_tn / total_unans if total_unans > 0 else 0.0
    un_f1 = (2 * un_p * un_r) / (un_p + un_r) if (un_p + un_r) > 0 else 0.0

    false_abstention_rate = ans_fn / total_ans if total_ans > 0 else 0.0
    false_answer_rate = ans_fp / total_unans if total_unans > 0 else 0.0

    answered = ans_tp + ans_fp
    coverage = answered / total if total > 0 else 0.0
    selective_acc = ans_tp / answered if answered > 0 else 0.0
    selective_risk = 1.0 - selective_acc if answered > 0 else 0.0
    # Risk-penalized selective utility avoids algebraic cancellation of coverage * accuracy (= ans_tp / total).
    risk_coverage_utility = (ans_tp - ans_fp) / total if total > 0 else 0.0

    return {
        "threshold": float(thresh),
        "answerable_f1": round(ans_f1, 4),
        "unanswerable_f1": round(un_f1, 4),
        "unanswerable_precision": round(un_p, 4),
        "unanswerable_recall": round(un_r, 4),
        "false_abstention_rate": round(false_abstention_rate, 4),
        "false_answer_rate": round(false_answer_rate, 4),
        "coverage": round(coverage, 4),
        "selective_accuracy": round(selective_acc, 4),
        "selective_risk": round(selective_risk, 4),
        "selective_utility": round(risk_coverage_utility, 4),
    }


def evaluate_calibration_objectives(
    scores: list[float],
    is_answerable: list[bool],
    *,
    max_false_abstention_guard: float = 0.25,
) -> dict[str, dict[str, float]]:
    """Evaluate 5 calibration objectives over dev retrieval scores (never run on test!)."""
    if not scores or len(scores) != len(is_answerable) or len(set(is_answerable)) < 2:
        fallback = {
            "threshold": 0.0,
            "answerable_f1": 0.0,
            "unanswerable_f1": 0.0,
            "false_abstention_rate": 0.0,
            "false_answer_rate": 1.0,
            "coverage": 1.0,
            "selective_accuracy": 0.0,
            "selective_risk": 1.0,
            "selective_utility": 0.0,
        }
        return {
            "answerable_f1": fallback,
            "unanswerable_f1": fallback,
            "min_false_abstention": fallback,
            "min_false_answer": fallback,
            "selective_risk_coverage": fallback,
        }

    unique_sorted = sorted(set(scores))
    candidates = [max(0.0, unique_sorted[0] - 1e-6)]
    for a, b in itertools.pairwise(unique_sorted):
        candidates.append((a + b) / 2.0)
    candidates.append(unique_sorted[-1] + 1e-6)

    evaluations = [_eval_threshold(scores, is_answerable, c) for c in candidates]

    best_ans = max(evaluations, key=lambda r: (r["answerable_f1"], -r["false_abstention_rate"]))

    guarded = [r for r in evaluations if r["false_abstention_rate"] <= max_false_abstention_guard]
    unans_pool = guarded or evaluations
    best_unans = max(unans_pool, key=lambda r: (r["unanswerable_f1"], -r["false_abstention_rate"]))

    low_fa = [r for r in evaluations if r["false_abstention_rate"] <= 0.05] or evaluations
    best_min_fa = max(low_fa, key=lambda r: (r["unanswerable_f1"], r["threshold"]))

    low_false_ans = [r for r in evaluations if r["false_answer_rate"] <= 0.15] or evaluations
    best_min_false_ans = max(
        low_false_ans, key=lambda r: (1.0 - r["false_abstention_rate"], r["unanswerable_f1"])
    )

    best_risk_cov = max(
        evaluations, key=lambda r: (r["selective_utility"], -r["false_answer_rate"])
    )

    return {
        "answerable_f1": best_ans,
        "unanswerable_f1": best_unans,
        "min_false_abstention": best_min_fa,
        "min_false_answer": best_min_false_ans,
        "selective_risk_coverage": best_risk_cov,
    }


class AbstentionProfileRegistry:
    """Loads calibrated abstention profiles and validates compatibility with active runtime config."""

    def __init__(self, profiles: list[AbstentionProfile] | None = None) -> None:
        self.profiles: list[AbstentionProfile] = list(profiles or [])
        self._by_id: dict[str, AbstentionProfile] = {p.profile_id: p for p in self.profiles}

    @classmethod
    def from_json_file(cls, path: str | Path) -> AbstentionProfileRegistry:
        p = Path(path)
        if not p.exists():
            return cls([])
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = raw.get("profiles", []) if isinstance(raw, dict) else raw
        profiles = [AbstentionProfile.model_validate(item) for item in items]
        return cls(profiles)

    def resolve(
        self,
        settings: Settings,
        *,
        requested_profile_id: str | None = None,
        explicit_min_score: float | None = None,
        retrieval_mode: str | None = None,
        reranker_enabled: bool | None = None,
        final_top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> ResolvedAbstentionProfile:
        if explicit_min_score is not None:
            return ResolvedAbstentionProfile(
                profile=None,
                profile_id="explicit_override",
                calibrated=False,
                threshold=float(explicit_min_score),
                warning="Using explicit user-configured min_evidence_score override.",
            )

        target_id = requested_profile_id or settings.abstention_profile_id
        if target_id:
            prof = self._by_id.get(target_id)
            if prof is None:
                return ResolvedAbstentionProfile(
                    calibrated=False,
                    threshold=None,
                    profile_id=None,
                    warning=f"Requested abstention profile '{target_id}' not found; using uncalibrated guard.",
                )
            mismatches = prof.compatibility_errors(
                settings,
                retrieval_mode=retrieval_mode,
                reranker_enabled=reranker_enabled,
                final_top_k=final_top_k,
                candidate_k=candidate_k,
            )
            if mismatches:
                return ResolvedAbstentionProfile(
                    calibrated=False,
                    threshold=None,
                    profile_id=None,
                    warning=(
                        f"Rejected incompatible abstention profile '{target_id}': "
                        + ", ".join(mismatches)
                    ),
                )
            return ResolvedAbstentionProfile(
                profile=prof,
                profile_id=prof.profile_id,
                calibrated=True,
                threshold=prof.threshold,
                warning=None,
            )

        # Auto-match strictly compatible profile
        for prof in self.profiles:
            if prof.matches(
                settings,
                retrieval_mode=retrieval_mode,
                reranker_enabled=reranker_enabled,
                final_top_k=final_top_k,
                candidate_k=candidate_k,
            ):
                return ResolvedAbstentionProfile(
                    profile=prof,
                    profile_id=prof.profile_id,
                    calibrated=True,
                    threshold=prof.threshold,
                    warning=None,
                )

        return ResolvedAbstentionProfile(
            calibrated=False,
            threshold=None,
            profile_id=None,
            warning=None,
        )
