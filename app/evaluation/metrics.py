from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from app.evaluation.matching import normalize_text

_CITATION_TAG_RE = re.compile(r"\[C\d+(?:\s*,\s*C\d+)*\]")
_INSUFFICIENT_PREFIX_RE = re.compile(r"^\s*INSUFFICIENT_EVIDENCE:\s*", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")


def compute_retrieval_metrics(
    ranked_matched_indices: list[set[int]],
    total_relevant: int,
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, HitRate@K, MRR@K, and nDCG@K for one query."""
    metrics: dict[str, float] = {}
    total_hits_in_list = sum(1 for matched in ranked_matched_indices if matched)
    ideal_rel_pool = max(total_relevant, total_hits_in_list)

    for k in ks:
        top_k = ranked_matched_indices[:k]
        covered: set[int] = set()
        hits = 0
        first_hit_rank: int | None = None
        dcg = 0.0

        for rank_idx, matched in enumerate(top_k):
            if matched:
                hits += 1
                covered.update(matched)
                if first_hit_rank is None:
                    first_hit_rank = rank_idx + 1
                dcg += 1.0 / math.log2(rank_idx + 2)

        ideal_k = min(k, ideal_rel_pool)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_k))

        metrics[f"recall@{k}"] = (len(covered) / total_relevant) if total_relevant > 0 else 0.0
        metrics[f"precision@{k}"] = hits / k if k > 0 else 0.0
        metrics[f"hit_rate@{k}"] = 1.0 if hits > 0 else 0.0
        metrics[f"mrr@{k}"] = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
        metrics[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    return metrics


def strip_citation_tags(text: str) -> str:
    """Remove inline [C1] citation tags and abstention prefixes before QA scoring."""
    cleaned = _INSUFFICIENT_PREFIX_RE.sub("", text)
    cleaned = _CITATION_TAG_RE.sub("", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _token_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def _rouge_l_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    m, n = len(pred_tokens), len(gold_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if pred_tokens[i - 1] == gold_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    precision = lcs / m
    recall = lcs / n
    return (2 * precision * recall) / (precision + recall)


def compute_answer_metrics(prediction: str, reference_answers: list[str]) -> dict[str, float]:
    """Compute QASPER Token F1, ROUGE-L F1, and Exact Match taking max across references."""
    norm_pred = normalize_text(strip_citation_tags(prediction))
    pred_tokens = norm_pred.split()

    best_f1 = 0.0
    best_rouge = 0.0
    best_em = 0.0

    for ref in reference_answers:
        norm_ref = normalize_text(ref)
        if not norm_ref:
            continue
        ref_tokens = norm_ref.split()
        best_f1 = max(best_f1, _token_f1(pred_tokens, ref_tokens))
        best_rouge = max(best_rouge, _rouge_l_f1(pred_tokens, ref_tokens))
        best_em = max(best_em, 1.0 if norm_pred == norm_ref else 0.0)

    return {
        "token_f1": best_f1,
        "rouge_l": best_rouge,
        "exact_match": best_em,
    }


def compute_abstention_metrics(
    predictions_abstained: list[bool], gold_unanswerable: list[bool]
) -> dict[str, float]:
    """Compute binary classification metrics for unanswerable-question abstention."""
    if not predictions_abstained or len(predictions_abstained) != len(gold_unanswerable):
        return {
            "abstention_accuracy": 0.0,
            "unanswerable_precision": 0.0,
            "unanswerable_recall": 0.0,
            "unanswerable_f1": 0.0,
            "false_abstention_rate": 0.0,
        }

    tp = fp = tn = fn = 0
    for pred, gold in zip(predictions_abstained, gold_unanswerable, strict=True):
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and not gold:
            tn += 1
        else:
            fn += 1

    total = len(gold_unanswerable)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    false_abstention = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "abstention_accuracy": accuracy,
        "unanswerable_precision": precision,
        "unanswerable_recall": recall,
        "unanswerable_f1": f1,
        "false_abstention_rate": false_abstention,
    }


def compute_latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    """Return count, mean, P50, and P95 latency in milliseconds."""
    if not latencies_ms:
        return {"count": 0.0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "count": float(len(latencies_ms)),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }
