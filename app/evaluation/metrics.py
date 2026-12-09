from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from app.evaluation.matching import normalize_text

_CITATION_TAG_RE = re.compile(r"\[C\d+(?:\s*,\s*C\d+)*\]")
_INSUFFICIENT_PREFIX_RE = re.compile(r"(?:^|\b)INSUFFICIENT_EVIDENCE\s*:", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")

OUTCOME_CATEGORIES: tuple[str, ...] = (
    "answerable_answered_correct",
    "answerable_answered_incorrect",
    "answerable_false_abstention",
    "unanswerable_correct_abstention",
    "unanswerable_false_answer",
    "llm_request_failure",
    "invalid_response",
    "missing_citation",
    "invalid_citation",
)


def compute_retrieval_metrics(
    ranked_matched_indices: list[set[int]],
    total_relevant: int,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Compute deduplicated retrieval metrics for one query.

    Metric semantics:
    - recall@k / evidence_recall@k: fraction of unique annotated evidence spans covered by top-K.
    - precision@k: fraction of top-K retrieved chunks matching at least one target-paper evidence span.
    - novel_precision@k: fraction of top-K chunks covering *previously uncovered* evidence spans
      (prevents overlapping duplicate chunks from inflating precision).
    - hit_rate@k: 1.0 if any chunk in top-K matches target-paper evidence.
    - mrr@k: reciprocal rank of first matching chunk in top-K.
    - ndcg@k: DCG over ranks that cover at least one *new* evidence span, normalized against
      IDCG of min(k, total_relevant), ensuring overlapping duplicates never inflate nDCG.
    """
    metrics: dict[str, float] = {}

    for k in ks:
        top_k = ranked_matched_indices[:k]
        covered: set[int] = set()
        hits = 0
        novel_hits = 0
        first_hit_rank: int | None = None
        dcg = 0.0

        for rank_idx, matched in enumerate(top_k):
            if matched:
                hits += 1
                if first_hit_rank is None:
                    first_hit_rank = rank_idx + 1
                newly_covered = matched - covered
                if newly_covered:
                    novel_hits += 1
                    covered.update(newly_covered)
                    dcg += 1.0 / math.log2(rank_idx + 2)

        ideal_k = min(k, total_relevant) if total_relevant > 0 else 0
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_k))

        evidence_recall = (len(covered) / total_relevant) if total_relevant > 0 else 0.0
        metrics[f"recall@{k}"] = evidence_recall
        metrics[f"evidence_recall@{k}"] = evidence_recall
        metrics[f"precision@{k}"] = hits / k if k > 0 else 0.0
        metrics[f"novel_precision@{k}"] = novel_hits / k if k > 0 else 0.0
        metrics[f"hit_rate@{k}"] = 1.0 if hits > 0 else 0.0
        metrics[f"mrr@{k}"] = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
        metrics[f"ndcg@{k}"] = min(1.0, (dcg / idcg)) if idcg > 0 else 0.0

    return metrics


def strip_citation_tags(text: str) -> str:
    """Remove inline [C1] citation tags and abstention sentinels before QA scoring."""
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


def _zero_answer_row() -> dict[str, float]:
    return {"token_f1": 0.0, "rouge_l": 0.0, "exact_match": 0.0}


def _mean_answer_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return _zero_answer_row()
    return {
        "token_f1": round(sum(r["token_f1"] for r in rows) / len(rows), 4),
        "rouge_l": round(sum(r["rouge_l"] for r in rows) / len(rows), 4),
        "exact_match": round(sum(r["exact_match"] for r in rows) / len(rows), 4),
    }


def compute_strict_qa_metrics(
    records: list[dict[str, Any]],
    questions: list[Any],
    *,
    correctness_f1_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute strict, conditional, outcome-categorized, and per-type QA evaluation metrics.

    Every question contributes to outcome counts and strict denominators:
    - Request failures and invalid responses never inflate strict accuracy or count as abstentions.
    - Zero-citation answers contribute 0 to citation coverage and strict answer metrics.
    """
    q_by_id = {q.question_id: q for q in questions}
    outcome_counts: dict[str, int] = {cat: 0 for cat in OUTCOME_CATEGORIES}

    strict_rows: list[dict[str, float]] = []
    conditional_rows: list[dict[str, float]] = []
    type_buckets: dict[str, dict[str, list[dict[str, float]] | int]] = {}

    total_questions = len(questions)
    total_answerable = 0
    total_unanswerable = 0
    answerable_non_abstained_valid_cnt = 0

    attempted_llm_requests = 0
    failed_requests = 0
    invalid_response_count = 0

    correct_abstentions = 0
    false_abstentions = 0
    correct_non_abstain_answerable = 0
    false_answers_unanswerable = 0

    non_abstained_valid_responses = 0
    responses_with_any_valid_cit = 0
    responses_validly_cited = 0
    responses_missing_cit = 0
    responses_invalid_cit = 0
    total_valid_cit_tags = 0
    total_invalid_cit_tags = 0

    def _ensure_type_bucket(atype: str) -> dict[str, Any]:
        if atype not in type_buckets:
            type_buckets[atype] = {
                "count": 0,
                "responded_valid_count": 0,
                "false_abstentions": 0,
                "strict_rows": [],
                "conditional_rows": [],
            }
        return type_buckets[atype]

    for q in questions:
        if q.unanswerable:
            total_unanswerable += 1
        elif getattr(q, "reference_answers", None):
            total_answerable += 1
            for atype in getattr(q, "answer_types", []) or ["unknown"]:
                if atype != "unanswerable":
                    _ensure_type_bucket(atype)["count"] += 1

    for rec in records:
        qid = rec["question_id"]
        q = q_by_id.get(qid)
        is_unans = bool(rec.get("unanswerable_gold", False))
        refs = (
            list(getattr(q, "reference_answers", []) or [])
            if q is not None
            else list(rec.get("reference_answers") or [])
        )
        q_types = (
            [t for t in (getattr(q, "answer_types", []) or []) if t != "unanswerable"]
            if q is not None
            else []
        )
        is_eligible_ans = (not is_unans) and bool(refs)

        if not rec.get("pre_generation_abstained"):
            attempted_llm_requests += 1

        if rec.get("failed"):
            failed_requests += 1
            rec["outcome_category"] = "llm_request_failure"
            outcome_counts["llm_request_failure"] += 1
            if is_eligible_ans:
                zero = _zero_answer_row()
                strict_rows.append(zero)
                for t in q_types:
                    _ensure_type_bucket(t)["strict_rows"].append(zero)
            continue

        ans_text = (rec.get("answer") or "").strip()
        resp_class = rec.get("response_classification")
        is_malformed = (
            bool(rec.get("invalid_response"))
            or resp_class in {"empty_response", "malformed_response"}
            or not ans_text
        )
        if is_malformed:
            invalid_response_count += 1
            rec["outcome_category"] = "invalid_response"
            outcome_counts["invalid_response"] += 1
            if is_eligible_ans:
                zero = _zero_answer_row()
                strict_rows.append(zero)
                for t in q_types:
                    _ensure_type_bucket(t)["strict_rows"].append(zero)
            continue

        if rec.get("abstained_pred"):
            if is_unans:
                correct_abstentions += 1
                rec["outcome_category"] = "unanswerable_correct_abstention"
                outcome_counts["unanswerable_correct_abstention"] += 1
            else:
                false_abstentions += 1
                rec["outcome_category"] = "answerable_false_abstention"
                outcome_counts["answerable_false_abstention"] += 1
                if is_eligible_ans:
                    zero = _zero_answer_row()
                    strict_rows.append(zero)
                    for t in q_types:
                        bucket = _ensure_type_bucket(t)
                        bucket["false_abstentions"] += 1
                        bucket["strict_rows"].append(zero)
            continue

        # Non-abstained generated response
        non_abstained_valid_responses += 1
        valid_cits = list(rec.get("valid_citations") or [])
        invalid_cits = list(rec.get("invalid_citations") or [])
        total_valid_cit_tags += len(valid_cits)
        total_invalid_cit_tags += len(invalid_cits)

        if valid_cits:
            responses_with_any_valid_cit += 1

        if invalid_cits:
            responses_invalid_cit += 1
            rec["outcome_category"] = "invalid_citation"
            outcome_counts["invalid_citation"] += 1
            if is_unans:
                false_answers_unanswerable += 1
            elif is_eligible_ans:
                zero = _zero_answer_row()
                strict_rows.append(zero)
                for t in q_types:
                    _ensure_type_bucket(t)["strict_rows"].append(zero)
            continue

        if not valid_cits:
            responses_missing_cit += 1
            rec["outcome_category"] = "missing_citation"
            outcome_counts["missing_citation"] += 1
            if is_unans:
                false_answers_unanswerable += 1
            elif is_eligible_ans:
                zero = _zero_answer_row()
                strict_rows.append(zero)
                for t in q_types:
                    _ensure_type_bucket(t)["strict_rows"].append(zero)
            continue

        # Validly cited non-abstained response
        responses_validly_cited += 1
        if is_unans:
            false_answers_unanswerable += 1
            rec["outcome_category"] = "unanswerable_false_answer"
            outcome_counts["unanswerable_false_answer"] += 1
            continue

        correct_non_abstain_answerable += 1
        if is_eligible_ans:
            answerable_non_abstained_valid_cnt += 1
            raw_m = compute_answer_metrics(ans_text, refs)
            rec["answer_metrics"] = raw_m
            strict_rows.append(raw_m)
            conditional_rows.append(raw_m)
            for t in q_types:
                bucket = _ensure_type_bucket(t)
                bucket["responded_valid_count"] += 1
                bucket["strict_rows"].append(raw_m)
                bucket["conditional_rows"].append(raw_m)
            if raw_m["token_f1"] >= correctness_f1_threshold or raw_m["exact_match"] >= 1.0:
                rec["outcome_category"] = "answerable_answered_correct"
                outcome_counts["answerable_answered_correct"] += 1
            else:
                rec["outcome_category"] = "answerable_answered_incorrect"
                outcome_counts["answerable_answered_incorrect"] += 1

    strict_agg = _mean_answer_rows(strict_rows)
    cond_agg = _mean_answer_rows(conditional_rows)

    prec = (
        correct_abstentions / (correct_abstentions + false_abstentions)
        if (correct_abstentions + false_abstentions) > 0
        else 0.0
    )
    rec_unans = (
        correct_abstentions / total_unanswerable if total_unanswerable > 0 else 0.0
    )
    f1_unans = (
        (2 * prec * rec_unans) / (prec + rec_unans) if (prec + rec_unans) > 0 else 0.0
    )
    # Note: failed/invalid responses never count as correct non-abstentions
    non_abstained_correct_TN = sum(
        1
        for r in records
        if not r.get("failed")
        and r.get("outcome_category") != "invalid_response"
        and not r.get("unanswerable_gold")
        and not r.get("abstained_pred")
    )
    abst_acc = (
        (correct_abstentions + non_abstained_correct_TN) / total_questions
        if total_questions > 0
        else 0.0
    )
    false_abst_rate = (
        false_abstentions / total_answerable if total_answerable > 0 else 0.0
    )
    false_ans_unans_rate = (
        false_answers_unanswerable / total_unanswerable if total_unanswerable > 0 else 0.0
    )

    total_emitted_cits = total_valid_cit_tags + total_invalid_cit_tags
    cit_id_validity = (
        round(total_valid_cit_tags / total_emitted_cits, 4)
        if total_emitted_cits > 0
        else 0.0
    )
    cit_coverage = (
        round(responses_with_any_valid_cit / non_abstained_valid_responses, 4)
        if non_abstained_valid_responses > 0
        else 0.0
    )
    validly_cited_rate = (
        round(responses_validly_cited / non_abstained_valid_responses, 4)
        if non_abstained_valid_responses > 0
        else 0.0
    )
    missing_cit_rate = (
        round(responses_missing_cit / non_abstained_valid_responses, 4)
        if non_abstained_valid_responses > 0
        else 0.0
    )
    invalid_cit_rate = (
        round(responses_invalid_cit / non_abstained_valid_responses, 4)
        if non_abstained_valid_responses > 0
        else 0.0
    )

    req_success_rate = (
        round(attempted_llm_requests - failed_requests, 4) / attempted_llm_requests
        if attempted_llm_requests > 0
        else 1.0
    )
    gen_failure_rate = (
        failed_requests / attempted_llm_requests if attempted_llm_requests > 0 else 0.0
    )
    ans_response_rate = (
        answerable_non_abstained_valid_cnt / total_answerable
        if total_answerable > 0
        else 0.0
    )

    by_answer_type: dict[str, Any] = {}
    for atype, b in sorted(type_buckets.items()):
        cnt = int(b["count"])
        resp_cnt = int(b["responded_valid_count"])
        fa_cnt = int(b["false_abstentions"])
        s_agg = _mean_answer_rows(b["strict_rows"])  # type: ignore[arg-type]
        c_agg = _mean_answer_rows(b["conditional_rows"])  # type: ignore[arg-type]
        by_answer_type[atype] = {
            "count": cnt,
            "conditional_answered_count": resp_cnt,
            "answerable_response_rate": round(resp_cnt / cnt, 4) if cnt > 0 else 0.0,
            "false_abstention_rate": round(fa_cnt / cnt, 4) if cnt > 0 else 0.0,
            "strict_token_f1": s_agg["token_f1"],
            "strict_rouge_l": s_agg["rouge_l"],
            "conditional_token_f1": c_agg["token_f1"],
            "conditional_rouge_l": c_agg["rouge_l"],
        }

    return {
        "strict_token_f1": strict_agg["token_f1"],
        "strict_rouge_l": strict_agg["rouge_l"],
        "strict_exact_match": strict_agg["exact_match"],
        "conditional_token_f1": cond_agg["token_f1"],
        "conditional_rouge_l": cond_agg["rouge_l"],
        "conditional_exact_match": cond_agg["exact_match"],
        "conditional_answerable_count": len(conditional_rows),
        "answerable_response_rate": round(ans_response_rate, 4),
        "request_success_rate": round(req_success_rate, 4),
        "generation_failure_rate": round(gen_failure_rate, 4),
        "invalid_response_count": invalid_response_count,
        "outcome_counts": outcome_counts,
        "denominators": {
            "total_questions": total_questions,
            "total_answerable": total_answerable,
            "total_unanswerable": total_unanswerable,
            "attempted_llm_requests": attempted_llm_requests,
            "conditional_answerable_count": len(conditional_rows),
            "non_abstained_valid_responses": non_abstained_valid_responses,
            "total_emitted_citation_tags": total_emitted_cits,
        },
        "abstention_metrics": {
            "abstention_accuracy": round(abst_acc, 4),
            "unanswerable_precision": round(prec, 4),
            "unanswerable_recall": round(rec_unans, 4),
            "unanswerable_f1": round(f1_unans, 4),
            "false_abstention_rate": round(false_abst_rate, 4),
            "false_answer_rate_unanswerable": round(false_ans_unans_rate, 4),
        },
        "citation_metrics": {
            "citation_id_validity": cit_id_validity,
            "citation_coverage": cit_coverage,
            "validly_cited_answer_rate": validly_cited_rate,
            "missing_citation_rate": missing_cit_rate,
            "invalid_citation_rate": invalid_cit_rate,
        },
        "by_answer_type": by_answer_type,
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
