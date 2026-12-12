# V1 -> V2 Offline Strict R01 Regression Re-Scoring (`inspected_regression`: `test.json`)

> [!NOTE]
> Zero new LLM calls were run. All 300 saved Stage 2 responses (`A`, `D`, `E` x 100 Qs) from preserved `reports/benchmarks/qasper_ablation_v1.json` were re-scored using `compute_strict_qa_metrics` so pre/post abstentions, missing citations, invalid citations, and request failures cannot silently drop from denominators.

## V1 Historical Lenient vs V2 Strict Comparison

| Config | V1 Lenient F1 | V2 Strict F1 | V2 Cond F1 (N) | Answerable Resp Rate | Abs Acc | False Abst Rate | False Ans Unans | Cit ID Validity | Cit Coverage | Validly Cited Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.1661 | 0.1640 | 0.2573 (51) | 0.6375 | 0.6800 | 0.3625 | 0.1500 | 1.0000 | 1.0000 | 1.0000 |
| `D_bgem3_hybrid_rrf` | 0.1715 | 0.1694 | 0.2336 (58) | 0.7250 | 0.7400 | 0.2750 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| `E_bgem3_hybrid_rerank` | 0.1749 | 0.1749 | 0.2187 (64) | 0.8000 | 0.8000 | 0.2000 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |

## 9-Category Outcome Distribution

| Config | answerable_answered_correct | answerable_answered_incorrect | answerable_false_abstention | unanswerable_correct_abstention | unanswerable_false_answer | llm_request_failure | invalid_response | missing_citation | invalid_citation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 7 | 44 | 29 | 17 | 3 | 0 | 0 | 0 | 0 |
| `D_bgem3_hybrid_rrf` | 5 | 53 | 22 | 16 | 4 | 0 | 0 | 0 | 0 |
| `E_bgem3_hybrid_rerank` | 8 | 56 | 16 | 16 | 4 | 0 | 0 | 0 | 0 |

## Per-Answer-Type Strict Breakdown

| Config | Answer Type | Count | Conditional N | Resp Rate | False Abst | Strict F1 | Cond F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | `abstractive` | 42 | 27 | 0.6429 | 0.3571 | 0.1874 | 0.2916 |
| `A_minilm_dense_baseline` | `boolean` | 19 | 12 | 0.6316 | 0.3684 | 0.0461 | 0.0730 |
| `A_minilm_dense_baseline` | `extractive` | 53 | 37 | 0.6981 | 0.3019 | 0.2127 | 0.3046 |
| `D_bgem3_hybrid_rrf` | `abstractive` | 42 | 30 | 0.7143 | 0.2857 | 0.1943 | 0.2720 |
| `D_bgem3_hybrid_rrf` | `boolean` | 19 | 14 | 0.7368 | 0.2632 | 0.0442 | 0.0600 |
| `D_bgem3_hybrid_rrf` | `extractive` | 53 | 42 | 0.7925 | 0.2075 | 0.2324 | 0.2933 |
| `E_bgem3_hybrid_rerank` | `abstractive` | 42 | 31 | 0.7381 | 0.2619 | 0.1854 | 0.2512 |
| `E_bgem3_hybrid_rerank` | `boolean` | 19 | 14 | 0.7368 | 0.2632 | 0.0604 | 0.0820 |
| `E_bgem3_hybrid_rerank` | `extractive` | 53 | 47 | 0.8868 | 0.1132 | 0.2288 | 0.2580 |

## Explicit Metric Denominators

- **Strict Token F1 / ROUGE-L / EM:** `total_answerable` (all answerable questions with reference answers; false abstentions, missing/invalid citations, empty outputs, and LLM failures score `0.0`).
- **Conditional Token F1 / ROUGE-L / EM:** `conditional_answerable_count` (only validly cited non-abstained answerable responses).
- **Citation ID Validity:** `valid_tags / (valid_tags + invalid_tags)` across all non-abstained valid responses.
- **Citation Coverage:** `responses_with_any_valid_cit / non_abstained_valid_responses`.
- **Validly Cited Answer Rate:** `responses_with_>=1_valid_cit_AND_0_invalid_cit / non_abstained_valid_responses`.
- **False Abstention Rate:** `false_abstentions / total_answerable`.
- **False Answer Rate (Unanswerable):** `false_answers_unanswerable / total_unanswerable`.
