# RAGnarok V2 — Live Grounded QA Evaluation on Untouched Held-Out Split (`fresh_test.json`)

- **Generated At:** 2026-12-09T19:03:42.963900+00:00
- **Split Evaluated:** `data/qasper/splits/fresh_test.json` (`36` papers, `100` Qs = `80` answerable, `20` unanswerable, ZERO overlap with `dev.json` or inspected `test.json`)
- **LLM Model:** `gemini-3.5-flash-lite` (`request_delay=4.5s`)
- **Frozen Baseline Reference:** `9d20019e6e61aaa37508566ad2504d3a389dadd6`

## Strict vs Conditional QA, Citation & Abstention Metrics

| Config | Threshold (`min_false_abstention`) | Strict F1 | Cond F1 (N) | Strict ROUGE-L | Cond ROUGE-L | Ans Resp Rate | Req Success | Abs Acc | False Abst | False Ans Unans | Cit ID Validity | Cit Coverage | Validly Cited Rate | P50 Gen (ms) | P95 Gen (ms) | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.1723 | 0.1803 | 0.2404 (60) | 0.1481 | 0.1975 | 0.7500 | 1.0000 | 0.7800 | 0.2500 | 0.1000 | 1.0000 | 1.0000 | 1.0000 | 2732.3 | 18090.3 | 154201 |
| `D_bgem3_hybrid_rrf` | 0.0313 | 0.2318 | 0.2649 (70) | 0.1968 | 0.2249 | 0.8750 | 1.0000 | 0.8800 | 0.1250 | 0.1000 | 1.0000 | 1.0000 | 1.0000 | 2855.3 | 31147.1 | 196406 |
| `E_bgem3_hybrid_rerank` | 0.0073 | 0.2279 | 0.2605 (70) | 0.1950 | 0.2228 | 0.8750 | 1.0000 | 0.8800 | 0.1250 | 0.1000 | 1.0000 | 1.0000 | 1.0000 | 4005.7 | 12462.2 | 187051 |

## 9-Category Outcome Distribution

| Config | answerable_answered_correct | answerable_answered_incorrect | answerable_false_abstention | unanswerable_correct_abstention | unanswerable_false_answer | llm_request_failure | invalid_response | missing_citation | invalid_citation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 7 | 53 | 20 | 18 | 2 | 0 | 0 | 0 | 0 |
| `D_bgem3_hybrid_rrf` | 9 | 61 | 10 | 18 | 2 | 0 | 0 | 0 | 0 |
| `E_bgem3_hybrid_rerank` | 9 | 61 | 10 | 18 | 2 | 0 | 0 | 0 | 0 |

## Per-Answer-Type Strict Breakdown

| Config | Answer Type | Count | Cond N | Resp Rate | False Abst | Strict F1 | Cond F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | `abstractive` | 31 | 23 | 0.7419 | 0.2581 | 0.1772 | 0.2388 |
| `A_minilm_dense_baseline` | `boolean` | 8 | 7 | 0.8750 | 0.1250 | 0.0167 | 0.0191 |
| `A_minilm_dense_baseline` | `extractive` | 66 | 52 | 0.7879 | 0.2121 | 0.2067 | 0.2624 |
| `D_bgem3_hybrid_rrf` | `abstractive` | 31 | 26 | 0.8387 | 0.1613 | 0.1839 | 0.2193 |
| `D_bgem3_hybrid_rrf` | `boolean` | 8 | 7 | 0.8750 | 0.1250 | 0.0374 | 0.0427 |
| `D_bgem3_hybrid_rrf` | `extractive` | 66 | 61 | 0.9242 | 0.0758 | 0.2672 | 0.2891 |
| `E_bgem3_hybrid_rerank` | `abstractive` | 31 | 26 | 0.8387 | 0.1613 | 0.1899 | 0.2264 |
| `E_bgem3_hybrid_rerank` | `boolean` | 8 | 5 | 0.6250 | 0.3750 | 0.0197 | 0.0316 |
| `E_bgem3_hybrid_rerank` | `extractive` | 66 | 62 | 0.9394 | 0.0606 | 0.2607 | 0.2776 |

## Qualitative Failure & Edge-Case Samples (`E_bgem3_hybrid_rerank`)

- **`answerable_false_abstention`** (`13fb28e8b7f3` / `1603.09381`): Q: *By how much did their model outperform baselines?* -> `INSUFFICIENT_EVIDENCE: The retrieved evidence states that the approach significantly outperforms baselines [C1] and consistently outperforms existing baseline methods on standard evaluation datasets [`
- **`unanswerable_false_answer`** (`0b5a505c1fca` / `1906.06349`): Q: *What are edge weights?* -> `Based on the provided evidence, edge weights are parameters used to connect nodes between layers (such as from the input layer to the hidden layer, or from the hidden layer to the output layer) in neu`
- **`answerable_answered_incorrect`** (`d6a815d24c46` / `1803.02914`): Q: *Which movie subtitles dataset did they use?* -> `Based on the provided evidence, the authors used the OpenSubtitles dataset [C2].`

## Explicit Metric Denominators

- **Strict Answer Metrics (`strict_token_f1`, `strict_rouge_l`, `strict_exact_match`):** averaged over all `80` eligible answerable questions (`pre_generation_abstained`, `post_generation_abstained`, `missing_citation`, `invalid_citation`, `invalid_response`, and `llm_request_failure` score `0.0`).
- **Conditional Answer Metrics:** averaged only over validly cited, non-abstained answerable responses (`conditional_answerable_count`).
- **Citation Metrics:** `citation_id_validity = valid_tags / (valid_tags + invalid_tags)`; `citation_coverage = responses_with_>=1_valid_cit / non_abstained_valid_responses`; `validly_cited_answer_rate = responses_with_>=1_valid_cit_and_0_invalid_cit / non_abstained_valid_responses`.
