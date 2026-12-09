# R08 Vietnamese-to-English Development Profile Evaluation

- **Dataset:** `data\eval\qasper_vi_en_dev.json` (15 dev questions, ZERO overlap with inspected `test.json` and held-out `fresh_test.json`)
- **Corpus Indexed:** `data\qasper\splits\dev.json` (31 papers, `structure_aware` 512 tokens)
- **Translation Calls Executed:** 15/15
- **Mean Translation Latency:** 7943.5 ms | **Total Tokens:** 1012

## Corpus-Wide Dev Retrieval Comparison (Harder Multi-Paper Setting)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Mean Ret+RR Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `1_bgem3_dense_raw_vi` | 0.2056 | 0.4178 | 0.5067 | 0.4356 | 0.2948 | 112.3 |
| `2_bgem3_hybrid_rrf_raw_vi` | 0.1722 | 0.3111 | 0.4000 | 0.3689 | 0.2217 | 86.1 |
| `3_bgem3_hybrid_translated_bm25` | 0.2278 | 0.4944 | 0.6167 | 0.4611 | 0.3224 | 47.6 |
| `4_bgem3_hybrid_rerank_raw_vi` | 0.1556 | 0.5411 | 0.6567 | 0.5133 | 0.3336 | 728.3 |
| `5_bgem3_hybrid_rerank_translated_en` | 0.2222 | 0.6411 | 0.7344 | 0.5578 | 0.3893 | 822.3 |

## Paper-Scoped Dev Retrieval Comparison

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Mean Ret+RR Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `1_bgem3_dense_raw_vi` | 0.4056 | 0.6567 | 0.9233 | 0.6956 | 0.5405 | 76.1 |
| `2_bgem3_hybrid_rrf_raw_vi` | 0.4889 | 0.6500 | 0.9233 | 0.7456 | 0.5125 | 104.3 |
| `3_bgem3_hybrid_translated_bm25` | 0.2278 | 0.6944 | 0.7967 | 0.5711 | 0.3915 | 40.1 |
| `4_bgem3_hybrid_rerank_raw_vi` | 0.1556 | 0.5744 | 0.7567 | 0.5411 | 0.4129 | 705.9 |
| `5_bgem3_hybrid_rerank_translated_en` | 0.2222 | 0.7411 | 0.8678 | 0.6244 | 0.4533 | 765.9 |

## Translation Trace & Technical Terminology Check

- Missing English uppercase acronyms in translated queries: 1

