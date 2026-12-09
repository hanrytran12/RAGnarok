# RAGnarok V2 — Corrected QASPER Stage 1 Retrieval Ablation Report

> [!IMPORTANT]
> V2 enforces R02 document-aware matching (`resolved_paper_id == expected_paper_id`), provenance block IDs where matched, novelty-gain deduplication (overlapping duplicate hits cannot inflate recall or nDCG > 1.0), and separate reporting of `H0` (`recursive_1000_200`) vs constant `structure_512` `A`–`E`.

- **Frozen Commit SHA:** `9d20019e6e61aaa37508566ad2504d3a389dadd6`
- **Dev Split:** `data/qasper/splits/dev.json` (`sha256:5515883ee732`)
- **Inspected Regression Split:** `data/qasper/splits/test.json` (`sha256:db6d414328e4`)
- **Fresh Held-Out Split:** `data/qasper/splits/fresh_test.json` (`sha256:c5e3e2f2a873`)
- **Disjointness:** 0 overlapping paper IDs and 0 overlapping question IDs across dev, regression, and fresh splits.

## Fresh Held-Out Split (`fresh_test.json` — Untouched Final Retrieval Benchmark)

- Papers: `36` | Questions: `100` (`80` answerable, `20` unanswerable)

### Paper-Scoped Retrieval Metrics (`@5` & Indexing Coverage)

| Config | Chunking | Recall@1 | Recall@3 | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Idx Cov | Top-5 Cov | Mean Latency (ms) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | `recursive_1000_200` | 0.1220 | 0.3525 | 0.4628 | 0.2450 | 0.4838 | 0.3048 | 0.9944 | 0.3626 | 17.0 | 168.6 |
| `A_minilm_dense_baseline` | `structure_512` | 0.1605 | 0.5034 | 0.6294 | 0.3050 | 0.5729 | 0.3852 | 0.9981 | 0.5458 | 56.8 | 168.6 |
| `B_bgem3_dense` | `structure_512` | 0.3886 | 0.6776 | 0.8016 | 0.3275 | 0.7496 | 0.4546 | 0.9981 | 0.7028 | 130.1 | 1220.3 |
| `C_bm25_sparse` | `structure_512` | 0.2309 | 0.5041 | 0.6956 | 0.2675 | 0.5696 | 0.3451 | 0.9981 | 0.6168 | 1.9 | 8.1 |
| `D_bgem3_hybrid_rrf` | `structure_512` | 0.2950 | 0.6005 | 0.7724 | 0.3075 | 0.6610 | 0.4081 | 0.9981 | 0.6897 | 45.8 | 1093.1 |
| `E_bgem3_hybrid_rerank` | `structure_512` | 0.3201 | 0.6680 | 0.7960 | 0.3150 | 0.7131 | 0.4280 | 0.9981 | 0.7065 | 1182.0 | 2264.3 |

### Corpus-Wide Retrieval Metrics (Cross-Paper Candidates Filtered by R02 Identity Check)

| Config | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Wrong-Paper Filtered | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | 0.0575 | 0.1604 | 0.2211 | 0.3025 | 0.1815 | 6 | 16.0 |
| `A_minilm_dense_baseline` | 0.1158 | 0.2980 | 0.4250 | 0.4369 | 0.2582 | 15 | 20.5 |
| `B_bgem3_dense` | 0.1428 | 0.3955 | 0.5829 | 0.4867 | 0.3030 | 29 | 60.7 |
| `C_bm25_sparse` | 0.0814 | 0.3239 | 0.4238 | 0.4252 | 0.2614 | 25 | 3.5 |
| `D_bgem3_hybrid_rrf` | 0.1132 | 0.3437 | 0.5286 | 0.4544 | 0.2860 | 15 | 45.3 |
| `E_bgem3_hybrid_rerank` | 0.2179 | 0.5166 | 0.6728 | 0.5842 | 0.3394 | 27 | 1275.8 |

## Inspected Regression Split (`test.json` — Same Questions as V1 Under R02 Rules)

- Papers: `34` | Questions: `100` (`80` answerable, `20` unanswerable)

### Paper-Scoped Retrieval Metrics (`@5` & Indexing Coverage)

| Config | Chunking | Recall@1 | Recall@3 | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Idx Cov | Top-5 Cov | Mean Latency (ms) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | `recursive_1000_200` | 0.1822 | 0.3505 | 0.4343 | 0.2250 | 0.5065 | 0.3150 | 0.9806 | 0.3866 | 14.2 | 168.7 |
| `A_minilm_dense_baseline` | `structure_512` | 0.2050 | 0.4634 | 0.6102 | 0.2600 | 0.5513 | 0.3616 | 0.9827 | 0.5572 | 14.2 | 168.6 |
| `B_bgem3_dense` | `structure_512` | 0.4274 | 0.6113 | 0.7397 | 0.2925 | 0.7304 | 0.4492 | 0.9827 | 0.6890 | 46.8 | 1225.1 |
| `C_bm25_sparse` | `structure_512` | 0.2049 | 0.5438 | 0.6900 | 0.2675 | 0.5485 | 0.3625 | 0.9827 | 0.6199 | 1.5 | 8.1 |
| `D_bgem3_hybrid_rrf` | `structure_512` | 0.4413 | 0.6043 | 0.7115 | 0.2600 | 0.7246 | 0.4207 | 0.9827 | 0.6285 | 49.6 | 1093.0 |
| `E_bgem3_hybrid_rerank` | `structure_512` | 0.3941 | 0.6821 | 0.7816 | 0.2900 | 0.7179 | 0.4491 | 0.9827 | 0.6868 | 929.0 | 2264.3 |

### Corpus-Wide Retrieval Metrics (Cross-Paper Candidates Filtered by R02 Identity Check)

| Config | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Wrong-Paper Filtered | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | 0.0747 | 0.1688 | 0.2162 | 0.3050 | 0.1647 | 32 | 11.5 |
| `A_minilm_dense_baseline` | 0.0701 | 0.2331 | 0.3762 | 0.3406 | 0.2254 | 45 | 13.0 |
| `B_bgem3_dense` | 0.1576 | 0.3448 | 0.4841 | 0.4569 | 0.2819 | 57 | 44.9 |
| `C_bm25_sparse` | 0.0825 | 0.2949 | 0.4326 | 0.3906 | 0.2553 | 51 | 2.8 |
| `D_bgem3_hybrid_rrf` | 0.0936 | 0.3534 | 0.4997 | 0.4279 | 0.2751 | 28 | 42.2 |
| `E_bgem3_hybrid_rerank` | 0.2403 | 0.5221 | 0.6423 | 0.5988 | 0.3722 | 39 | 1290.1 |
