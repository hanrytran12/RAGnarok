# Cross-Lingual (Vietnamese Query -> English Paper) V2 Benchmark

- **Questions:** `35` (`data/eval/qasper_vi_en.json`, `verification_status=ai_authored_pending_human_review`, F10=`PARTIAL`)
- **Corpus Indexed:** `34` QASPER `test.json` papers (`structure_512` chunks, R02 document-aware matching)
- **Translation Calls:** `35/35` (`total_tokens=2185`)

## Paper-Scoped Cross-Lingual Retrieval

| Config | Recall@1 | Recall@3 | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Mean Ret+RR Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `VI_A_minilm_dense` | 0.1592 | 0.2461 | 0.3284 | 0.1771 | 0.4038 | 0.2297 | 13.4 |
| `VI_B_bgem3_dense` | 0.3290 | 0.6744 | 0.8342 | 0.3314 | 0.6986 | 0.4452 | 33.6 |
| `VI_D1_bgem3_hybrid_raw_vi` | 0.3228 | 0.6322 | 0.8146 | 0.3200 | 0.6876 | 0.4233 | 35.1 |
| `VI_D2_bgem3_hybrid_translated_bm25` | 0.4399 | 0.6421 | 0.7774 | 0.2971 | 0.7314 | 0.4365 | 37.0 |
| `VI_E1_hybrid_rerank_raw_vi` | 0.2698 | 0.4823 | 0.6953 | 0.3143 | 0.6419 | 0.4142 | 638.9 |
| `VI_E2_hybrid_rerank_translated_en` | 0.3705 | 0.6552 | 0.8353 | 0.3086 | 0.7333 | 0.4368 | 703.7 |

## Corpus-Wide Cross-Lingual Retrieval (All 34 Papers Indexed)

| Config | Recall@1 | Recall@3 | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Wrong-Paper Filtered | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VI_A_minilm_dense` | 0.0000 | 0.0135 | 0.0421 | 0.0114 | 0.0167 | 0.0172 | 157 | 11.6 |
| `VI_B_bgem3_dense` | 0.0483 | 0.2181 | 0.2514 | 0.1029 | 0.2405 | 0.1297 | 136 | 33.3 |
| `VI_D1_bgem3_hybrid_raw_vi` | 0.0443 | 0.2167 | 0.2788 | 0.1029 | 0.2210 | 0.1280 | 131 | 35.5 |
| `VI_D2_bgem3_hybrid_translated_bm25` | 0.0978 | 0.2250 | 0.2905 | 0.1314 | 0.2881 | 0.1635 | 133 | 35.5 |
| `VI_E1_hybrid_rerank_raw_vi` | 0.0588 | 0.2544 | 0.3431 | 0.1543 | 0.3167 | 0.2001 | 123 | 854.9 |
| `VI_E2_hybrid_rerank_translated_en` | 0.1005 | 0.2028 | 0.3348 | 0.1429 | 0.2819 | 0.1789 | 120 | 1096.0 |
