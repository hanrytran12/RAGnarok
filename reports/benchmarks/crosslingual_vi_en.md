# Cross-Lingual (Vietnamese Query -> English Paper) Benchmark

- Questions: `35` across `10` QASPER held-out papers
- Translation Status: `ai_authored_pending_human_review`
- Translated BM25 Enabled: `True`

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `VI_A_minilm_dense` | 0.3284 | 0.2571 | 0.6571 | 0.4038 | 0.2860 | 15.91 |
| `VI_C_bm25_raw_vi` | 0.2866 | 0.1543 | 0.4000 | 0.2714 | 0.1979 | 1.67 |
| `VI_B_bgem3_dense` | 0.8342 | 0.4629 | 0.9714 | 0.7033 | 0.5336 | 51.51 |
| `VI_D_bgem3_hybrid_raw_bm25` | 0.8146 | 0.4514 | 0.9714 | 0.6876 | 0.5156 | 45.29 |
| `VI_D_translated_bm25_hybrid` | 0.7666 | 0.4171 | 0.9429 | 0.7362 | 0.5183 | 54.32 |
| `VI_E_bgem3_hybrid_rerank` | 0.6953 | 0.3943 | 0.9143 | 0.6419 | 0.4655 | 612.10 |
