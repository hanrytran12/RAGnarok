# RAGnarok QASPER Ablation Benchmark Report

## Environment & Dataset
- Timestamp (UTC): `2026-12-09T11:40:55.264970+00:00`
- Hardware / Device: `NVIDIA GeForce RTX 3050 Laptop GPU` (CUDA=True, Torch `2.6.0+cu124`)
- Dataset: `allenai/qasper` v`0.3.0` (CC BY 4.0), seed=`42`
- Dev Split: `31` papers / `75` questions
- Held-out Test Split: `34` papers / `100` questions (`80` answerable, `20` unanswerable)
- Note: Evaluated on QASPER structured paper text (title, abstract, sections, captions), not raw PDF layout parsing.

## Chunking Study (QASPER Dev, Paper-Scoped, BGE-M3 Dense)

| Strategy | Chunks | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | Unmatched Ev | Index (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recursive_1000_200` | 1751 | 0.6253 | 0.2767 | 0.5472 | 0.4115 | 102 | 23.82 |
| `structure_256` | 1122 | 0.6938 | 0.3233 | 0.6014 | 0.4712 | 88 | 29.45 |
| `structure_512` | 751 | 0.7610 | 0.3933 | 0.6081 | 0.5151 | 67 | 37.24 |

## Retrieval Ablation (QASPER Held-Out Test — Paper-Scoped Primary)

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Warm P50 (ms) | Warm P95 (ms) | Rerank Mean (ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.6102 | 0.3450 | 0.8125 | 0.5513 | 0.4225 | 37.14 | 51.42 | 0.00 | 168.6 |
| `B_bgem3_dense` | 0.7397 | 0.4100 | 0.9000 | 0.7304 | 0.5281 | 106.86 | 258.72 | 0.00 | 1225.1 |
| `C_bm25_sparse` | 0.6900 | 0.3800 | 0.8625 | 0.5485 | 0.4533 | 2.27 | 4.29 | 0.00 | 1091.2 |
| `D_bgem3_hybrid_rrf` | 0.7115 | 0.3900 | 0.8875 | 0.7246 | 0.5128 | 59.81 | 115.25 | 0.00 | 1093.0 |
| `E_bgem3_hybrid_rerank` | 0.7816 | 0.4125 | 0.9375 | 0.7179 | 0.5375 | 1383.45 | 1768.19 | 1112.46 | 2264.2 |

## Retrieval Ablation (QASPER Held-Out Test — Corpus-Wide Secondary Slice)

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.3762 | 0.2600 | 0.6250 | 0.3406 | 0.2769 |
| `B_bgem3_dense` | 0.4881 | 0.2975 | 0.7250 | 0.4600 | 0.3396 |
| `C_bm25_sparse` | 0.4347 | 0.2675 | 0.6875 | 0.3931 | 0.3046 |
| `D_bgem3_hybrid_rrf` | 0.4997 | 0.2925 | 0.7500 | 0.4279 | 0.3348 |
| `E_bgem3_hybrid_rerank` | 0.6423 | 0.3575 | 0.8375 | 0.5988 | 0.4493 |

## Stage 2 End-to-End QA & Citation Evaluation

| Config | Token F1 | ROUGE-L | Cit ID Valid | Abstain Acc | Unans F1 | Failed Reqs | Gen P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.1664 | 0.1404 | 1.0000 | 0.6800 | 0.4839 | 0 | 2634.9 |
| `D_bgem3_hybrid_rrf` | 0.1719 | 0.1529 | 1.0000 | 0.7400 | 0.5357 | 0 | 2162.2 |
| `E_bgem3_hybrid_rerank` | 0.1770 | 0.1554 | 1.0000 | 0.8000 | 0.5833 | 0 | 1724.5 |
