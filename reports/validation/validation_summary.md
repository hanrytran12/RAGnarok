# PaperLens V1 vs V2 Validation & Methodology Delta Summary

**Validation Freeze SHA:** `9d20019e6e61aaa37508566ad2504d3a389dadd6`  
**Audit Baseline Commit:** `e8f14a1` (19 commits ahead of `main` `6de7356` prior to sprint hardening)

This summary explains why metrics changed between the initial V1 sprint (`reports/benchmarks/*_v1.*`) and the hardened V2 evaluation (`reports/benchmarks/*_v2.*`), separating **algorithmic differences**, **corrected evaluation rules (R01/R02)**, and **fresh dataset sampling (R03)** so distinct numbers are never conflated.

---

## 1. Split Partitioning & Provenance Guard (R03)

| Split | Path | Role | Seed | Papers | Qs (`Ans / Unans`) | SHA-256 Prefix | Overlap w/ Other Splits |
|---|---|---|---:|---:|---:|---|---:|
| Development | `data/qasper/splits/dev.json` | Chunking study, R04 threshold calibration, R08 VI dev eval | `42` | `31` | `75` (`60 / 15`) | `5515883ee732` | `0` papers, `0` QIDs |
| Inspected Regression | `data/qasper/splits/test.json` | Preserved V1 split (used after manual error audit; no longer untouched) | `42` | `34` | `100` (`80 / 20`) | `db6d414328e4` | `0` papers, `0` QIDs |
| Fresh Held-Out | `data/qasper/splits/fresh_test.json` | Untouched final retrieval & strict QA evaluation after freeze `9d20019` | `2026` | `36` | `100` (`80 / 20`) | `c5e3e2f2a873` | `0` papers, `0` QIDs |

*(Machine verification recorded in [`reports/validation/qasper_split_manifest.json`](qasper_split_manifest.json) and [`reports/validation/benchmark_freeze_manifest.json`](benchmark_freeze_manifest.json).)*

---

## 2. Same-Split V1 vs V2 Stage 1 Delta (`inspected_regression`: `test.json`)

Evaluating the **exact same `100` questions** (`34` papers) under corrected **R02** rules:

| Config | V1 Scoped R@5 | V2 Scoped R@5 | V1 Scoped nDCG@5 | V2 Scoped nDCG@5 | V1 Corpus R@5 | V2 Corpus R@5 | V1 Corpus nDCG@5 | V2 Corpus nDCG@5 | Wrong-Paper Filtered (Corpus) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | *(not in V1)* | `0.4343` | *(not in V1)* | `0.3150` | *(not in V1)* | `0.2162` | *(not in V1)* | `0.1647` | `32` |
| `A_minilm_dense_baseline` | `0.6102` | `0.6102` | `0.4225` | `0.3616` | `0.3762` | `0.3762` | `0.2769` | `0.2254` | `45` |
| `B_bgem3_dense` | `0.7397` | `0.7397` | `0.5281` | `0.4492` | `0.4881` | `0.4841` | `0.3396` | `0.2819` | `57` |
| `C_bm25_sparse` | `0.6900` | `0.6900` | `0.4533` | `0.3625` | `0.4347` | `0.4326` | `0.3046` | `0.2553` | `51` |
| `D_bgem3_hybrid_rrf` | `0.7115` | `0.7115` | `0.5128` | `0.4207` | `0.4997` | `0.4997` | `0.3348` | `0.2751` | `28` |
| `E_bgem3_hybrid_rerank` | `0.7816` | `0.7816` | `0.5375` | `0.4491` | `0.6423` | `0.6423` | `0.4493` | `0.3722` | `39` |

### Why Numbers Changed on `test.json`:
1. **`nDCG@5` decreased systematically (~`-0.06` to `-0.09`):** V1 awarded DCG relevance gain on every chunk matching an evidence list even when multiple retrieved chunks overlapped on the *same* gold passage (`34/80` `A` and `42/80` `E` candidate sets). R02 `compute_retrieval_metrics()` grants gain only on *newly uncovered* evidence indices (`seen_ev`), bounding `evidence_recall@k <= 1.0`, `novel_precision@k <= 1.0`, and `ndcg@k <= 1.0`.
2. **Small downward corpus-wide Recall shifts (`B: 0.4881 -> 0.4841`, `C: 0.4347 -> 0.4326`):** Enforcing `resolved_paper_id == expected_paper_id` filtered out `28–57` cross-paper distractor candidates per configuration, preventing accidental generic-phrase matches in unrelated papers from inflating recall.
3. **Architecture vs. Encoder Separation (`H0` vs `A`):** Separating historical `recursive_1000_200` MiniLM (`0.4343` scoped R@5) from `structure_512` MiniLM (`0.6102`) cleanly isolates the gain of structure-aware chunking (`+0.1759` scoped R@5 on `test.json`; `+0.1666` on `fresh_test.json`) from the gain of switching encoders/hybrid/reranking (`0.6102 -> 0.7816` on `test.json`; `0.6294 -> 0.7960` on `fresh_test.json`).

---

## 3. Same-Record V1 vs V2 Offline Strict R01 Re-Scoring (`test.json`)

Zero new LLM calls were run; all `300` preserved V1 records in [`reports/benchmarks/qasper_ablation_v1.json`](../benchmarks/qasper_ablation_v1.json) were re-scored through `compute_strict_qa_metrics` ([`strict_qa_v2_regression.md`](../benchmarks/strict_qa_v2_regression.md)):

| Config | V1 Lenient F1 | V2 Strict F1 | V2 Conditional F1 (`N`) | Answerable Resp Rate | Abs Acc | False Abst Rate | Cit Validity / Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | `0.1661` | `0.1640` | `0.2573` (`51/80`) | `0.6375` | `0.6800` | `0.3625` (`29/80`) | `1.0000` / `1.0000` |
| `D_bgem3_hybrid_rrf` | `0.1715` | `0.1694` | `0.2336` (`58/80`) | `0.7250` | `0.7400` | `0.2750` (`22/80`) | `1.0000` / `1.0000` |
| `E_bgem3_hybrid_rerank` | `0.1749` | `0.1749` | `0.2187` (`64/80`) | `0.8000` | `0.8000` | `0.2000` (`16/80`) | `1.0000` / `1.0000` |

**Why V2 Strict dropped on `A` and `D`:** V1 dropped 1 pre-generation abstention on each of `A` and `D` (`79/80` denominator instead of `80/80`). Exposing strict (`N=80`) alongside conditional (`N=51/58/64`) also reveals the coverage–precision trade-off: `A` scored higher *conditionally* (`0.2573`) only because it refused `36.25%` of answerable questions, whereas `E` answered `80%` with zero drop in citation validity.

---

## 4. Untouched Fresh Held-Out Results (`fresh_test.json` after Freeze `9d20019`)

### Stage 1 Retrieval (`36` Papers, `80` Answerable Qs, R02 Rules)

| Config | Scoped R@5 | Scoped nDCG@5 | Scoped Idx Cov | Corpus R@5 | Corpus MRR@5 | Corpus nDCG@5 | Wrong-Paper Filtered | Mean Scoped Lat (ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | `0.4628` | `0.3048` | `0.9944` | `0.2211` | `0.3025` | `0.1815` | `6` | `17.0` | `168.6` |
| `A_minilm_dense_baseline` | `0.6294` | `0.3852` | `0.9981` | `0.4250` | `0.4369` | `0.2582` | `15` | `56.8` | `168.6` |
| `B_bgem3_dense` | **`0.8016`** | **`0.4546`** | `0.9981` | `0.5829` | `0.4867` | `0.3030` | `29` | `130.1` | `1220.3` |
| `C_bm25_sparse` | `0.6956` | `0.3451` | `0.9981` | `0.4238` | `0.4252` | `0.2614` | `25` | **`1.9`** | `8.1` |
| `D_bgem3_hybrid_rrf` | `0.7724` | `0.4081` | `0.9981` | `0.5286` | `0.4544` | `0.2860` | `15` | `45.8` | `1093.1` |
| `E_bgem3_hybrid_rerank` | `0.7960` | `0.4280` | `0.9981` | **`0.6728`** | **`0.5842`** | **`0.3394`** | `27` | `1182.0` | `2264.3` |

### Stage 2 Live Strict QA (`gemini-3.5-flash-lite`, `100` Fresh Qs, Dev-Calibrated `min_false_abstention` Thresholds)

| Config | Thresh | Strict F1 | Cond F1 (`N`) | Strict ROUGE-L | Ans Resp Rate | Abs Acc | Unans F1 | False Abst | False Ans Unans | Cit Valid / Cov / Validly Cited | Req Success (`Failed`) | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `A_minilm_dense_baseline` | `0.1723` | `0.1803` | `0.2404` (`60`) | `0.1481` | `0.7500` | `0.7800` | `0.6207` | `0.2500` | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `154,201` |
| `D_bgem3_hybrid_rrf` | `0.0313` | **`0.2318`** | **`0.2649`** (`70`) | **`0.1968`** | **`0.8750`** | **`0.8800`** | **`0.7500`** | **`0.1250`** | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `196,406` |
| `E_bgem3_hybrid_rerank` | `0.0073` | `0.2279` | `0.2605` (`70`) | `0.1950` | **`0.8750`** | **`0.8800`** | **`0.7500`** | **`0.1250`** | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `187,051` |

*(Key finding: replacing brittle `unanswerable_f1`-like RRF thresholds with `min_false_abstention` calibrated on dev cut `D` and `E` false abstentions down to `12.50%` while raising abstention accuracy to `0.8800` and Unanswerable F1 to `0.7500`; `E` additionally saved `6` LLM calls via its `0.0073` pre-generation guard with zero false-abstention penalty relative to `D`.)*

---

## 5. Cross-Lingual V1 vs V2 (`data/eval/qasper_vi_en.json`, `35` Qs, `F10 = PARTIAL`)

- **Important Disclosure:** `data/eval/qasper_vi_en.json` remains `ai_authored_pending_human_review` (`35/35` `PENDING_HUMAN_REVIEW` in [`vi_en_review_queue.md`](vi_en_review_queue.md)).
- Under R02 document-aware matching over **all 34 `test.json` papers indexed together** (`crosslingual_vi_en_v2.md`), V2 confirms why paper scoping (`document_id`) and profile selection matter:
  - **Paper-Scoped Recall@5 (`nDCG@5`):** `VI_A_minilm = 0.3284 (0.2297)` vs **`VI_B_bgem3_dense = 0.8342 (0.4452)`** (`33.6 ms`, `0` translation tokens) vs `VI_E1_hybrid_rerank_raw_vi = 0.6953 (0.4142)` vs `VI_E2_hybrid_rerank_translated_en = 0.8353 (0.4368)` (`703.7 ms` + translation).
  - **Corpus-Wide 34 Papers Recall@5:** Filtering `120–157` wrong-paper distractors revealed `VI_A_minilm = 0.0421`, `VI_B_bgem3_dense = 0.2514`, `VI_D2_translated_bm25_hybrid = 0.2905`, and **`VI_E1_hybrid_rerank_raw_vi = 0.3431`**.
  - On independent 15-Q dev data (`data/eval/qasper_vi_en_dev.json`, [`vi_dev_profile_eval.md`](vi_dev_profile_eval.md)), `1_bgem3_dense_raw_vi` reached `0.9233` paper-scoped `Recall@5` (`76.1 ms`, `0` translation calls), validating `vietnamese_en` = BGE-M3 dense for PaperLens's primary paper-scoped assistant workflow.

---

## 6. End-to-End Real PDF & Calibration Evidence

- **Real PDF E2E V2 ([`pdf_e2e_v2.md`](../benchmarks/pdf_e2e_v2.md)):** Using `IndexConfigFingerprint` `6f1eb0c77802...`, Docling extracted `152` blocks / `35` sections / `7` tables / `11` captions / `69` chunks for `lewis2020_rag.pdf` (`0.99954` top reranker score) and `129` blocks / `27` sections / `4` tables / `9` captions / `52` chunks for `vaswani2017_attention.pdf` (`0.985043` top reranker score), compared to `19` and `15` raw blocks with PyPDF.
- **Dev Calibration Rationale ([`abstention_calibration_dev.json`](abstention_calibration_dev.json)):** `min_false_abstention` (`FAR <= 0.05` on `dev.json`) avoids `unanswerable_f1`'s `21.67%` false abstention rate while catching completely off-topic retrieval queries prior to generation.
