# Manual Faithfulness Audit & Failure-Case Analysis

**Evaluated Configuration:** `E_bgem3_hybrid_rerank` (`BAAI/bge-m3` + BM25 Hybrid RRF + `BAAI/bge-reranker-v2-m3` + `gemini-3.5-flash-lite`)
**Dataset Split:** QASPER v0.3 Held-Out Test (`34` papers, `100` questions: `80` answerable, `20` unanswerable)
**Automated Citation ID Validity (`E`):** `1.0000` (`0` hallucinated `[C#]` IDs; `0` failed API requests out of `100`)

> **Important Distinction:** Automated citation ID validation verifies that every emitted `[C#]` tag exists in the retrieved evidence set supplied to the LLM. It does **not** prove semantic entailment. The table below reports manual inspection of **18 representative examples** comparing generated answers directly against retrieved evidence passages and gold labels.

---

## 1. Manual Inspection of 18 Representative Outputs

| # | QID (prefix) | Gold Unans | Pred Abstain | Cit IDs | Automated F1 | Manual Support Judgment | Inspection Notes |
|---:|---|---:|---:|---|---:|---|---|
| 1 | `52868394` | No | No | `C1, C2, C4` | 0.168 | **Supported** | Accurately identifies TripAdvisor hotel review scraping for HotelRec across Intro/Conclusion chunks. |
| 2 | `6295951f` | No | No | `C3, C1, C5` | 0.103 | **Supported** | Correctly extracts BiLSTM + MLP architecture; cites multiple chunks cleanly. |
| 3 | `cb4086ad` | No | No | `C1, C2, C3` | 0.430 | **Supported** | Correctly summarizes TENER's SOTA claims on English NER with GloVe 100d + CNN char embeddings. |
| 4 | `4de6bcdd` | No | No | `C3, C1` | 0.483 | **Supported** | Accurately describes Wikipedia controversial concept labeling in Dataset I. |
| 5 | `041529e1` | No | No | `C2, C1, C3` | 0.350 | **Supported** | Accurately cites exact margins (`15.6/16.5` on MCTest-150, `7.3/4.6` on MCTest-500). |
| 6 | `de346dec` | Yes | Yes | `[]` | N/A | **Correct Abstention** | Correctly outputs `INSUFFICIENT_EVIDENCE:` because paper never states publication language. |
| 7 | `00df1ff9` | No | No | `C1` | 0.070 | **Supported (Verbose vs Span)** | Identifies `non-pretrained Transformer baseline`; low Token F1 only due to explanatory phrasing vs 4-word gold span. |
| 8 | `5ae00591` | No | No | `C1, C5` | 0.000 | **Supported (Metric Mismatch)** | Correctly states Skip-gram & SubGram shared the 2.5M Wikipedia dataset; F1=0 because gold ref is `["Yes", "No"]`. |
| 9 | `814e9456` | No | No | `C5, C2, C1` | 0.175 | **Supported** | Accurately extracts `roughly 3,700 sentences` annotated at word-token level (`[C5]`). |
| 10 | `6b4006a9` | No | No | `C1` | 0.049 | **Supported (Verbose vs Span)** | Lists `Newsela`, `WikiSmall`, `WikiLarge` accurately; F1 penalized for adding dataset descriptions. |
| 11 | `2b32cf05` | No | Yes | `[]` | 0.000 | **False Abstention (Retrieval Miss)** | Evidence for subtask B post-processing F1 missed top-5; LLM honestly abstained rather than fabricating. |
| 12 | `b9686a16` | No | No | `C3, C1, C2, C5` | 0.161 | **Partial Support** | Summarizes retrieved text accurately, though gold hypothesis phrasing appeared outside retrieved top-5. |
| 13 | `ed7ce13c` | No | No | `C1` | 0.024 | **Supported (Metric Mismatch)** | Correctly explains dynamic graph-constructing back-propagation for Hungarian layer; F1 low vs single-word `"Yes"`. |
| 14 | `a8675869` | Yes | No | `C1` | N/A | **False Answer (Reasoning Error)** | Cited WMT14 En-De and IWSLT14 De-En (`[C1]`) and answered "Yes" to "other than German-English" — **valid ID, flawed inference**. |
| 15 | `29742374` | No | No | `C1, C2` | 0.533 | **Supported** | Faithfully quotes Cambridge dictionary rumor definition and unconfirmed-truth framing. |
| 16 | `1fa9b630` | Yes | Yes | `[]` | N/A | **Correct Abstention** | Correctly detects captions language is missing and emits `INSUFFICIENT_EVIDENCE:`. |
| 17 | `cc8f495c` | Yes | No | `C5, C1` | N/A | **Prompt-Format Miss (Faithful Text)** | Text honestly states "evidence does not explicitly compare overall size", but omitted `INSUFFICIENT_EVIDENCE:` prefix so scored as non-abstained. |
| 18 | `a926d71e` | Yes | No | `C5` | N/A | **Over-extrapolation Error** | Answered based on USAS supporting 8 languages (`[C5]`) without establishing which languages were actually included in the study population. |

### Manual Audit Summary (`n = 18`)
- **Fully Supported / Correct Abstentions:** **13 / 18 (72.2%)** (`11` supported answers + `2` correct abstentions)
- **Format-Only Abstention Miss (Factually Faithful Text):** **1 / 18 (5.6%)** (`cc8f495c`)
- **Partial Support / Retrieval-Limited:** **2 / 18 (11.1%)** (`2b32cf05` false abstention on retrieval miss; `b9686a16` missed hypothesis paragraph)
- **Supported Citation ID but Flawed Entailment / Inference:** **2 / 18 (11.1%)** (`a8675869`, `a926d71e`) — demonstrating empirically why **Citation ID Validity (`100%`) is necessary but insufficient for factual entailment**.

---

## 2. Observed Failure-Case Analysis Across All 6 F09 Categories

1. **Exact Terminology Failure (`B_bgem3_dense` Miss vs `C_bm25_sparse` Hit)**
   - **QID:** `acac0606aab83cae5d13047863c7af542d58e54c` (*"is this the first dataset with a grading scaling rather than binary?"*)
   - **Behavior:** Pure dense retrieval (`B_bgem3_dense`) failed to surface the supporting chunk in top-5, whereas exact lexical matching (`C_bm25_sparse`) matched lexical cues around grading/binary controversy estimation, and `E_bgem3_hybrid_rerank` promoted it into top-5.

2. **Semantic Retrieval Failure (`C_bm25_sparse` Miss vs `B_bgem3_dense` Hit)**
   - **QID:** `4dc4180127761e987c1043d5f8b94512bbe74d4f` (*"By how much do they outperform existing methods?"*)
   - **Gold Evidence:** `FLOAT SELECTED: Table 1: Semantic Relatedness Task Comparison.`
   - **Behavior:** Question phrasing (*"outperform existing methods"*) shares almost no lexical overlap with the table caption (*"Semantic Relatedness Task Comparison"*), causing BM25 to miss while BGE-M3 dense retrieval retrieves it.

3. **Incorrect Evidence Ranking (`D_bgem3_hybrid_rrf` Top-5 Miss vs `E_bgem3_hybrid_rerank` Hit)**
   - **QID:** `acac0606aab83cae5d13047863c7af542d58e54c` (and corpus-wide slice where `D` Recall@5 = `0.4997` jumps to `E` Recall@5 = `0.6423`).
   - **Behavior:** RRF fuses first-stage ranks without deep token-level query–passage cross-attention, leaving the decisive passage outside top-5 (within ranks 6–20). `BAAI/bge-reranker-v2-m3` re-scores the 20 candidates and elevates the true passage into top-5.

4. **Multi-Section Questions**
   - **QID:** `52868394eb2b3b37eb5f47f51c06ad53061f4495` (*"How did they obtain the dataset?"*, `9` gold evidence spans across multiple sections).
   - **Behavior:** `E` retrieved evidence across 3 distinct sections (`HotelRec`, `Introduction`, `Conclusion`), whereas `top_k=5` limits total coverage when evidence is fragmented across 5+ sections—justifying why `structure_512` (fewer, richer chunks) improved Recall@5 from `0.6253` (`recursive_1000_200`) to `0.7610` on dev.

5. **Insufficient Evidence & Calibration Edge Cases**
   - **Success case (`027814f3`):** When top-5 missed the table containing `37.17`, the model abstained with `INSUFFICIENT_EVIDENCE:` instead of fabricating the number.
   - **Failure cases (`a8675869`, `cc8f495c`):** Two failure modes remain: (a) citing a valid `[C1]` chunk while drawing the wrong boolean inference (`En-De`/`De-En` misread as "other than German-English"), and (b) answering honestly in prose without emitting the exact `INSUFFICIENT_EVIDENCE:` prefix. Additionally, `D_bgem3_hybrid_rrf`'s narrow RRF score band (`0.016–0.032`) yielded an overly aggressive dev threshold (`0.0311`), raising false abstentions (`26.25%` vs `17.50%` on `E`).

6. **Cross-Lingual Retrieval Failure (VI → EN)**
   - **Observed in `reports/benchmarks/crosslingual_vi_en.md` (`35` Vietnamese queries over `10` English papers):**
   - `VI_A_minilm_dense` (`Recall@5 = 0.3284`) and `VI_C_bm25_raw_vi` (`Recall@5 = 0.2866`) fail whenever Vietnamese questions lack shared English surface words (e.g., *"Họ đã thu thập bộ dữ liệu bằng cách nào?"* vs *"How did they obtain the dataset?"*).
   - `VI_B_bgem3_dense` jumps to `Recall@5 = 0.8342` (`Hit@5 = 0.9714`), yet adding raw Vietnamese BM25 (`VI_D = 0.8146`) or cross-lingual `bge-reranker-v2-m3` over noisy candidates (`VI_E = 0.6953`) degraded VI→EN top-5 recall relative to `BGE-M3` dense—demonstrating that cross-encoder rerankers can underperform bi-encoders under zero-shot Vietnamese-to-English query mismatch when raw BM25 pollutes candidates.
