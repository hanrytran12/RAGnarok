# PaperLens — Validation & Hardening Sprint Report (`R01–R10`)

**Target Branch:** `feat/scientific-rag-upgrade`  
**Audit Baseline Commit:** `e8f14a1` (`19` commits ahead of `main` `6de7356`)  
**Frozen Evaluation Commit:** `9d20019e6e61aaa37508566ad2504d3a389dadd6` ([`reports/validation/benchmark_freeze_manifest.json`](../reports/validation/benchmark_freeze_manifest.json))  
**Environment:** Windows 11, Python `3.11.9`, Intel Core i5-11400H (`~16 GB` RAM), NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM, `torch==2.6.0+cu124`), plus verified clean CPU-only venv (`torch==2.15.0+cpu`), Google Gemini `gemini-3.5-flash-lite` (`openai_compatible`)  
**Project Name Note:** Renamed from `RAGnarok` to `PaperLens` post-verification; preserved historical benchmark/audit artifacts retain the original name.

---

## A. Executive Summary

### 1. Initial Repository State & Confirmed Defects
Independent inspection of `e8f14a1` ([`docs/validation-audit.md`](validation-audit.md)) confirmed **9 concrete defects/gaps** across `R01–R09`:
- **R01:** `run_stage2_qa_for_config` dropped pre-generation abstentions from `answer_metric_rows` (`79/80` denominators on `A` and `D` in `qasper_ablation_v1.json`), excluded failed requests from aggregate rates, and omitted zero-citation answers from citation scoring.
- **R02:** Corpus-wide retrieval matching evaluated chunk text without checking source paper identity, double-counted overlapping duplicate hits on `34/80` `A` and `42/80` `E` queries (inflating `nDCG@5`), omitted block-level `source_block_ids`, and reported `@10` metrics on top-5 lists.
- **R03:** Post-V1 inspection of `test.json` guided `AbstentionPolicy.is_llm_abstention()`, invalidating `test.json` as an untouched final held-out set.
- **R04:** `Settings.min_evidence_score` defaulted to `None` with no `AbstentionProfileRegistry` to reconcile incompatible score scales (`MiniLM` cosine vs. `RRF` vs. `BM25` vs. `BGE-reranker` sigmoid).
- **R05:** `ChatService.chat()` returned uncited or hallucinated-citation responses with `type="rag"`, and `ContextBuilder` did not deduct prompt/question/history tokens from a model input budget.
- **R06:** `collection_name_for()` omitted parser, OCR, chunk size, overlap, and tokenizer settings (colliding on `512 -> 256` changes), `force_reindex=true` left stale chunks, empty documents could be registered cleanly, and partial Chroma/BM25 failures lacked rollback or per-document locking.
- **R07 / R08 / R09:** Missing VI translation audit queue, missing dev-validated language profiles, missing `.github/workflows/ci.yml`, non-portable `pywin32` / `-e git+...` lines in `requirements.lock`, unbounded `ChatRequest` lengths, and no restart recovery test.

### 2. Issues Not Reproduced / Verified Safe Before Changes
- Existing core upload safety (traversal strip, `%PDF-` magic check, `413` size cap), `CrossEncoderReranker` double-checked loading lock, `BM25IndexRepository` thread lock + atomic JSON save, mid-response `INSUFFICIENT_EVIDENCE:` detection, and `</evidence>` escaping passed all baseline tests cleanly.

### 3. Implemented Corrections & Final System State
All P0 hardening items (`R01–R06`, `R09.1`, `R09.4`, `R09.5`, `R10`), `R07` automated VI audit, `R08` (`P1`) dev-validated language profiles, clean CPU-only venv verification, live PDF + restart runtime smoke testing, and frozen V2 evaluations (preserved V1 files untouched) are implemented and verified. At final check: **`77 passed, 2 deselected`** fast tests, **`2 passed`** slow CUDA smoke tests, **`ruff check` clean**, and **`293/293` attempted live Gemini calls succeeded (`0` failed)** on untouched `fresh_test.json`.

---

## B. `R01–R10` Completion Matrix

Vocabulary strictly uses: `VERIFIED`, `IMPLEMENTED_NOT_VERIFIED`, `PARTIAL`, `BLOCKED`, `NOT_RUN`, `DEFERRED`, `NOT_REPRODUCED`.

| Task | Priority | Status | Confirmed Root Cause | Implementation Summary | Relevant Source Files | Tests Executed | Verification Evidence | Remaining Limitations |
|---|---:|---|---|---|---|---|---|---|
| **R01** Strict Metrics & Denominators | P0 | `VERIFIED` | Pre-abstentions, failed LLM calls, and zero-citation outputs omitted from V1 denominators. | Added 9 mutually exclusive `OUTCOME_CATEGORIES`, strict (`0.0` penalty) vs. conditional answer metrics, answer-type slices, and fixed `selective_risk_coverage` algebraic cancellation (`(tp-fp)/total`). | `app/evaluation/metrics.py`, `app/evaluation/runner.py`, `app/generation/abstention_profiles.py`, `scripts/run_strict_regression_from_v1.py`, `scripts/run_strict_qa_v2.py` | `test_strict_metrics_and_matching.py`, `test_abstention_profiles_and_citation_enforcement.py`, `test_benchmark_runner.py` | `77/77` fast tests; `strict_qa_v2_regression.md` (`300` V1 records rescored); live `strict_qa_v2.md` (`300` fresh Qs). | `exact_match`/`token_f1` remain lexical against terse QASPER gold spans. |
| **R02** Evidence Matching Correctness | P0 | `VERIFIED` | Corpus-wide matcher ignored `paper_id`, and `metrics.py` awarded repeated gain on overlapping duplicates. | Enforced `resolved_paper_id == expected_paper_id` first (`wrong_paper` diagnostic), propagated `source_block_ids`, added hierarchical provenance/substring/token-recall alignment + `evaluate_indexing_coverage`, bounded novelty-gain `ndcg@k <= 1.0`, and fixed `@K` matching `final_top_k`. | `app/evaluation/matching.py`, `app/evaluation/metrics.py`, `app/chunking/*`, `app/repositories/vector_store.py`, `app/evaluation/runner.py` | `test_strict_metrics_and_matching.py` (`3` R02 unit tests), Stage 1 V2 & Cross-lingual V2 | Filtered `28–57` wrong-paper candidates (`test.json`), `15–29` (`fresh_test.json`), `120–157` (`crosslingual_vi_en_v2`); generated 40-item `fuzzy_match_audit.md`. | `fuzzy_match_audit.md` awaits human verification (`PENDING_HUMAN_REVIEW`). |
| **R03** Fresh Held-Out Protocol | P0 | `VERIFIED` | `test.json` influenced post-eval `abstention.py` fixes and could no longer serve as untouched final test set. | Preserved `test.json` as `inspected_regression`; added paper/QID exclusion sampling and generated `fresh_test.json` (`36` papers, `100` Qs = `80/20`, seed `2026`); froze SHA-256 & git SHA (`9d20019`) before evaluation. | `app/evaluation/qasper.py`, `scripts/prepare_qasper.py`, `scripts/run_benchmark_v2.py`, `reports/validation/{qasper_split_manifest,benchmark_freeze_manifest}.json` | `test_qasper_exclusion_prevents_dev_or_inspected_paper_overlap` | Manifest verifies `paper_overlap_verified_zero=true` and `question_id_overlap_verified_zero=true`. | None within QASPER v0.3 split isolation. |
| **R04** Calibrated Abstention Profiles | P0 | `VERIFIED` | `MIN_EVIDENCE_SCORE=None` by default; no cross-distribution compatibility check across cosine, RRF, BM25, and reranker scores. | Added `AbstentionProfile` & `AbstentionProfileRegistry.resolve()` with strict compatibility validation; calibrated 5 dev profiles on `dev.json` under `min_false_abstention` (`FAR <= 0.05`) in `configs/abstention_profiles.json`. | `app/generation/abstention_profiles.py`, `app/core/config.py`, `app/services/chat_service.py`, `scripts/calibrate_abstention_profiles.py`, `configs/abstention_profiles.json` | `test_abstention_profile_calibration_objectives_and_compatibility`, `live_runtime_smoke.py` | Runtime resolved `bge_m3_hybrid_rerank_structure_512` (`0.0073`); live `strict_qa_v2` cut `D`/`E` false abstentions to `12.5%` with `0.8800` Abstention Acc. | Dev-calibrated English QASPER thresholds may require recalibration on distant PDF subdomains. |
| **R05** Citation Enforcement & Repair | P0 | `VERIFIED` | `ChatService` returned uncited/invalid-citation outputs as grounded answers; `ContextBuilder` lacked input-budget deduction. | Classified outputs into 5 categories, added max-1-call `build_citation_repair_messages`, downgraded post-repair failures to `insufficient_evidence`, accounted for headers/separators/escaping + `max_model_input_tokens=6000`. | `app/generation/{citation_validator,context_builder,prompts}.py`, `app/services/chat_service.py`, `app/schemas/request.py` | `test_citation_classification_and_bounded_repair_workflow`, `test_context_budget_accounting_and_request_bounds`, live `/chat` smoke | Unit tests verify invalid/missing recovery & repair exhaustion fallback; live smoke & `strict_qa_v2` achieved `1.0000` citation validity & coverage. | `cl100k_base` token counter approximates Gemini's proprietary tokenizer; valid `[C#]` checks ID integrity, not full semantic entailment. |
| **R06** Index Fingerprinting & Consistency | P0 | `VERIFIED` | Collection naming omitted chunk params/parser settings; `force_reindex` left stale chunks; missing locks & rollback on Chroma/BM25/SQLite. | Added canonical 15-field SHA-256 `IndexConfigFingerprint` scoped into collection names & `/health`; SQLite `ALTER TABLE` migration (`pending`/`completed`/`failed`); per-doc `asyncio.Lock`; 422 empty-chunk guard; stale chunk purge; Chroma+BM25 rollback. | `app/core/index_fingerprint.py`, `app/repositories/{vector_store,document_registry}.py`, `app/services/document_service.py`, `app/api/endpoints/health.py` | `test_index_fingerprint_and_consistency.py` (`3/3`), `live_runtime_smoke.py` | Concurrency/rollback/stale-purge tests pass; `pdf_e2e_v2` & `/health` expose `6f1eb0c778...`; live smoke verified dedup, `force_reindex`, and restart recovery. | Pre-fingerprint legacy Chroma collections require re-upload/`force_reindex` rebuild (no silent deletion). |
| **R07** VI Dataset Automated Audit | P0 | `VERIFIED` *(pipeline; dataset `F10` stays `PARTIAL`)* | `qasper_vi_en.json` lacked integrity checks and structured human review workflow. | Built `vi_audit.py` + `scripts/audit_vi_dataset.py` (IDs, duplicates, numbers, acronyms, polarity, question type) and explicit `--apply-decisions` rejecting automated reviewers; generated 35-item `vi_en_review_queue.md`. | `app/evaluation/vi_audit.py`, `scripts/audit_vi_dataset.py`, `tests/unit/test_vi_dataset_audit.py`, `reports/validation/vi_en_review_queue.md` | `test_vi_dataset_audit.py` (`3/3`) | Audit found `0` errors, `2` warnings, `1` info across `35` Qs; all `35` kept `PENDING_HUMAN_REVIEW`. | Actual human native review of the 35 translations has not yet been performed (`F10 = PARTIAL`). |
| **R08** Language-Aware Retrieval Profiles | P1 | `VERIFIED` | Runtime applied hybrid+rerank uniformly across EN and VI even though raw VI reranking degraded single-paper recall. | Added `app/retrieval/profiles.py` (`english_hybrid_rerank`, `multilingual_dense`, `vietnamese_en`, `fast_bm25`, `auto_language`, `custom` + mixed VI/EN & safe fallback); evaluated all 5 VI strategies on dev subset `qasper_vi_en_dev.json` (`15` Qs, `0` overlap). | `app/retrieval/profiles.py`, `app/retrieval/query_translation.py`, `app/services/chat_service.py`, `data/eval/qasper_vi_en_dev.json`, `scripts/run_vi_dev_profile_eval.py` | `test_retrieval_profiles.py` (`3/3`), `vi_dev_profile_eval.md` | Dev eval confirmed `vietnamese_en` (`BGE-M3` dense) reached `0.9233` paper-scoped R@5 in `76.1 ms` (`0` translation cost) vs `0.8678` translated rerank (`+7.9s`). | In corpus-wide multi-paper search without `document_id`, translated hybrid+rerank outperformed raw VI dense (`0.7344` vs `0.5067` on dev). |
| **R09** CI, Clean Env & Live Verification | P0 | `PARTIAL` | Missing `.github/workflows/ci.yml`, non-portable `requirements.lock`, unbounded `ChatRequest`, untested process-restart persistence. | Created CPU CI YAML (`.github/workflows/ci.yml`), cleaned `requirements.lock`, added `ChatRequest` bounds, verified clean CPU venv (`clean_env_check.json`), ran slow CUDA smoke (`2/2`) and live 2-process PDF + restart smoke (`live_runtime_smoke.json`). | `.github/workflows/ci.yml`, `requirements.lock`, `app/schemas/request.py`, `scripts/run_live_runtime_smoke.py`, `reports/validation/{clean_env_check,live_runtime_smoke}.json` | `pytest -m "not slow"` (`77/77`), `pytest -m slow` (`2/2`), CPU venv check (`PASSED`), live smoke (`PASSED`) | Clean CPU venv ran `/health` + `ruff` + `77` tests cleanly (`torch-2.15.0+cpu`); live PDF smoke verified Docling+Gemini+restart recovery. | **Remote CI run is `IMPLEMENTED_NOT_VERIFIED`** (not yet pushed to GitHub); **local Ollama live inference is `NOT_RUN`** (mocked HTTP only; no local `ollama` binary). |
| **R10** Final Benchmarks & Documentation | P0 | `VERIFIED` | Reports needed frozen `fresh_test` V2 results, V1->V2 methodology reconciliation, portfolio brief, and hardening matrix. | Generated `qasper_ablation_v2`, `strict_qa_v2_regression`, `strict_qa_v2`, `pdf_e2e_v2`, `crosslingual_vi_en_v2`, `validation_summary.md`, `portfolio-evidence.md`, `validation-hardening-report.md`, and updated `README.md`, `implementation-report.md`, `engineering-notes.md`. | `docs/*.md`, `README.md`, `reports/validation/validation_summary.md`, `reports/benchmarks/*_v2.*` | `ruff check`, `pytest -m "not slow"`, merge-readiness git audit | V1 files untouched; all V2 benchmarks reproducible with manifest `9d20019`; `77/77` fast tests pass. | Merging/pushing branch intentionally deferred to repository owner. |

---

## C. Test & Environment Evidence

- **Local Fast Suite (after final code edits):**
  - Command: `.\.venv\Scripts\pytest.exe -m "not slow" -v --tb=short` -> **`77 passed, 2 deselected in 12.00s`** (0 failed, 0 skipped within non-slow suite; `2` real-model CUDA smoke tests deselected cleanly by `-m "not slow"`).
  - Command: `.\.venv\Scripts\ruff.exe check app/ scripts/ tests/` -> **`All checks passed!`** (re-verified at final merge audit below).
- **Local Real-Model CUDA Smoke Tests (`tests/integration/test_real_models_smoke.py`):**
  - Command: `.\.venv\Scripts\pytest.exe tests/integration/test_real_models_smoke.py -m slow -v` -> **`2 passed in 28.83s`** (`all-MiniLM-L6-v2`, `BAAI/bge-m3`, and `BAAI/bge-reranker-v2-m3` verified on RTX 3050 CUDA).
- **Local Clean CPU-Only Virtualenv Installation (`reports/validation/clean_env_check.json`):**
  - Fresh `.venv_clean_check` with Python `3.11.9`, CPU `torch-2.15.0+cpu`, `pip install -e ".[dev]"` -> `GET /health` returned `200 OK` (`device="cpu"`), `ruff` passed, `pytest -m "not slow" -q` -> **`77 passed, 2 deselected in 7.08s`**, temporary `.venv_clean_check` removed afterwards (`clean_venv_removed=true`).
- **Live Runtime & Process Restart Smoke (`scripts/run_live_runtime_smoke.py`, `reports/validation/live_runtime_smoke.json`):**
  - Status: **`PASSED`** against `data/sample_pdfs/vaswani2017_attention.pdf` (`docling` `52` chunks) and live `gemini-3.5-flash-lite`, covering `/health` fingerprint, upload, scoped `/chat` (`validly_cited`, `[C1, C2]`, calibrated `bge_m3_hybrid_rerank_structure_512`), duplicate upload (`duplicate=true`), `force_reindex=true`, and cold Process-2 restart recovery answering from persisted Chroma+BM25+SQLite stores (`[C1]`).
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Local YAML verified (`yaml.safe_load`); remote GitHub workflow execution status is **`IMPLEMENTED_NOT_VERIFIED`** because the branch has not been pushed.
- **Ollama Live Daemon Adapter:** Status **`NOT_RUN`** (Ollama is not installed locally; unit tests validate `OllamaLLMProvider` via mocked async `httpx` responses).

---

## D. Evaluation Results Overview

Full tables, methodology deltas, denominators, and error samples are documented in [`reports/validation/validation_summary.md`](../reports/validation/validation_summary.md), [`reports/benchmarks/qasper_ablation_v2.md`](../reports/benchmarks/qasper_ablation_v2.md), [`reports/benchmarks/strict_qa_v2_regression.md`](../reports/benchmarks/strict_qa_v2_regression.md), [`reports/benchmarks/strict_qa_v2.md`](../reports/benchmarks/strict_qa_v2.md), [`reports/benchmarks/crosslingual_vi_en_v2.md`](../reports/benchmarks/crosslingual_vi_en_v2.md), and [`reports/benchmarks/pdf_e2e_v2.md`](../reports/benchmarks/pdf_e2e_v2.md).

Key verified highlights on the untouched **`fresh_test.json`** split (`36` papers, `100` Qs = `80/20`, frozen SHA `9d20019`, `0` paper/QID overlap with `dev.json` or `test.json`):
- **Stage 1 Retrieval:**
  - *Paper-Scoped `Recall@5`:* `H0` (`MiniLM` recursive `1000/200`) = `0.4628` -> `A` (`MiniLM` `structure_512`) = `0.6294` -> `B_bgem3_dense` = **`0.8016`** (`MRR@5 = 0.7496`, `nDCG@5 = 0.4546`) vs. `E_bgem3_hybrid_rerank` = `0.7960` (`MRR@5 = 0.7131`, `nDCG@5 = 0.4280`, `2264.3 MB` peak VRAM).
  - *Corpus-Wide `Recall@5` (`27` wrong-paper candidates filtered on `E`):* `H0 = 0.2211`, `A = 0.4250`, `B = 0.5829`, `C = 0.4238`, `D = 0.5286`, **`E_bgem3_hybrid_rerank = 0.6728`** (`MRR@5 = 0.5842`, `nDCG@5 = 0.3394`).
- **Stage 2 Live Strict QA (`gemini-3.5-flash-lite`, `293` attempted calls, `0` failed, `0` invalid/missing citations):**
  - `A`: Strict F1 `0.1803`, Cond F1 `0.2404` (`60`), Abs Acc `0.7800`, Unans F1 `0.6207`, False Abst `0.2500`, False Ans on Unans `0.1000`, Cit Validity/Coverage `1.0000`.
  - `D`: Strict F1 **`0.2318`**, Cond F1 **`0.2649`** (`70`), Abs Acc **`0.8800`**, Unans F1 **`0.7500`**, False Abst **`0.1250`**, False Ans on Unans `0.1000`, Cit Validity/Coverage `1.0000`.
  - `E`: Strict F1 `0.2279`, Cond F1 `0.2605` (`70`), Abs Acc **`0.8800`**, Unans F1 **`0.7500`**, False Abst **`0.1250`**, False Ans on Unans `0.1000`, Cit Validity/Coverage `1.0000` (with `94` vs `100` LLM requests thanks to pre-generation threshold `0.0073`).

---

## E. Human Review Status

- **Vietnamese Translation Dataset (`data/eval/qasper_vi_en.json` & `data/eval/qasper_vi_en_dev.json`):**
  - Automated audit completed (`35/35` structural checks `errors=0`, `warnings=2`, `info=1` in [`reports/validation/vi_en_review_queue.md`](../reports/validation/vi_en_review_queue.md)).
  - **Human Reviews Completed:** `0 / 35` (`PENDING_HUMAN_REVIEW: 35`). No AI process is permitted to promote items to `APPROVED_BY_HUMAN`. Feature `F10` remains **`PARTIAL`**.
- **Fuzzy Evidence-Matching Audit ([`reports/validation/fuzzy_match_audit.md`](../reports/validation/fuzzy_match_audit.md)):**
  - `40` `token_recall` samples exported for inspection.
  - **Human Reviews Completed:** `0 / 40` (`PENDING_HUMAN_REVIEW`). Automated fuzzy sampling is never reported as human-verified.
- **Faithfulness Support Assessment ([`reports/benchmarks/manual_faithfulness_audit.md`](../reports/benchmarks/manual_faithfulness_audit.md)):**
  - Historical `18`-item `test.json` audit from V1 remains preserved (`15/18` supported/correctly abstained, `2/18` false abstentions, `1/18` valid `[C1]` ID with flawed reasoning `a8675869`); live `strict_qa_v2` additionally logs qualitative failure samples on `fresh_test.json`.

---

## F. Known Limitations

1. **Pending Human Reviews:** Both `qasper_vi_en.json` (`35` items) and `fuzzy_match_audit.md` (`40` items) await human sign-off.
2. **External Verification Gaps:** Remote GitHub Actions CI execution (`IMPLEMENTED_NOT_VERIFIED`) and live local Ollama generation (`NOT_RUN`) have not executed in this workspace.
3. **4 GB VRAM Latency Budget:** Running `BAAI/bge-reranker-v2-m3` (`fp16`, `20` pairs x `512` tokens) adds `~1.0–1.2s` mean latency per query (`P50 = 1167.2 ms` on `fresh_test` paper-scoped) and shares the `4 GB` GPU budget (`2264.3 MB` peak VRAM); running local 8B Ollama simultaneously with `BAAI/bge-m3` + `bge-reranker` on a 4 GB card would offload layers to system RAM or OOM.
4. **Domain Calibration Scope & Token Estimation:** Abstention thresholds in `configs/abstention_profiles.json` are calibrated exclusively on QASPER academic CS abstracts/papers and do not automatically generalize to unrelated PDF genres; `ContextBuilder` uses `cl100k_base` rather than Gemini's proprietary tokenizer.
5. **External LLM Privacy Boundary:** When `LLM_PROVIDER=openai_compatible` (Gemini), retrieved evidence chunks and questions are transmitted externally; purely local processing requires `LLM_PROVIDER=ollama`.
6. **Docling Title & Legacy Index Behavior:** Docling still tags titles as section headers on both arXiv test PDFs (`title=null`), and existing pre-fingerprint Chroma collections require re-upload or `force_reindex=true`.

---

## G. Portfolio Readiness Evaluation

- **Safe, Evidence-Backed Claims:**
  - Pretrained bi-encoder/cross-encoder inference optimization (`fp16`, `torch.inference_mode()`, model unloading within `4 GB` VRAM / `2.26 GB` peak).
  - RRF hybrid retrieval, scientific lexical tokenization, Lucene-floored single-paper BM25, `Docling`/`PyPDF` structure-aware chunking, and 15-field SHA-256 index fingerprinting with Chroma/BM25/SQLite consistency rollback.
  - Strictly isolated dev/regression/held-out QASPER benchmarking showing `+28.6%` relative strict answer F1 gain (`0.1803 -> 0.2318`), halved false abstentions (`25.0% -> 12.5%`), `100%` citation ID validity/coverage on `fresh_test.json`, and `0.8342` `VI -> EN` `Recall@5`.
- **Claims Requiring Additional Verification:** Live `OllamaLLMProvider` end-to-end latency/quality with a local 8B model; remote Linux GitHub Actions CI run; human native verification of Vietnamese QASPER translations and fuzzy evidence matches.
- **Claims That MUST NOT Appear in CV / Portfolio:** "Hallucination-free," "production-ready," "state-of-the-art," "trained/fine-tuned embeddings or LLMs," "human-verified Vietnamese benchmark," or citing conditional F1 or V1 inflated `nDCG@5` without methodology notes.

---

## H. Merge Readiness Decision

**Recommendation: `CONDITIONALLY_READY_FOR_MERGE`**

- **Rationale:** All mandatory P0 engineering implementations, strict/document-aware evaluation fixes (`R01–R06`, `R10`), `ruff` lint checks, `77/77` fast tests, `2/2` slow CUDA smoke tests, clean CPU-only venv verification, live runtime + cold restart smoke checks, and frozen V2 benchmarks on untouched `fresh_test.json` pass with zero unresolved critical correctness defects and preserved V1 artifacts.
- **Explicit Conditions Before Merging PR into `main`:**
  1. Trigger and confirm green execution of [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) on GitHub Actions Linux runners upon branch push (when remote push is authorized by the repository owner).
  2. Retain `F10` documented as **`PARTIAL`** until human review decisions are recorded in `reports/validation/vi_en_review_queue.md`.
  3. Rebuild any legacy local Chroma/BM25 indexes created prior to 15-field `IndexConfigFingerprint` (`force_reindex=true` or re-upload into the fingerprinted collection).
