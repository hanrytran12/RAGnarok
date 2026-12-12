# RAGnarok — Independent Validation Audit Report (Sprint Baseline)

**Audit Timestamp:** 2026-12-09T23:05:00+07:00  
**Target Branch:** `feat/scientific-rag-upgrade` (`19` commits ahead of `main`, clean working tree before sprint changes)  
**Hardware / Environment Verified:** Windows 11, Python `3.11.9`, NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM, CUDA), Gemini `gemini-3.5-flash-lite` free-tier API key configured locally (`377/500` RPD used at sprint start, `123` remaining; RPM=`15`), local `ollama` binary **not installed**.  
**Baseline Test Run Verified:** `.\.venv\Scripts\pytest.exe -m "not slow" -q` -> **`58 passed, 2 deselected`** (`2` slow CUDA smoke tests excluded).

---

## 1. Confirmed Defects Across R01–R09 (With Direct Code & Data Evidence)

### R01 — Strict Evaluation Denominators (`app/evaluation/runner.py`, `app/evaluation/metrics.py`) — **CONFIRMED**
- **Pre-generation abstention omitted from strict answer metrics (`app/evaluation/runner.py:694-710`):** When `policy.should_abstain_pre_generation(cands)` returns `True`, the loop records `pre_generation_abstained=True` and executes `continue` without appending `{"token_f1": 0.0, "rouge_l": 0.0, "exact_match": 0.0}` to `answer_metric_rows`. Verified in `reports/benchmarks/qasper_ablation_v1.json`: both `A_minilm_dense_baseline` and `D_bgem3_hybrid_rrf` scored `79/80` answerable questions instead of `80/80`.
- **Failed LLM requests excluded from aggregate answer & abstention denominators (`app/evaluation/runner.py:724-741`):** Exceptions append to `failures` and `continue`, leaving `answer_metric_rows`, `pred_abstained`, and `citation_validity_rates` untouched. Under partial outages, strict answer accuracy and abstention reliability would be overstated.
- **Zero-citation non-abstained answers excluded from citation validity denominator (`app/evaluation/runner.py:756-757`):** `citation_validity_rates` only appends when `validation.valid_ids or validation.invalid_ids` is truthy. Responses with missing citations completely disappear from citation scoring instead of reducing `citation_coverage` / `validly_cited_answer_rate`.
- **Missing categorizations & breakdowns:** No 9-class outcome breakdown distinguishing missing citations, invalid citations, malformed responses, request failures, and answer-type subsets (`extractive` / `abstractive` / `boolean` in `dev=45/25/7`, `test=53/42/19`).

### R02 — Document-Aware Evidence Matching & Retrieval Metrics (`app/evaluation/runner.py`, `app/evaluation/matching.py`, `app/evaluation/metrics.py`) — **CONFIRMED**
- **Missing paper-identity check during corpus-wide evaluation (`app/evaluation/runner.py:184-195`, `567-569`):** In `paper_scoped=False` mode, `_evaluate_candidates_against_qasper` passes chunks retrieved from all 34 papers directly to `chunk_matches_evidence(c.chunk.text, q.annotated_evidence)` without verifying `c.chunk.document_id == q.paper_id`. A generic phrase or benchmark citation (`>= 40` chars or `>= 0.60` token recall) in an unrelated paper can falsely count as a hit.
- **Duplicate/overlapping chunk inflation (`app/evaluation/metrics.py:23-49`, reproduced on V1 candidates):** Because `dcg` adds `1 / log2(rank + 2)` whenever `matched` is non-empty and `ideal_rel_pool = max(total_relevant, total_hits_in_list)`, two chunks covering the **same** evidence index both gain credit. Inspection of `qasper_ablation_v1_candidates.json` confirmed overlapping top-5 evidence hits in **`34/80`** queries for `A_minilm_dense_baseline` and **`42/80`** queries for `E_bgem3_hybrid_rerank`.
- **Provenance & missing indexing-coverage distinction (`app/domain/models.py:68-83`, `app/evaluation/runner.py:401-403`):** `DocumentChunk` does not store `source_block_ids`, preventing exact block-level QASPER provenance matching. Stage 1 reports also emitted `ks=(1, 3, 5, 10)` on `5`-item lists (`A` `precision@10 = 0.1725`, `E` `precision@10 = 0.2062`) and did not separate **evidence indexing coverage** from **retrieval coverage**.

### R03 — Inspected Evaluation Set Contamination & Fresh Held-Out Availability — **CONFIRMED**
- **Post-inspection code change (`app/generation/abstention.py:8-10`, `reports/benchmarks/manual_faithfulness_audit.md`):** Auditing `test.json` Stage 2 outputs (`cc8f495c`, `a926d71e`) motivated updating `AbstentionPolicy.is_llm_abstention()`. Thus `data/qasper/splits/test.json` (`34` papers / `100` Qs) must be preserved and labeled as the **Inspected Regression Set**, not an untouched held-out set.
- **Untouched pool verified:** `data/qasper/raw/qasper-test-v0.3.json` holds `416` papers total (`1,195` answerable, `79` unanswerable). Excluding `dev.json` (`31` papers) and `test.json` (`34` papers) leaves **`382` completely untouched papers** (`1,092` eligible answerable, `58` eligible unanswerable), sufficient to build an independent `100`-question `fresh_test.json` (`80/20`).

### R04 — Runtime Abstention Profile Gap (`app/core/config.py:62`, `app/services/chat_service.py`) — **CONFIRMED**
- `Settings.min_evidence_score` defaults to `None`, while V1 benchmarks calibrated distinct thresholds per retriever/score scale (`0.172316` MiniLM cosine vs `0.031098` RRF vs `0.000070` BGE reranker sigmoid). Runtime requests use only an uncalibrated non-empty guard unless manually configured, and no `AbstentionProfileRegistry` or compatibility validation exists to prevent applying an incompatible threshold across score distributions.

### R05 — Missing Citation Enforcement & Unbounded Context Approximations (`app/services/chat_service.py:201-228`, `app/generation/context_builder.py:30-105`) — **CONFIRMED**
- **Zero/invalid citations returned as `type="rag"` (`app/services/chat_service.py:201-228`):** `ChatService.chat()` computes `CitationValidator.validate(...)` and logs IDs into `RetrievalTrace`, but returns the unmodified `answer_text` with `type="rag"`, `abstained=False` even when `valid_ids=[]` or `invalid_ids=["C99"]`. No bounded repair call or enforcement fallback exists.
- **Context vs model input budget:** `ContextBuilder.build` only tracks block token count against `max_context_tokens=3000`; `ChatService` does not deduct system prompt, question, `resolved_query`, or `chat_history` overhead against a `max_model_input_tokens` cap (using `cl100k_base` approximation).

### R06 — Incomplete Index Fingerprinting & Reindex Consistency (`app/repositories/vector_store.py:22-33`, `document_registry.py:36-48`, `document_service.py:137-254`) — **CONFIRMED**
- **Missing config parameters in namespace (`app/repositories/vector_store.py:22-33`):** `collection_name_for(embedding_model, expected_dim, chunking_strategy)` omits `chunk_tokens`, `chunk_overlap`, `parser_backend`, `docling_enable_ocr`, `parser_fallback_to_pypdf`, `tokenizer`, and schema version. Switching `STRUCTURE_CHUNK_TOKENS` `512 -> 256` silently shares the existing Chroma collection, BM25 file, and SQLite dedup records.
- **Non-atomic reindex & partial failure risks (`app/services/document_service.py:137-254`):**
  1. `force_reindex=True` upserts new chunks without calling `delete_document` on Chroma or BM25, leaving stale `chunk_id`s searchable if chunk boundaries change.
  2. Empty parsed documents (`num_chunks=0`) still register cleanly rather than failing with `422 DOCUMENT_PARSING_ERROR`.
  3. There are no `pending`/`completed`/`failed` registry states, no per-document lock for concurrent duplicate uploads, and no compensating rollback if Chroma write succeeds and BM25 write fails.

### R07 — Vietnamese Dataset Validation Queue (`data/eval/qasper_vi_en.json`) — **CONFIRMED**
- All `35` questions carry `verification_status: "ai_authored_pending_human_review"`, with no automated integrity audit script (numbers, acronyms, negation polarity, QID/PID match) and no `reports/validation/vi_en_review_queue.md`.

### R08 — Language-Aware Retrieval Profiles — **P1 GAP CONFIRMED**
- No `retrieval_profile` abstraction or dev-split multi-config VI->EN study exists yet; runtime always runs `RETRIEVAL_MODE` (`hybrid`) + `RERANKER_ENABLED` (`true`) uniformly across English and Vietnamese queries despite historical evidence that BGE-M3 dense outperformed reranked hybrid on the 35-Q VI set.

### R09 — CI, Lockfile Portability & Request Bounds (`requirements.lock`, `.github/`, `app/schemas/request.py`) — **CONFIRMED**
- `.github/` directory is absent (no automated CI workflow).
- `requirements.lock:122-124` contains Windows-only `pywin32==312` and a local editable commit ref (`-e git+https://github.com/hanrytran12/RAGnarok@82a728d...`), preventing clean Linux CPU-only installation directly from that lockfile.
- `ChatRequest` (`app/schemas/request.py:8-17`) has no `max_length` constraints on `message`, `chat_history`, or `ChatTurn.content`.
- Local `ollama` binary is unavailable on this workstation (`CommandNotFound`), so live adapter verification uses Gemini `openai_compatible` while Ollama remains tested via `httpx.MockTransport`.

---

## 2. Historical Issues Re-Verified / Clarified (Non-Defects)

- **Fast suite & existing protections:** All `58` non-slow unit/integration tests pass cleanly (`BM25IndexRepository` locking, atomic temp saves, `CrossEncoderReranker` double-checked loading lock, mid-response `INSUFFICIENT_EVIDENCE:` detection, `</evidence>` escaping, corrupt `%PDF-` HTTP `422`, malformed non-dict LLM HTTP `502`) are confirmed intact from commit `e8f14a1`.

---

## 3. Hardening Sequence Triggered From This Audit

Proceeding strictly in Stage order: **Stage 2 (`R02` -> `R01` -> `R03`)** → **Stage 3 (`R04` -> `R05` -> `R06` -> `R09.5`)** → **Stage 4 (`R07` -> Dev Calibration -> `R08`)** → **Stage 5 (`R09.1–R09.3`)** → **Stage 6 (Freeze + Local V2 Benchmarks + Quota Hand-Back before ~300-call `fresh_test` QA)**.
