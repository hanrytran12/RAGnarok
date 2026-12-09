# RAGnarok — Advanced Scientific RAG Upgrade Execution Plan (Native Inline Execution)

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` or `superpowers:subagent-driven-development` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `D:\Clone\RAGnarok` into an evidence-grounded Advanced Scientific RAG Research Paper Assistant (Docling/PyPDF + Structure-aware Chunking + BGE-M3 + BM25/RRF Hybrid + BGE-Reranker-v2-m3 + Grounded Citations/Abstention + QASPER Ablation Benchmark + Dual LLM Gemini/Ollama) with automated tests and portfolio documentation before December 15, 2026.

**Architecture:** Modular Python/PyTorch layered cleanly onto the existing FastAPI + DI structure; replaces `langchain_community.Chroma` and `SentenceTransformerEmbeddings` with native `chromadb` (isolated cosine collections), `rank-bm25` persisted indexes, and PyTorch `transformers` / `sentence-transformers` with explicit `fp16` VRAM management for the RTX 3050 4 GB GPU. Delivered across 5 independent milestones (**M1–M4 P0** first, **M5 P1** second).

**Tech Stack:** Python 3.11, FastAPI, Pydantic v2 & `pydantic-settings`, PyTorch CUDA (`cu124`/`cu126`), `transformers`, `sentence-transformers`, `docling` + `pypdf`, `chromadb`, `rank-bm25`, `tiktoken`, `httpx`, SQLite (stdlib), `pytest`, QASPER v0.3.

**Spec:** `docs/superpowers/specs/2026-12-09-ragnarok-scientific-rag-design.md`

## Global Constraints
- `.venv` at `D:\Clone\RAGnarok\.venv`; default `HF_HOME=D:\Clone\RAGnarok\.cache\hf`, `TORCH_HOME=D:\Clone\RAGnarok\.cache\torch` (gitignored, protecting C: free space).
- 4 GB VRAM budget: `fp16` on CUDA (`float32` on CPU), `batch_size=8`, `reranker_max_length=512`, `torch.inference_mode()`, explicit `.unload()` between benchmark stages.
- Backward-compatible API: preserve `POST /upload` (`message`, `filename`, `num_chunks`), `POST /chat` (`answer`, `sources`, `type`), and `GET /`.
- Never mix embeddings of different models/dimensions in the same Chroma collection; isolate via `collection_name_for(model_name, dim, chunking_strategy)`.
- Honest reporting: real model inference for benchmarks, never fabricate metrics or omit failed requests, separate structured-text QASPER evaluation from real PDF E2E evaluation.
- Preserve uncommitted user changes; never push, publish, or alter remote settings without explicit user authorization.
- Windows UTF-8 rule: pass `encoding="utf-8"` on all file I/O.

## Review Focus (5 Edge-Case Classes Pinned by Tests)
1. **Path traversal & fake PDFs**: `../../evil.pdf`, missing `%PDF-` magic bytes, 0-byte or oversized PDFs → HTTP `400`/`413` standard error JSON, no writes outside `TEMP_DIR`, no leaked temp files. *(Task 2)*
2. **Embedding dimension mismatch**: switching between 384d (`all-MiniLM-L6-v2`) and 1024d (`BAAI/bge-m3`) → isolated collections/BM25 files and `EmbeddingMismatchError` on mismatched vector writes. *(Task 6)*
3. **Empty / 1-chunk document-scoped corpus**: `SparseBM25Retriever` and `ChatService` handle 0 or 1 chunk gracefully without zero-IDF collapse, returning empty results and `abstained=True` (`type="insufficient_evidence"`). *(Task 7, Task 9)*
4. **Prompt injection in retrieved chunks & hallucinated citations**: untrusted-data framing in prompt + `CitationValidator` isolating invalid `[C99]` tags into `invalid_citation_ids`. *(Task 9)*
5. **LLM failures / HTTP 429 / malformed JSON in API & benchmarks**: retry with exponential backoff, raise `LLMProviderError` (HTTP 502), and count failures in `failed_requests` during benchmarks. *(Task 9, Task 11)*

---

## Task 0: Save Spec, Plan, and Initialize Workspace Ledger
- [ ] **Step 1:** Create branch `feat/scientific-rag-upgrade` from `main` and initialize `.superpowers/sdd/2026-12-09-ragnarok-scientific-rag-plan/progress.md`.
- [ ] **Step 2:** Write spec to `docs/superpowers/specs/2026-12-09-ragnarok-scientific-rag-design.md` and plan to `docs/superpowers/plans/2026-12-09-ragnarok-scientific-rag-plan.md`.
- [ ] **Step 3:** Commit: `git add docs/superpowers/ && git commit -m "docs: add scientific RAG design spec and implementation plan"`

---

## Milestone 1 — Audit, Foundation & QASPER Baseline (F01, F02)

### Task 1: Environment, `pyproject.toml`, Settings, Logging, Exceptions & Audit Report (F01)
**Files:** Create `pyproject.toml`, `.env.example`, `app/core/logging.py`, `app/core/exceptions.py`, `docs/audit-report.md`, `tests/unit/test_config_and_exceptions.py`; Modify `.gitignore`, `app/core/config.py`
**Interfaces:** Produces `Settings`, `get_settings()`, `configure_logging()`, `RAGnarokError` hierarchy, `register_exception_handlers(app)`
- [ ] **Step 1:** Create `.venv` on `D:`, write `pyproject.toml` and `.gitignore`, install PyTorch CUDA + core + dev dependencies, verify `torch.cuda.is_available()`, freeze `requirements.lock`.
- [ ] **Step 2:** Write failing unit tests in `tests/unit/test_config_and_exceptions.py`.
- [ ] **Step 3:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_config_and_exceptions.py -v` → FAIL.
- [ ] **Step 4:** Implement `app/core/config.py`, `app/core/logging.py`, `app/core/exceptions.py`, `.env.example`, and `docs/audit-report.md`.
- [ ] **Step 5:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_config_and_exceptions.py -v` → PASS.
- [ ] **Step 6:** Commit: `feat(core): add pyproject, typed settings, logging, exceptions, and audit report`

### Task 2: Domain Models, SQLite Document Registry & Safe Upload / Health Endpoints (F01)
**Files:** Create `app/domain/__init__.py`, `app/domain/models.py`, `app/repositories/document_registry.py`, `app/api/endpoints/health.py`, `tests/unit/test_upload_safety_and_registry.py`; Modify `app/schemas/{request,response}.py`, `app/api/endpoints/upload.py`, `app/services/document_service.py`, `app/main.py`
**Interfaces:** Consumes `Settings`, `RAGnarokError`; Produces `ParsedDocument`, `DocumentSection`, `DocumentBlock`, `SourceLocation`, `DocumentMetadata`, `DocumentChunk`, `RetrievedChunk`, `Citation`, `RetrievalTrace`, `ChatTurn`, `DocumentRegistry`
- [ ] **Step 1:** Write failing unit tests covering Review Focus #1, registry deduplication, temp cleanup, and `/health`.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_upload_safety_and_registry.py -v` → FAIL.
- [ ] **Step 3:** Implement `app/domain/models.py`, `app/repositories/document_registry.py`, `app/api/endpoints/health.py`, safe upload handling in `app/services/document_service.py` + `app/api/endpoints/upload.py`, schemas, and `app/main.py`.
- [ ] **Step 4:** Run unit test suite → PASS.
- [ ] **Step 5:** Commit: `feat(upload): add domain models, sqlite registry, safe PDF upload and health endpoint`

### Task 3: QASPER v0.3 Direct Loader, Evidence Matching & Evaluation Metrics (F02)
**Files:** Create `app/evaluation/__init__.py`, `app/evaluation/qasper.py`, `app/evaluation/matching.py`, `app/evaluation/metrics.py`, `scripts/prepare_qasper.py`, `configs/benchmarks/baseline_a.json`, `tests/unit/test_evaluation_metrics_and_qasper.py`
**Interfaces:** Consumes `ParsedDocument`, `DocumentChunk`, `RetrievedChunk`; Produces QASPER downloader/sampler, evidence matcher, retrieval/QA/abstention/latency metrics
- [ ] **Step 1:** Write failing unit tests for deterministic paper-level sampling, evidence matching, Recall/Precision/Hit/MRR/nDCG, and Answer F1 with `[C\d+]` stripping.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_evaluation_metrics_and_qasper.py -v` → FAIL.
- [ ] **Step 3:** Implement `app/evaluation/{qasper,matching,metrics}.py`, `scripts/prepare_qasper.py`, `configs/benchmarks/baseline_a.json`.
- [ ] **Step 4:** Run unit tests → PASS; run `.\.venv\Scripts\python.exe scripts/prepare_qasper.py` and verify disjoint `dev.json` / `test.json` paper IDs.
- [ ] **Step 5:** Commit: `feat(eval): add QASPER v0.3 loader, evidence matching, and retrieval metrics`

---

## Milestone 2 — Scientific Document Intelligence (F03, F04)

### Task 4: Scientific PDF Parsers (`PyPDFParser` + `DoclingParser` with Fallback) (F03)
**Files:** Create `app/parsers/{__init__,base,pypdf_parser,docling_parser,factory}.py`, `tests/unit/test_parsers.py`; Modify `app/utils/pdf_parser.py`
- [ ] **Step 1:** Write failing unit tests for `PyPDFParser`, `DoclingParser`, and fallback with warning.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_parsers.py -v` → FAIL.
- [ ] **Step 3:** Install `docling` into `.venv` (documenting any blocker if encountered without halting pipeline), implement parsers and factory, preserve `app/utils/pdf_parser.py` compatibility wrapper.
- [ ] **Step 4:** Run unit tests → PASS.
- [ ] **Step 5:** Commit: `feat(parsers): add normalized PyPDF and Docling scientific PDF parsers with fallback`

### Task 5: Configurable Chunking (`RecursiveCharacterChunker` + `StructureAwareTokenChunker`) (F04)
**Files:** Create `app/chunking/{__init__,base,recursive_chunker,structure_chunker,factory}.py`, `tests/unit/test_chunking.py`
- [ ] **Step 1:** Write failing unit tests for recursive bounds, section isolation, token windowing, and deterministic SHA-256 `chunk_id` + 10 metadata fields.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_chunking.py -v` → FAIL.
- [ ] **Step 3:** Implement chunkers and factory.
- [ ] **Step 4:** Run unit tests → PASS.
- [ ] **Step 5:** Commit: `feat(chunking): add recursive baseline and structure-aware token chunkers`

---

## Milestone 3 — Advanced Retrieval & Reranking Engine (F05, F06, F07)

### Task 6: Multilingual Embedding Provider & Isolated Native ChromaDB Store (F05)
**Files:** Create `app/retrieval/{__init__,embeddings}.py`, `tests/unit/test_embeddings_and_vector_store.py`; Modify `app/repositories/vector_store.py`, `app/services/embedding_service.py`
- [ ] **Step 1:** Write failing unit tests covering collection isolation, cosine similarity `1 - d`, dimension mismatch `EmbeddingMismatchError` (Review Focus #2), and `document_id` filtering.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_embeddings_and_vector_store.py -v` → FAIL.
- [ ] **Step 3:** Implement `SentenceTransformerEmbeddingProvider` (`fp16` on CUDA, `.unload()`), `collection_name_for`, native `VectorStoreRepository`, and `EmbeddingService` wrapper.
- [ ] **Step 4:** Run unit tests → PASS; verify real `all-MiniLM-L6-v2` and `BAAI/bge-m3` (`fp16`) GPU smoke check.
- [ ] **Step 5:** Commit: `feat(retrieval): add multilingual embedding provider and isolated cosine ChromaDB store`

### Task 7: Scientific Tokenizer, Persisted BM25 Index & Hybrid RRF Retriever (F06)
**Files:** Create `app/retrieval/{tokenizer,retrievers}.py`, `app/repositories/bm25_store.py`, `tests/unit/test_bm25_and_hybrid_rrf.py`
- [ ] **Step 1:** Write failing unit tests for scientific tokenization, 0/1-chunk document-scoped BM25 safety (Review Focus #3), RRF fusion & score/rank preservation, and dense/sparse/hybrid mode toggles.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_bm25_and_hybrid_rrf.py -v` → FAIL.
- [ ] **Step 3:** Implement tokenizer, persisted BM25 repository with non-negative IDF floor, and `DenseRetriever` / `SparseBM25Retriever` / `HybridRRFRetriever`.
- [ ] **Step 4:** Run unit tests → PASS.
- [ ] **Step 5:** Commit: `feat(retrieval): add scientific tokenizer, persisted BM25 index, and RRF hybrid retriever`

### Task 8: Cross-Encoder Re-ranking (`BAAI/bge-reranker-v2-m3`) (F07)
**Files:** Create `app/retrieval/reranker.py`, `tests/unit/test_reranker.py`
- [ ] **Step 1:** Write failing unit tests for candidate ordering, raw RRF rank preservation, batched `attention_mask` + `inference_mode()`, bypass, and empty candidate list.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_reranker.py -v` → FAIL.
- [ ] **Step 3:** Implement `CrossEncoderReranker` with PyTorch `AutoTokenizer` + `AutoModelForSequenceClassification` (`fp16`, `.eval()`, `.unload()`).
- [ ] **Step 4:** Run unit tests → PASS; verify real `BAAI/bge-reranker-v2-m3` (`fp16`) GPU smoke check.
- [ ] **Step 5:** Commit: `feat(retrieval): add PyTorch cross-encoder reranker with fp16 batched inference`

---

## Milestone 4 — Grounded QA, Full Benchmarks, Tests & Portfolio Docs (F08, F09, F12, F13)

### Task 9: ContextBuilder, Grounded Prompts, CitationValidator, Abstention, Dual LLM & Chat Pipeline (F08)
**Files:** Create `app/generation/{__init__,context_builder,prompts,citation_validator,abstention}.py`, `tests/unit/test_generation_and_chat.py`; Modify `app/services/{llm_provider,document_service,chat_service}.py`, `app/core/dependencies.py`, `app/api/endpoints/chat.py`, `app/schemas/{request,response}.py`
- [ ] **Step 1:** Write failing unit tests covering Review Focus #3, #4, #5 and backward-compatible chat API contract.
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe tests/unit/test_generation_and_chat.py -v` → FAIL.
- [ ] **Step 3:** Implement `app/generation/*`, async Dual `LLMProvider` (`openai_compatible` + `ollama`), updated `DocumentService`, `ChatService`, `dependencies.py`, and `/chat`.
- [ ] **Step 4:** Run unit tests → PASS.
- [ ] **Step 5:** Commit: `feat(generation): add context builder, citation validator, abstention, and dual LLM provider`

### Task 10: Complete 16-Category Unit Suite & FastAPI Integration Tests (F12)
**Files:** Create `tests/conftest.py`, `tests/integration/{test_api_e2e,test_real_models_smoke}.py` (+ any missing unit cases)
- [ ] **Step 1:** Add remaining unit assertions for all 16 F12 categories and integration tests (`TestClient` startup, PDF upload→retrieve→chat E2E, real model smoke test under `-m slow`).
- [ ] **Step 2:** Run `.\.venv\Scripts\pytest.exe -m "not slow" -v` → PASS; run `.\.venv\Scripts\pytest.exe tests/integration/test_real_models_smoke.py -m slow -v` → PASS.
- [ ] **Step 3:** Commit: `test: complete 16-category unit suite and FastAPI integration tests`

### Task 11: Full QASPER Ablation Study (A→E), Chunking Eval & Real PDF E2E Benchmark (F02, F04, F09)
**Files:** Create `app/evaluation/runner.py`, `configs/benchmarks/ablation_suite.json`, `scripts/{run_benchmark,run_pdf_e2e}.py`, `tests/unit/test_benchmark_runner.py`, `reports/benchmarks/*`
- [ ] **Step 1:** Write failing unit tests for runner `failed_requests` tracking (Review Focus #5) and two-stage serialization → RED → implement `runner.py` → GREEN.
- [ ] **Step 2:** Run Stage 1 on QASPER `dev` (Recursive vs Structure-256 vs Structure-512 + abstention calibration) and held-out `test` (Configs A, B, C, D, E paper-scoped + corpus-wide check).
- [ ] **Step 3:** Check `.env` / env for Gemini API key and run Stage 2 LLM QA evaluation on A, D, E (or pause/hand back if key is missing — never fake metrics).
- [ ] **Step 4:** Run `scripts/run_pdf_e2e.py` on 2–3 CC-BY arXiv PDFs (`PyPDFParser` vs `DoclingParser` + `/upload`→`/chat` resolution) and write `reports/benchmarks/manual_faithfulness_audit.md` + failure-case analysis.
- [ ] **Step 5:** Commit: `feat(eval): run QASPER ablation study A-E, chunking eval, and real PDF E2E benchmark`

### Task 12: Portfolio Documentation (`README.md`, `docs/implementation-report.md`, `docs/engineering-notes.md`) (F13 + Section 10)
**Files:** Modify `README.md`; Create `docs/{implementation-report,engineering-notes}.md`
- [ ] **Step 1:** Rewrite `README.md` with all 15 F13 sections, Mermaid diagram, pinned versions, hardware guide, working curl/Python examples, verified benchmark tables, and no unsupported marketing claims.
- [ ] **Step 2:** Write `docs/implementation-report.md` (Sections A–E + F01–F13 completion matrix) and `docs/engineering-notes.md` (Section F, 14 interview topics linked to `app/` code).
- [ ] **Step 3:** Run `.\.venv\Scripts\pytest.exe -m "not slow" -v` → PASS.
- [ ] **Step 4:** Commit: `docs: rewrite README and add implementation report and engineering notes`

---

## Milestone 5 — P1 Extensions (Run after M1–M4 VERIFIED)

### Task 13: Cross-lingual VI→EN QA & Optional BM25 Query Translation (F10)
**Files:** Create `app/retrieval/query_translation.py`, `data/eval/qasper_vi_en.json`, `scripts/run_crosslingual_benchmark.py`, `tests/unit/test_query_translation.py`; Modify `app/services/chat_service.py`, `docs/implementation-report.md`, `README.md`
- [ ] **Step 1:** TDD for `detect_vietnamese` and `QueryTranslator` (`original_query` / `translated_query` preservation).
- [ ] **Step 2:** Curate ~35 VI→EN aligned questions in `data/eval/qasper_vi_en.json` with explicit `verification_status`.
- [ ] **Step 3:** Run `scripts/run_crosslingual_benchmark.py` (MiniLM vs BGE-M3 Dense vs Hybrid vs Hybrid+Rerank + optional BM25 translation) and record results honestly.
- [ ] **Step 4:** Commit: `feat(crosslingual): add VI-EN query translation and cross-lingual benchmark`

### Task 14: Optional Single-Call LLM Query Rewriting & Delta Evaluation (F11)
**Files:** Create `app/generation/query_rewriter.py`, `scripts/run_query_rewrite_benchmark.py`, `tests/unit/test_query_rewriter.py`; Modify `app/services/chat_service.py`, `docs/implementation-report.md`, `README.md`
- [ ] **Step 1:** TDD for `QueryRewriter` (1-call limit, disabled = 0 calls, error fallback to original query).
- [ ] **Step 2:** Run `scripts/run_query_rewrite_benchmark.py` and document delta/latency/token cost honestly.
- [ ] **Step 3:** Run full non-slow test suite → PASS.
- [ ] **Step 4:** Commit: `feat(generation): add optional single-call query rewriting and evaluation`

---

## Final Whole-Branch Review & Completion Gate
1. Run `.\.venv\Scripts\pytest.exe -m "not slow" -v` (100% pass).
2. Dispatch fresh `research` reviewer on `git diff main..HEAD` using `superpowers:requesting-code-review/code-reviewer.md` + Design Spec + 5 Review Focus items.
3. Fix any Critical/Important findings in ONE TDD pass, ledger deferred minors, clean `.superpowers/sdd/2026-12-09-ragnarok-scientific-rag-plan/`, and deliver final report.
