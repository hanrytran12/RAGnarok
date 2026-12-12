# PaperLens — Implementation & Evaluation Report

**Upgrade Scope:** F01–F13 (P0 Foundation, Scientific Document Intelligence, Multilingual Hybrid Retrieval, Cross-Encoder Re-ranking, Grounded Citations & Abstention, QASPER & Real-PDF Benchmarks, P1 Cross-Lingual VI -> EN & Query Rewriting, Tests & Documentation)  
**Target Branch:** `feat/scientific-rag-upgrade` (incremental upgrade from `main` `6de7356`)  
**Completion Date:** 2026-12-09  
**Hardware / Software Environment:** Windows 11, Python `3.11.9`, Intel Core i5-11400H (`12` threads, `15.71 GB` RAM), NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM, CUDA driver `13.3`), `torch==2.6.0+cu124`  
**Project Name Note:** Renamed from `RAGnarok` to `PaperLens` post-verification; preserved historical V1/audit reports retain the original name.

---

## A. Executive Summary

### 1. Initial Repository State

As documented in the baseline audit ([`docs/audit-report.md`](audit-report.md)), commit `6de7356` was a ~250-LOC FastAPI RAG prototype across 15 files containing several functional and reliability defects:

- **Inverted relevance filtering:** `VectorStoreRepository` called LangChain's Chroma `similarity_search_by_vector_with_relevance_scores`, returning higher-is-better similarity floats while `ChatService` labeled them `distance` and filtered with `if distance < thresold:` (`thresold=1.0`).
- **Unsafe PDF ingestion:** Raw `file.filename` joined directly onto `TEMP_DIR` (allowing path traversal and concurrent filename collisions), unbounded reads, missing `%PDF-` magic-byte checks, no SHA-256 deduplication, and missing document/chunk IDs.
- **Event-loop blocking & fragile imports:** Synchronous Ollama/embedding calls inside `async def` routes, broken internal FastAPI import (`fastapi.param_functions`), missing dependency manifest (`pyproject.toml`/`requirements.lock`) and zero tests.
- **Collection mixing:** Shared Chroma directory with no embedding model or dimension isolation when changing encoders.
- **Coarse parsing & ungrounded generation:** `PyPDFLoader` dropped multi-column reading order, section hierarchy, tables, and captions; answers returned raw text snippets with no citation identifiers or calibrated abstention.

### 2. Final Implemented Architecture

PaperLens was upgraded incrementally while preserving its Research Paper Assistant product identity and backward-compatible API routes (`GET /`, `POST /upload`, `POST /chat`, plus `GET /health`):

- **Core & Safety Layer (`app/core/`, `app/api/`, `app/repositories/document_registry.py`):** Typed `pydantic-settings` configuration (`Settings`), rotating structured logging, consistent JSON `PaperLensError` exception envelope, UUID-staged PDF upload guardrails (`25 MB` cap, `%PDF-` header validation, basename sanitization), SQLite SHA-256 deduplication registry, and `asyncio.to_thread` offloading.
- **Document Intelligence (`app/domain/`, `app/parsers/`, `app/chunking/`):** Parser-independent `ParsedDocument` / `DocumentSection` / `DocumentBlock` / `SourceLocation` domain schema; `DoclingParser` primary extraction (`docling_enable_ocr=false`) with automatic fallback to `PyPDFParser`; `StructureAwareTokenChunker` (`512` tokens, `64` overlap via `tiktoken`) and `RecursiveBaselineChunker`.
- **Hybrid Retrieval & Re-ranking (`app/retrieval/`, `app/repositories/`):** Native `chromadb` collections (`hnsw:space=cosine`) isolated per `(embedding_model, dimension, chunking_strategy)` with `EmbeddingMismatchError` enforcement; `BAAI/bge-m3` (`fp16` CUDA) and `all-MiniLM-L6-v2` providers; `scientific_tokenize` + `_NonNegativeBM25Okapi` persisted in JSON; Reciprocal Rank Fusion (`rrf_k=60`); direct PyTorch `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`, `fp16`, `torch.inference_mode()`).
- **Grounded Generation & P1 Extensions (`app/generation/`, `app/services/`):** Deduplicated token-budgeted `ContextBuilder`, untrusted-data prompt framing, `CitationValidator` (`valid_ids` vs `invalid_citation_ids`), dev-calibrated `AbstentionPolicy`, async `httpx` dual LLM client (`OpenAICompatibleLLMProvider` verified live on `gemini-3.5-flash-lite` + `OllamaLLMProvider`), optional VI -> EN `QueryTranslator`, and optional single-call `QueryRewriter`.
- **Evaluation Harness (`app/evaluation/`, `scripts/`, `reports/benchmarks/`):** Reproducible QASPER v0.3 paper-disjoint dev/test benchmark runner, substring/token-overlap evidence matcher, retrieval/QA/abstention metrics, and separate real-PDF end-to-end evaluator.

### 3. Major Improvements Measured

- **Structure-Aware Chunking (`StructureAwareTokenChunker` `512` vs Baseline `Recursive` `1000/200` on QASPER Dev):** Improved BGE-M3 dense `Recall@5` from `0.6253` to **`0.7610`** (`+0.1357`), `MRR@5` from `0.5472` to `0.6081`, and reduced unmatched gold evidence spans from `102/222` to `67/222`.
- **English Held-Out Retrieval (`E_bgem3_hybrid_rerank` vs `A_minilm_dense_baseline` on QASPER Test, `80` Answerable Qs):**
  - *Paper-Scoped:* `Recall@5` increased `0.6102 -> 0.7816` (`+28.1%` relative), `Hit@5` increased `0.8125 -> 0.9375`, `MRR@5` increased `0.5513 -> 0.7179`, and `nDCG@5` increased `0.4225 -> 0.5375`.
  - *Corpus-Wide (34 papers mixed):* `Recall@5` increased `0.3762 -> 0.6423` (`+70.7%` relative), `Hit@5` increased `0.6250 -> 0.8375`, `MRR@5` increased `0.3406 -> 0.5988`.
- **Grounded QA & Abstention (`E_bgem3_hybrid_rerank` vs `A` on `100` Test Qs w/ `gemini-3.5-flash-lite`):** `Citation ID Validity = 1.0000` (`0` hallucinated IDs, `0` failed API calls), `Abstention Accuracy` improved `0.6800 -> 0.8000`, `Unanswerable F1` improved `0.5152 -> 0.6154`, and false abstention rate dropped from `36.25%` to `20.00%`.
- **Cross-Lingual `VI -> EN` Retrieval (`35` VI Qs / `10` EN Papers):** `BAAI/bge-m3` dense jumped from `0.3284` (`MiniLM`) to **`0.8342` `Recall@5`** (`Hit@5 = 0.9714`); translated BM25 hybrid reached the highest `MRR@5` (**`0.7362`**).
- **Reliability & Tests:** Expanded from `0` tests to **`58` passing non-slow tests** (unit + FastAPI E2E across all 16 required categories) + **`2` passing real-model CUDA smoke tests** and `0` `ruff` violations.

### 4. Remaining Limitations

- Reranker adds `~1.11s` mean latency on RTX 3050 Laptop (`4 GB` VRAM); Docling cold startup is `~96.4s` and classified arXiv titles as section headers (`title=null`) on both test PDFs.
- Zero-shot `BAAI/bge-reranker-v2-m3` degraded `VI -> EN` recall when re-ranking translated-BM25 hybrid candidates with raw Vietnamese queries (`0.7666 -> 0.6953`, vs `0.8342` for BGE-M3 dense alone), and `F11` query rewriting degraded paper-scoped recall (`0.7269 -> 0.6496`, `+1448.5 ms`), so `ENABLE_QUERY_REWRITE` defaults to `false`.
- `data/eval/qasper_vi_en.json` is AI-authored (`ai_authored_pending_human_review`) and awaits native speaker validation; Ollama generation was verified only via mocked `httpx` unit tests because Ollama is not installed locally.

---

## B. Feature Completion Matrix (F01–F13)

Status vocabulary follows Section 10B: `VERIFIED`, `IMPLEMENTED_NOT_VERIFIED`, `PARTIAL`, `BLOCKED`, `NOT_RUN`, `DEFERRED`.

| Feature | Status | Implementation Summary | Relevant Source Files | Tests Executed | Actual Verification Evidence | Remaining Limitations |
|---|---|---|---|---|---|---|
| **F01** Audit & Foundation | `VERIFIED` | Audited `6de7356`; added `pyproject.toml`, `requirements.lock`, `Settings`, structured logging, `PaperLensError` handlers, safe UUID upload validation (`%PDF-`, size limit, traversal strip), SQLite SHA-256 dedup, `asyncio.to_thread` offloading. | `pyproject.toml`, `requirements.lock`, `.env.example`, `app/core/{config,logging,exceptions}.py`, `app/repositories/document_registry.py`, `app/services/document_service.py`, `app/api/endpoints/{upload,health}.py`, `docs/audit-report.md` | `test_config_and_exceptions.py` (3/3), `test_upload_safety_and_registry.py` (6/6), `test_api_e2e.py` (1/1) | 10 unit + API E2E tests pass; rejects `../../evil.pdf`, bad magic bytes (`400`), corrupt `%PDF-` (`422`), oversized files (`413`), removes temp files on error. | SQLite registry + Chroma are single-process local files; multi-worker deployment would require shared DB/locking. |
| **F02** Baseline & QASPER Dataset | `VERIFIED` | Fixed inverted similarity/distance bug; integrated direct QASPER v0.3 loader (`CC BY 4.0`) with deterministic paper-disjoint dev/test sampling, substring + token-overlap matcher, and Stage 1–2 runner. | `app/evaluation/{qasper,matching,metrics,runner}.py`, `scripts/prepare_qasper.py`, `configs/benchmarks/baseline_a.json` | `test_evaluation_metrics_and_qasper.py` (3/3), `test_benchmark_runner.py` (2/2) | `prepare_qasper.py` verified `dev=31` papers/`75` Qs, `test=34` papers/`100` Qs, `0` paper overlap; structured-text vs real-PDF E2E separated. | Structured QASPER JSON text avoids OCR/layout noise present in scanned PDFs. |
| **F03** Scientific PDF Parsing | `VERIFIED` | Normalized `ParsedDocument` / `DocumentSection` / `DocumentBlock` / `SourceLocation` models; `DoclingParser` (`docling_enable_ocr=false`) layout, tables (Markdown), captions, pages + fallback `PyPDFParser` (`422` on corrupt PDFs) recording warnings. | `app/domain/models.py`, `app/parsers/{base,docling_parser,pypdf_parser,factory}.py`, `app/utils/pdf_parser.py` | `test_parsers.py` (5/5), live `scripts/run_pdf_e2e.py`, live FastAPI `/upload` on `vaswani2017_attention.pdf` | Real E2E parsed `lewis2020_rag.pdf` (152 blocks, 35 sections, 7 tables, 11 captions) & `vaswani2017_attention.pdf` (129 blocks, 27 sections, 4 tables, 9 captions). | Docling cold model load takes `~96s`; classified arXiv PDF titles as `section_header`, leaving `title=null`. |
| **F04** Structure-Aware Chunking | `VERIFIED` | `ChunkerFactory`, `RecursiveBaselineChunker` (`1000/200`), and `StructureAwareTokenChunker` (`tiktoken`, section-coherent `512` or `256` tokens, deterministic SHA-256 `chunk_id`, full provenance metadata). | `app/chunking/{base,recursive_chunker,structure_chunker,factory}.py` | `test_chunking.py` (5/5) + QASPER Dev chunking study | Unit tests verify boundary/metadata/ID determinism; QASPER Dev confirmed `structure_512` (`0.7610` R@5) > `structure_256` (`0.6938`) > `recursive_1000_200` (`0.6253`). | Single oversized multi-sentence tables inside one block split by tokens, which can divide wide Markdown tables. |
| **F05** Multilingual Embeddings | `VERIFIED` | `SentenceTransformerEmbeddingProvider` supporting `BAAI/bge-m3` (`1024d`, `fp16`), `all-MiniLM-L6-v2` (`384d`), thread-safe lazy init, L2 normalization, explicit `.unload()`, native `chromadb` `hnsw:space=cosine` (`1 - distance`) & `collection_name_for` isolation. | `app/retrieval/embeddings.py`, `app/repositories/vector_store.py`, `app/services/embedding_service.py` | `test_embeddings_and_vector_store.py` (4/4), `test_real_models_smoke.py` (slow CUDA pass) | Collection isolation + `EmbeddingMismatchError` verified; real `MiniLM` (384d) + `BGE-M3` (1024d, `1225.1 MB` VRAM) passed on RTX 3050 CUDA. | `BAAI/bge-m3` requires `~1.23 GB` VRAM in `fp16` (`intfloat/multilingual-e5-small` remains the lighter CPU fallback option). |
| **F06** BM25 & Hybrid Retrieval | `VERIFIED` | `scientific_tokenize`, `_NonNegativeBM25Okapi` (Lucene IDF floor safe for 0/1-chunk scopes), `RLock`-guarded atomic JSON index persistence, `DenseRetriever`, `SparseBM25Retriever`, `HybridRRFRetriever`, weighted `reciprocal_rank_fusion(rrf_k=60)`. | `app/retrieval/{tokenizer,retrievers}.py`, `app/repositories/bm25_store.py` | `test_bm25_and_hybrid_rrf.py` (7/7), Stage 1 held-out ablation (`B`, `C`, `D`) | Verified 1-chunk safety, concurrent write/search thread safety, persistence round-trip, raw score/rank preservation; BM25 P50=`2.27ms`, Hybrid RRF P50=`59.81ms` on QASPER Test. | Paper-scoped RRF compressed top-5 slightly below pure BGE-M3 dense (`0.7115` vs `0.7397`) before reranking due to equal fusion weights. |
| **F07** Cross-Encoder Re-ranking | `VERIFIED` | `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`) using explicit PyTorch `AutoTokenizer` + `AutoModelForSequenceClassification`, `attention_mask`, `.eval()`, `fp16`, `torch.inference_mode()`, thread-safe init, batched `sigmoid` scores, latency logging, and `NoOpReranker` bypass. | `app/retrieval/reranker.py`, `app/core/dependencies.py` | `test_reranker.py` (5/5), `test_real_models_smoke.py` (`slow`), Stage 1/2 `E_bgem3_hybrid_rerank` | Real CUDA inference raised paper-scoped R@5 to `0.7816` (`+0.0701` over `D`) and corpus-wide R@5 to `0.6423` (`+0.1426` over `D`) at `2264.2 MB` peak VRAM. | Mean reranking latency is `1112.46 ms` on RTX 3050 4 GB Laptop (`20` pairs x `512` tokens). |
| **F08** Grounding, Citations & Abstention | `VERIFIED` | `ContextBuilder` (dedup + tag escaping + `max_context_tokens=3000`), untrusted-data prompt framing (forwarding `resolved_query` & `chat_history`), `CitationValidator`, `AbstentionPolicy` (empty/calibrated guard + sentinel detection), async `httpx` dual LLM client (`OpenAICompatibleLLMProvider` + `OllamaLLMProvider`). | `app/generation/{context_builder,prompts,citation_validator,abstention}.py`, `app/services/{chat_service,llm_provider}.py`, `app/api/endpoints/chat.py` | `test_generation_and_chat.py` (10/10), Stage 2 `100`-Q QA runs, live EN/VI PDF `/chat` E2E | `gemini-3.5-flash-lite` achieved `1.0000` Citation ID validity (`0` invalid `[C#]`, `0` failed calls across 298 live Qs) and `0.8000` abstention acc / `0.6154` Unans F1 (`E`); live Vaswani EN/VI `/chat` passed. | `OllamaLLMProvider` verified only via async `httpx` mocks (Ollama not installed locally). |
| **F09** Evaluation & Ablation Study | `VERIFIED` | Two-stage QASPER benchmark (`A`–`E`, chunking study, paper-scoped & corpus-wide, latency P50/P95, VRAM, failure tracking), real arXiv PDF E2E, `18`-example manual faithfulness audit, and 6-category failure analysis. | `app/evaluation/runner.py`, `configs/benchmarks/*.json`, `scripts/{run_benchmark,run_pdf_e2e}.py`, `reports/benchmarks/{qasper_ablation_v1.*,pdf_e2e_report.*,manual_faithfulness_audit.md}` | `test_benchmark_runner.py` (2/2) + full Stage 1/2 & PDF E2E runs | All JSON/MD reports generated from real inference; `15/18` manual audit fully supported/abstained; `1/18` (`a8675869`) proves valid ID != entailment. | Historical Stage 1 JSON recorded residual prior-stage VRAM on `C_bm25_sparse` (reset ordering fixed in `runner.py` post-review). |
| **F10** Cross-Lingual VI -> EN QA *(P1)* | `PARTIAL` | `detect_vietnamese`, `QueryTranslator` (single-call EN keyword translation for BM25 preserving `original_query`/`translated_query`), `HybridRRFRetriever.retrieve_with_queries`, 35-question `qasper_vi_en.json`, real EN/VI Vaswani PDF E2E. | `app/retrieval/query_translation.py`, `app/retrieval/retrievers.py`, `data/eval/qasper_vi_en.json`, `scripts/run_crosslingual_benchmark.py`, `reports/benchmarks/crosslingual_vi_en.*` | `test_query_translation.py` (4/4), live `run_crosslingual_benchmark.py --with-translation`, live VI Vaswani PDF `/chat` | `BGE-M3` dense jumped from `0.3284` (MiniLM) to `0.8342` R@5; translated BM25 hybrid reached `0.7362` MRR@5; VI Vaswani query cited exact EN sections `[C1..C3]` in Vietnamese. | Marked `PARTIAL` because `qasper_vi_en.json` has `verification_status: "ai_authored_pending_human_review"` rather than human native review; zero-shot reranker lowered VI R@5 (`0.6953`). |
| **F11** Query Rewriting *(P1)* | `VERIFIED` | Optional single-call `QueryRewriter` preserving technical terms and traces, zero calls when disabled, safe fallback on LLM errors, delta benchmark vs un-rewritten baseline on 15 conversational Qs. | `app/generation/query_rewriter.py`, `app/services/chat_service.py`, `scripts/run_query_rewrite_benchmark.py`, `reports/benchmarks/query_rewrite_delta.*` | `test_query_rewriter.py` (3/3), live `run_query_rewrite_benchmark.py --limit 15` | Confirmed 1-call cap & trace fidelity in unit tests; live eval honestly recorded `-0.0773` R@5 (`0.7269 -> 0.6496`) and `+1448.5 ms` latency, justifying `ENABLE_QUERY_REWRITE=false` default. | Disabled by default; useful mainly when multi-paper conversational history creates ambiguous coreference. |
| **F12** Testing & Reliability | `VERIFIED` | Unit + integration suite covering all 16 required test categories with mocked LLM/parsers for fast runs and `@pytest.mark.slow` marker isolating real-model CUDA smoke tests. | `tests/conftest.py`, `tests/unit/*.py` (12 files), `tests/integration/{test_api_e2e,test_real_models_smoke}.py` | `pytest -m "not slow" -v`, `pytest ... -m slow -v`, `ruff check app/ scripts/ tests/` | `58/58` fast unit + API E2E tests pass; `2/2` real CUDA smoke tests pass; `ruff` reports `All checks passed!`. | Fast suite mocks Ollama/Gemini HTTP transport; live Ollama container/daemon test was skipped locally. |
| **F13** Documentation & Reproducibility | `VERIFIED` | Rewrote 15-section `README.md` (with Mermaid flowchart, pinned versions, verified live PDF `/upload` + `/chat` example, honest tables & limits), authored `implementation-report.md` and code-linked `engineering-notes.md`. | `README.md`, `docs/implementation-report.md`, `docs/engineering-notes.md`, `docs/audit-report.md` | Cross-checked all metrics/paths against `reports/benchmarks/` and `requirements.lock`; verified zero banned hype terms | All 15 README sections, Sections A–F completion reports, and exact reproducible CLI commands present and grounded in real outputs. | Requires external Gemini API key or local Ollama setup for end-to-end answer generation reproduction. |

---

## C. Benchmark Results

### 1. Environment, Dataset & Protocol

- **Dataset:** `allenai/qasper` v`0.3.0` (`CC BY 4.0`), deterministic seed `42`, split strictly at paper level (`0` shared papers):
  - **Development:** `31` papers, `75` questions (`60` answerable, `15` unanswerable).
  - **Held-out Test:** `34` papers, `100` questions (`80` answerable, `20` unanswerable, `463` annotated evidence spans).
- **Methodology Distinction:** QASPER tables below evaluate retrieval and QA over structured paper JSON sections/captions (`title`, `abstract`, `sections`, `captions`). End-to-end PDF parsing is evaluated separately on downloaded arXiv PDFs (`lewis2020_rag.pdf`, `vaswani2017_attention.pdf`).
- **Evidence Matching:** Chunk–evidence alignment (`app/evaluation/matching.py`) combines normalized substring containment (`min_substring_chars=40`) and token-overlap recall (`token_recall_threshold=0.60`) so `256`/`512`-token structural chunks can be fairly matched against sentence-level gold evidence annotations.

### 2. Development Chunking Study (`BAAI/bge-m3` Dense, Paper-Scoped, 60 Answerable Qs)

| Strategy | Chunks | Index Size (MiB) | Index Time (s) | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Unmatched Gold Ev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recursive_1000_200` | 1751 | 15.73 | 23.82 | 0.6253 | 0.2767 | 0.8000 | 0.5472 | 0.4115 | 102 / 222 |
| `structure_256` | 1122 | 16.88 | 29.45 | 0.6938 | 0.3233 | 0.8667 | 0.6014 | 0.4712 | 88 / 222 |
| **`structure_512`** | **751** | **11.88** | 37.24 | **0.7610** | **0.3933** | **0.9000** | **0.6081** | **0.5151** | **67 / 222** |

### 3. Held-Out Test Retrieval Ablation (`structure_512` Constant, `top_k = 5`, `795` Chunks Across 34 Papers)

**Paper-Scoped Primary Slice (`document_id == paper_id`, `80` Answerable Qs / `100` Latency Queries):**

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Cold 1st Query (ms) | Warm P50 (ms) | Warm P95 (ms) | Rerank Mean (ms) | Load Time (ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.6102 | 0.3450 | 0.8125 | 0.5513 | 0.4225 | 180.10 | 37.14 | 51.42 | 0.00 | 2031.6 | 168.6 |
| `B_bgem3_dense` | 0.7397 | 0.4100 | 0.9000 | **0.7304** | 0.5281 | 89.55 | 106.86 | 258.72 | 0.00 | 12680.1 | 1225.1 |
| `C_bm25_sparse` *(CPU)* | 0.6900 | 0.3800 | 0.8625 | 0.5485 | 0.4533 | **2.70** | **2.27** | **4.29** | 0.00 | 0.0 | 1091.2* |
| `D_bgem3_hybrid_rrf` | 0.7115 | 0.3900 | 0.8875 | 0.7246 | 0.5128 | 45.46 | 59.81 | 115.25 | 0.00 | 11147.0 | 1093.0 |
| **`E_bgem3_hybrid_rerank`** | **0.7816** | **0.4125** | **0.9375** | 0.7179 | **0.5375** | 1352.82 | 1383.45 | 1768.19 | 1112.46 | 24016.3† | 2264.2 |

*\*Telemetry artifact: `runner.py` called `torch.cuda.reset_peak_memory_stats()` prior to releasing the previous stage's CUDA tensor allocations, so CPU-only `C_bm25_sparse` inherited residual allocator stats (`1091.2 MB`). †Combined embedder (`11147.0 ms`) + reranker (`12869.3 ms`).*

**Corpus-Wide Secondary Slice (All `34` Held-Out Papers Mixed Together):**

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Warm P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.3762 | 0.2600 | 0.6250 | 0.3406 | 0.2769 | 28.52 |
| `B_bgem3_dense` | 0.4881 | 0.2975 | 0.7250 | 0.4600 | 0.3396 | — |
| `C_bm25_sparse` | 0.4347 | 0.2675 | 0.6875 | 0.3931 | 0.3046 | — |
| `D_bgem3_hybrid_rrf` | 0.4997 | 0.2925 | 0.7500 | 0.4279 | 0.3348 | — |
| **`E_bgem3_hybrid_rerank`** | **0.6423** | **0.3575** | **0.8375** | **0.5988** | **0.4493** | — |

### 4. Stage 2 Grounded QA & Manual Faithfulness Audit (`gemini-3.5-flash-lite`, `100` Test Qs)

| Config | Dev Threshold | Attempted Reqs | Failed Reqs | Token F1 *(ans)* | ROUGE-L *(ans)* | Cit ID Valid | Abstain Acc | Unans Prec / Rec / F1 | False Abstain Rate | Gen P50 / P95 (ms) | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | `0.172316` | 99 | 0 | 0.1661 | 0.1401 | 1.0000 | 0.6800 | 0.3696 / 0.8500 / 0.5152 | 0.3625 | 2634.9 / 9177.5 | 148,430 |
| `D_bgem3_hybrid_rrf` | `0.031098` | 99 | 0 | 0.1715 | 0.1526 | 1.0000 | 0.7400 | 0.4211 / 0.8000 / 0.5517 | 0.2750 | 2162.2 / 10136.9 | 189,388 |
| **`E_bgem3_hybrid_rerank`** | `0.000070` | **100** | **0** | **0.1749** | **0.1539** | **1.0000** | **0.8000** | **0.5000 / 0.8000 / 0.6154** | **0.2000** | **1724.5 / 10148.2** | 194,084 |

- **Scoring Note:** Preserves all 298 live `gemini-3.5-flash-lite` text responses verbatim and deterministically re-applies the post-review `AbstentionPolicy.is_llm_abstention()` sentinel matcher (`INSUFFICIENT_EVIDENCE:` anywhere at a word/line boundary, accurately capturing multi-paragraph self-abstentions such as `cc8f495c` and `a926d71e`).
- **Manual Support Inspection (`n = 18` outputs on `E`, [`reports/benchmarks/manual_faithfulness_audit.md`](../reports/benchmarks/manual_faithfulness_audit.md)):**
  - `15 / 18` (**`83.3%`**) fully supported grounded answers or accurate unanswerable abstentions (`11` supported answers + `4` correct abstentions including mid-response sentinels `cc8f495c` and `a926d71e`).
  - `2 / 18` (`11.1%`) retrieval-limited false abstentions (`2b32cf05`, `b9686a16`).
  - `1 / 18` (`5.6%`) valid `[C1]` citation ID paired with flawed reasoning (`a8675869`: misread En-De/De-En as answering "other than German-English").
- **Failure Taxonomy:** All 6 required failure types (exact-term miss vs BM25 hit `acac0606`, semantic miss vs dense hit `4dc41801`, RRF rank miss fixed by reranker corpus-wide, multi-section spread `52868394`, abstention edge cases `027814f3`/`a8675869`/`cc8f495c`/`a926d71e`, and VI -> EN reranker mismatch) are documented with concrete QIDs in [`reports/benchmarks/manual_faithfulness_audit.md`](../reports/benchmarks/manual_faithfulness_audit.md).

### 5. Real Scientific PDF E2E & Live API Verification (`reports/benchmarks/pdf_e2e_report.json`)

| Paper | PyPDF Blocks | PyPDF (ms) | Docling Parser | Docling Blocks | Sections | Tables | Captions | Chunks (`512`) | Docling (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `lewis2020_rag.pdf` | 19 | 933.9 | `docling` | 152 | 35 | 7 | 11 | 69 | 96412.9 *(cold)* |
| `vaswani2017_attention.pdf` | 15 | 1200.8 | `docling` | 129 | 27 | 4 | 9 | 52 | 22591.4 *(warmed)* |

- **Live FastAPI Verification (`POST /upload` + `POST /chat` on `vaswani2017_attention.pdf`):**
  - Upload (`Docling` + `StructureAware 512` + `BGE-M3` + `BM25`) created `52` chunks (`doc_bdfaa68d8984f0dc`).
  - English Q (`Scaled Dot-Product Attention`): `top_score=0.9771`, `retrieval_ms=62.8`, `rerank_ms=798.44`, `generation_ms=2604.28`, citations `[C1]` (`3.2.1`, p. 4) & `[C2]` (`3.2.2`, pp. 4–5), `invalid_citation_ids=[]`.
  - Vietnamese Q (`Encoder/Decoder N=6, d_model=512`): `top_score=0.9404`, `retrieval_ms=36.24`, `rerank_ms=734.5`, `generation_ms=1520.77`, fluent Vietnamese answer citing `[C1]` (`3.1`, p. 3), `[C2]` (`3.3`, p. 5), `[C3]` (`6.3`, pp. 9–10).

### 6. Cross-Lingual `VI -> EN` (`35` AI-Authored Questions / `10` Papers) & Query Rewriting (`F11`)

| Config (`VI -> EN`) | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `VI_A_minilm_dense` | 0.3284 | 0.2571 | 0.6571 | 0.4038 | 0.2860 | 15.91 |
| `VI_C_bm25_raw_vi` | 0.2866 | 0.1543 | 0.4000 | 0.2714 | 0.1979 | 1.67 |
| **`VI_B_bgem3_dense`** | **0.8342** | **0.4629** | **0.9714** | 0.7033 | **0.5336** | 51.51 |
| `VI_D_bgem3_hybrid_raw_bm25` | 0.8146 | 0.4514 | **0.9714** | 0.6876 | 0.5156 | 45.29 |
| `VI_D_translated_bm25_hybrid` | 0.7666 | 0.4171 | 0.9429 | **0.7362** | 0.5183 | 54.32 |
| `VI_E_bgem3_hybrid_rerank` *(honest negative)* | 0.6953 | 0.3943 | 0.9143 | 0.6419 | 0.4655 | 612.10 |

| Mode (`F11` `n=15` Follow-Ups) | Recall@5 | MRR@5 | nDCG@5 | Mean Latency (ms) | Token Usage (Prompt / Comp) |
|---|---:|---:|---:|---:|---:|
| **Baseline (No Rewrite)** | **0.7269** | **0.7244** | **0.4840** | 0.0 | 0 / 0 |
| Single-Call Query Rewrite | 0.6496 | 0.5689 | 0.4216 | +1448.5 | 1896 / 1303 |

---

## D. Technical Decisions

1. **Embedding Model Selection (`all-MiniLM-L6-v2` vs `BAAI/bge-m3` `fp16`):**
   - `all-MiniLM-L6-v2` (`384d`, `~168.6 MB` VRAM) was preserved strictly as the reproducible baseline (`collection_name_for` prevents dimension collisions). `BAAI/bge-m3` (`1024d`, `~1.23 GB` in `fp16` on CUDA) was selected as primary dense encoder because it natively supports >100 languages including Vietnamese and English up to `8192` tokens, lifting EN paper-scoped `Recall@5` by `+0.1295` and `VI -> EN` `Recall@5` by `+0.5058` (`0.3284 -> 0.8342`).
2. **Why Hybrid Retrieval Was Introduced (and Empirical Nuance):**
   - Pure dense encoders smooth over exact identifiers (e.g., model acronyms, dataset names, numerical criteria like `acac0606`), whereas pure BM25 fails on paraphrase queries (`4dc41801`). Interestingly, on **paper-scoped** English QASPER, un-reranked unweighted RRF (`D = 0.7115` R@5) trailed pure BGE-M3 dense (`B = 0.7397`) because noisy raw BM25 ranks diluted top-5 precision. However, on **corpus-wide** retrieval `D` beat both `B` and `C` (`0.4997` vs `0.4881`/`0.4347`), and supplying diverse 20+20 candidates from `D` enabled `E` + cross-encoder reranking to achieve the highest overall accuracy in both paper-scoped (`0.7816`) and corpus-wide (`0.6423`) regimes.
3. **How Reciprocal Rank Fusion Works (`app/retrieval/retrievers.py`):**
   - `reciprocal_rank_fusion` merges dense and sparse rankings solely by rank position ($\sum w_i / (rrf\_k + r_i)$ with `rrf_k=60`) keyed on deterministic `chunk_id` rather than adding unbounded BM25 TF-IDF scores directly to bounded `[0, 1]` cosine similarities. Ties break deterministically by `dense_score` and `chunk_id`.
4. **How Cross-Encoder Re-ranking Works (`app/retrieval/reranker.py`) & VI -> EN Negative Delta:**
   - Unlike bi-encoders that compress query and chunk separately, `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`) tokenizes `(query, chunk_text)` jointly up to `512` tokens, passes `input_ids` and `attention_mask` through `AutoModelForSequenceClassification` in `eval()` + `torch.inference_mode()` (`fp16`), and maps scalar logits via `torch.sigmoid`.
   - On **EN -> EN**, this boosts `Recall@5` (`0.7115 -> 0.7816` paper-scoped, `0.4997 -> 0.6423` corpus-wide). On **`VI -> EN`**, re-ranking the translated-BM25 hybrid candidates (`VI_D_translated_bm25_hybrid = 0.7666` R@5) using `bge-reranker-v2-m3` with raw Vietnamese queries degraded `Recall@5` to `0.6953` (`0.8342` for `BGE-M3` dense alone) because zero-shot cross-lingual `(VI query, EN passage)` scoring in the reranker underperformed bi-encoder BGE-M3 representations. This confirms re-ranking must remain independently toggleable per workload (`RERANKER_ENABLED` / `enable_rerank`).
5. **How Structure-Aware Chunking Affects Retrieval (`app/chunking/structure_chunker.py`):**
   - `RecursiveBaselineChunker` split sentences cleanly across headers/tables, creating `1,751` small dev fragments where multi-sentence proofs or captions lost their section context (`102/222` unmatched spans). `StructureAwareTokenChunker` (`512` tokens, `64` overlap) coalesces blocks within matching `section_path` metadata, halving index count (`751`), reducing unmatched spans to `67/222`, and lifting `Recall@5` by `+0.1357` over baseline.
6. **How Citations Are Validated (`app/generation/citation_validator.py`):**
   - `CitationValidator` extracts `[C#]` groups via regex and partitions IDs into `valid_ids` (resolving each to source paper, section path, page span, `chunk_id`, and `evidence_text`) versus `invalid_citation_ids`. As proven by `a8675869` in our manual audit (`100%` valid citation IDs overall vs `5.6%` flawed-inference edge case), structural ID validity ensures non-fabricated provenance keys, while factual entailment requires explicit reasoning checks or human audit.
7. **How Insufficient Evidence Is Handled (`app/generation/abstention.py`):**
   - Combines a pre-generation guard (`not retrieved` or optional dev-calibrated `top_score < min_evidence_score`) with post-generation sentinel detection (`INSUFFICIENT_EVIDENCE:` anywhere at a word/line boundary).
   - *Key Calibration Insight:* Calibrated thresholds depend heavily on score geometry: `BGE-M3` cosine (`0.4087`) and `BGE-Reranker` sigmoid (`0.00007`) behave differently from compressed RRF scores (`[0.016, 0.0328]`, where `thresh=0.031098` caused `27.50%` false abstentions on `D`). Keeping `MIN_EVIDENCE_SCORE=None` by default lets the grounded prompt decide abstention dynamically unless a fixed threshold is tuned specifically for the active retriever+reranker stack.
8. **Accuracy, Latency, VRAM & Token Cost Trade-offs:**
   - **BM25 (`C`):** `2.27 ms` P50, `0 MB` GPU VRAM, `0.6900` R@5.
   - **BGE-M3 Dense (`B`):** `106.86 ms` P50, `~1.23 GB` VRAM, `0.7397` EN R@5 / **`0.8342`** VI R@5.
   - **Hybrid + Rerank (`E`):** `1383.45 ms` P50, `~2.26 GB` VRAM, highest EN R@5 (`0.7816` scoped / `0.6423` corpus-wide) and best Stage 2 Abstention Acc (`0.8000`).
   - **Query Rewriting (`F11`):** Added `1448.5 ms` latency and `3,199` tokens across `15` queries while reducing recall (`-0.0773` R@5) because expanding short questions with full paper titles caused lexical dilution over whole papers — kept `ENABLE_QUERY_REWRITE=false` by default.

---

## E. Known Issues and Future Improvements

### Known Issues
1. **Historical Stage 1 VRAM Telemetry (`app/evaluation/runner.py`):** During the recorded Stage 1 run, `reset_peak_memory_stats()` ran prior to unloading the previous CUDA embedder, causing CPU-only `C_bm25_sparse` to log residual `1091.2 MB` peak VRAM in `qasper_ablation_v1.json` *(reset ordering fixed in `runner.py` for future runs)*.
2. **Docling Title Classification (`app/parsers/docling_parser.py`):** Born-digital arXiv PDFs (`lewis2020_rag.pdf`, `vaswani2017_attention.pdf`) yielded `title=None` because `docling-layout-heron` labeled paper titles as `section_header` rather than `title`.
3. **Windows Chroma mmap Handle Lock:** On Windows, `chromadb`'s HNSW index (`data_level0.bin`) holds an open file lock for the lifetime of the Python process (`PermissionError WinError 32` when unlinking temporary dirs before process exit).
4. **Untested Live Local Components:** `OllamaLLMProvider` is tested via mocked `httpx` unit tests (`Ollama` is not installed locally), and `data/eval/qasper_vi_en.json` remains `ai_authored_pending_human_review`.
5. **Deferred Review Minors:** `force_reindex=True` does not purge old chunks for a document if `structure_chunk_tokens` changed within the same model collection; JSON stage reports still include `@10` metric keys computed on `top_k=5` lists (`Markdown` tables display `@5`); P1 benchmark scripts log fallback success rather than an LLM failure count array; legacy `IntentService` remains wired into `ChatService` constructor; `_sanitize_pdf_filename` permits `".pdf"` and `_legacy_settings` initializes at config module import time.

### Future Improvements
- Human native-speaker audit of `qasper_vi_en.json` and automatic reranker bypass (`enable_rerank=false`) when Vietnamese cross-lingual queries run over English corpora.
- Heuristic extraction of first-page prominent title block when Docling emits `title=None`, plus `parent-child` hierarchical chunk expansion (`256 -> 1024` parent window) for multi-section QASPER queries.
- Explicitly out-of-scope roadmap items deferred cleanly from this upgrade: web reader UI, multimodal/VLM figure parsing, GraphRAG/knowledge graphs, agentic multi-step search loops, LoRA fine-tuning, and Kubernetes/vLLM production orchestration.

---

## F. Interview Preparation

Detailed explanations connecting transformer inference, PyTorch optimization, embeddings, BM25, RRF, bi-encoders vs. cross-encoders, chunking, RAG grounding, and evaluation metrics directly to PaperLens source modules are maintained separately in:

- [`docs/engineering-notes.md`](engineering-notes.md)

---

## G. Validation & Hardening Sprint V2 Addendum (`R01–R10`)

Following the initial `F01–F13` implementation, an independent validation and hardening sprint addressed evaluation denominator bugs, corpus-wide identity leakage, post-inspection test-set contamination, runtime abstention profile mismatches, missing citation enforcement, and index configuration collisions (detailed completely in [`docs/validation-hardening-report.md`](validation-hardening-report.md) and [`reports/validation/validation_summary.md`](../reports/validation/validation_summary.md)):

- **Evaluation Rigor (`R01–R03`):** Added `compute_strict_qa_metrics` (9 `OUTCOME_CATEGORIES`, strict zero-credit for abstentions/failures/missing citations), document-aware block-provenance matching (`match_chunk_to_evidence` + novelty-gain `ndcg@k <= 1.0`), and sampled a fresh zero-overlap held-out split (`data/qasper/splits/fresh_test.json`, `36` papers / `100` Qs = `80/20`, seed `2026`), frozen at commit `9d20019` (`reports/validation/benchmark_freeze_manifest.json`). Preserved V1 `reports/benchmarks/*_v1.*` untouched while publishing V2 benchmarks.
- **Runtime Hardening (`R04–R06`, `R08`):** Added dev-calibrated `AbstentionProfileRegistry` (`configs/abstention_profiles.json` using `min_false_abstention` `FAR <= 0.05`), bounded 1-attempt citation repair + fail-closed enforcement in `ChatService`, 15-field SHA-256 `IndexConfigFingerprint` isolating Chroma collections + SQLite `pending`/`completed`/`failed` state tracking + stale-chunk purging + rollback in `DocumentService`, and deterministic language routing profiles (`app/retrieval/profiles.py`, validating `vietnamese_en` = BGE-M3 dense at `0.9233` dev `Recall@5`).
- **Fresh Held-Out V2 Results (`fresh_test.json`):** `E_bgem3_hybrid_rerank` reached `0.6728` corpus-wide `Recall@5` (vs `0.4250` MiniLM); live `gemini-3.5-flash-lite` strict QA achieved `0.2318` / `0.2279` Strict F1 (`D` / `E` vs `0.1803` `A`), `0.8800` abstention accuracy (`0.7500` Unans F1), `12.50%` false abstention rate (`25.00%` on `A`), and `1.0000` citation ID validity and coverage (`0` failed requests).
- **CI, Verification & Honest Pending Status (`R07`, `R09`):** Expanded tests to **`77` fast tests + `2` slow CUDA smoke tests**; added CPU [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) (verified locally in clean CPU venv [`reports/validation/clean_env_check.json`](../reports/validation/clean_env_check.json); remote CI execution `IMPLEMENTED_NOT_VERIFIED`); passed live runtime + cold restart smoke ([`reports/validation/live_runtime_smoke.json`](../reports/validation/live_runtime_smoke.json)); generated audit queue [`reports/validation/vi_en_review_queue.md`](../reports/validation/vi_en_review_queue.md) keeping **`F10 = PARTIAL`** until native human review completes.
