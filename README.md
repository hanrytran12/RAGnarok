# PaperLens — Evidence-Grounded Scientific Research Paper Assistant

PaperLens is an evidence-grounded Retrieval-Augmented Generation (RAG) Research Paper Assistant designed for reading, understanding, and querying English scientific research papers in PDF format, with support for both **English and Vietnamese questions**, section-and-page traceable citations (`[C1]`, `[C2]`, ...), and calibrated insufficient-evidence abstention.

This repository is an incremental, tested upgrade over the original ~250-LOC FastAPI RAG prototype (`6de7356`), preserving the Research Paper Assistant identity and FastAPI API surface while fixing critical retrieval/safety defects and introducing scientific PDF parsing, structure-aware chunking, multilingual dense + sparse hybrid retrieval, cross-encoder re-ranking, and reproducible QASPER benchmarking.

---

## 1. Project Overview

Academic papers combine multi-column layouts, nested section hierarchies, tables, figure captions, equations, and domain-specific terminology (model names, dataset identifiers, acronyms, and numerical metrics). A naive prototype using `PyPDFLoader`, fixed character splits, English-only 384d embeddings (`all-MiniLM-L6-v2`), and unvalidated generation struggles with cross-lingual Vietnamese queries, loses structural provenance, and risks fabricating unsupported claims.

PaperLens upgrades that pipeline incrementally without introducing multi-agent loops or unnecessary microservice infrastructure:

- **Scientific Document Intelligence:** `DoclingParser` primary structural extraction with graceful `PyPDFParser` fallback into a parser-independent `ParsedDocument` domain model, followed by `StructureAwareTokenChunker` (`512` tokens, `64` token overlap).
- **Multilingual Hybrid Retrieval & Re-ranking:** Isolated `BAAI/bge-m3` (`1024d`, `fp16`) cosine collections in ChromaDB fused with scientific-tokenized BM25 via Reciprocal Rank Fusion (RRF, `k=60`), re-ranked by PyTorch `BAAI/bge-reranker-v2-m3` (`fp16`, `torch.inference_mode()`).
- **Grounded Generation & Traceable Citations:** Deduplicated context assembly within a configurable token budget, untrusted-data prompt framing, structured citation resolution (`[C#]` -> `document_id`, `section_path`, `page_start`–`page_end`, `chunk_id`, `evidence_text`), and dev-calibrated abstention (`INSUFFICIENT_EVIDENCE:`).
- **Dual LLM Backend:** Async `httpx` client supporting both OpenAI-compatible endpoints (verified with Google Gemini `gemini-3.5-flash-lite`) and local Ollama instances (`qwen3:8b`).

---

## 2. Research Paper Assistant Use Cases

PaperLens is built specifically for students, researchers, and engineers reading scientific PDFs:

- **Understanding Methodology & Architecture:** Ask targeted questions about model formulations, attention scaling, loss functions, or training setups with exact section and page citations.
- **Cross-Lingual Paper Comprehension (Vietnamese -> English):** Ask technical questions in Vietnamese against uploaded English PDFs using multilingual dense embeddings (`BAAI/bge-m3`) and optional BM25 English query translation.
- **Extracting Findings, Benchmarks & Datasets:** Retrieve tables, experimental metrics, and dataset construction details preserved by Docling layout analysis and structure-aware chunking.
- **Identifying Limitations & Unanswered Questions:** Receive explicit `INSUFFICIENT_EVIDENCE` abstentions rather than fabricated claims when a paper does not specify requested details (e.g., missing hyperparameters or out-of-scope languages).

---

## 3. Architecture

```mermaid
flowchart TD
    U["Client PDF Upload (POST /upload)"] --> VAL["Upload Guardrails: Filename Sanitize + %PDF- Magic Bytes + Size Cap"]
    VAL --> DEDUP["SHA-256 Registry Check (SQLite)"]
    DEDUP -->|New Document| PARSE["PDF Parser: Docling Primary / PyPDF Fallback"]
    PARSE --> MODEL["Normalized ParsedDocument (Sections, Blocks, Pages)"]
    MODEL --> CHUNK["Structure-Aware Token Chunker (512 tok / 64 overlap)"]
    CHUNK --> EMB["Embedding Provider (BAAI/bge-m3 fp16 / MiniLM Baseline)"]
    CHUNK --> BM25I["BM25 Index Builder (Scientific Tokenizer)"]
    EMB --> CHROMA["ChromaDB Cosine Collection (Isolated by Model+Dim+Chunking)"]
    BM25I --> BM25F["Persisted JSON BM25 Index"]

    Q["User Query EN/VI (POST /chat)"] --> OPT["Optional P1: Single-Call Query Rewrite / VI->EN BM25 Translation"]
    OPT --> RET["Hybrid RRF Retriever (Dense k=20 + Sparse k=20, rrf_k=60)"]
    CHROMA --> RET
    BM25F --> RET
    RET --> RERANK["Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3 fp16 / PyTorch)"]
    RERANK --> ABST["Abstention Policy (Empty / Dev-Calibrated Threshold Check)"]
    ABST -->|Below Threshold| NOEV["Structured Abstention Response (type=insufficient_evidence)"]
    ABST -->|Sufficient Evidence| CTX["Context Builder (Deduplicate + Token Budget + [C1..Ck])"]
    CTX --> LLM["Async Dual LLM Provider (Gemini OpenAI-Compatible / Ollama)"]
    LLM --> CVAL["Citation Validator (Valid IDs vs Hallucinated IDs)"]
    CVAL --> RESP["Structured ChatResponse (Answer + Resolved Citations + RetrievalTrace)"]
```

### Repository Layout

- `app/api/endpoints/` — FastAPI routes (`/upload`, `/chat`, `/health` exposing active `index_fingerprint`)
- `app/core/` — `Settings` (`pydantic-settings`), 15-field `IndexConfigFingerprint`, structured logging, standard exception handlers, lazy DI wiring
- `app/domain/` — Typed domain models (`ParsedDocument`, `DocumentChunk` w/ `source_block_ids`, `RetrievedChunk`, `Citation`, `RetrievalTrace`, `ChatResponse`)
- `app/parsers/` — `DoclingParser`, `PyPDFParser`, `ParserFactory` (+ legacy compatibility wrapper in `app/utils/pdf_parser.py`)
- `app/chunking/` — `StructureAwareTokenChunker`, `RecursiveBaselineChunker`, `ChunkerFactory`
- `app/retrieval/` — `SentenceTransformerEmbeddingProvider`, `scientific_tokenize`, `DenseRetriever`, `SparseBM25Retriever`, `HybridRRFRetriever`, PyTorch `CrossEncoderReranker`, `QueryTranslator`, deterministic language `profiles.py`
- `app/repositories/` — Native ChromaDB `VectorStoreRepository` (fingerprint-isolated collections), locked `BM25IndexRepository`, SQLite `DocumentRegistry` (`pending`/`completed`/`failed` states)
- `app/generation/` — Budgeted `ContextBuilder`, untrusted-data prompt builder, `CitationValidator` + bounded 1-attempt citation repair, distribution-specific `AbstentionProfileRegistry`, `QueryRewriter`
- `app/evaluation/` — QASPER v0.3 loader/disjoint sampler, document-aware `matching.py`, strict 9-category/novelty-gain `metrics.py`, `vi_audit.py`, `BenchmarkRunner`
- `scripts/`, `configs/`, `.github/workflows/ci.yml` — Calibration/evaluation runners, calibrated `abstention_profiles.json`, and CPU CI workflow
- `reports/benchmarks/` & `reports/validation/` — Preserved V1 artifacts, frozen V2 benchmark JSON/Markdown reports, methodology delta summary, and pending human review queues

---

## 4. Core Features

| Feature ID | Capability | Status Summary |
|---|---|---|
| **F01** | Security, Config & Foundation | UUID temp uploads, path traversal stripping, `%PDF-` magic-byte check, size cap, SHA-256 SQLite dedup, non-blocking `asyncio.to_thread` |
| **F02** | Baseline & QASPER v0.3 Benchmark | Direct QASPER v0.3 downloader (`CC BY 4.0`), paper-disjoint `dev` (31 papers / 75 Qs) & `test` (34 papers / 100 Qs) splits |
| **F03** | Scientific PDF Parsing | `DoclingParser` layout/table/caption extraction (`docling_enable_ocr=false`) with automatic fallback to `PyPDFParser` |
| **F04** | Structure-Aware Chunking | `tiktoken` (`cl100k_base`) token-bounded section chunker preserving `section_path`, page span, and deterministic `chunk_id` |
| **F05** | Multilingual Embeddings | `BAAI/bge-m3` (`1024d`, `fp16`) alongside `all-MiniLM-L6-v2` (`384d` baseline) in dimension-isolated collections |
| **F06** | BM25 & Hybrid Retrieval | `scientific_tokenize` + `_NonNegativeBM25Okapi` (Lucene IDF floor) + Reciprocal Rank Fusion (`k=60`) |
| **F07** | Cross-Encoder Re-ranking | Direct PyTorch `AutoTokenizer` + `AutoModelForSequenceClassification` for `BAAI/bge-reranker-v2-m3` (`eval()`, `inference_mode()`) |
| **F08** | Grounding, Citations & Abstention | Context deduplication, `[C1..Ck]` ID validation, untrusted-evidence prompt framing, pre- and post-generation abstention |
| **F09** | Ablation & Error Analysis *(Hardened V2)* | Disjoint 3-split QASPER ablation (`dev` 31 / `regression` 34 / `fresh` 36 papers), document-aware R02 matching, novelty-gain `nDCG@5`, 9-category strict QA, PDF E2E V2 |
| **F10** | Cross-Lingual VI -> EN QA *(P1, `PARTIAL`)* | Verified `vietnamese_en` profile (`BGE-M3` dense: `0.9233` dev / `0.8342` test R@5), optional translated BM25, 35-Q dataset + audit queue (`PENDING_HUMAN_REVIEW`) |
| **F11** | Single-Call Query Rewriting *(P1)* | Optional context-aware rewrite with 1-call cap and trace logging (disabled by default based on negative paper-scoped empirical delta) |

---

## 5. Scientific Document Processing Pipeline

1. **Upload Validation & Deduplication (`app/services/document_service.py`):**
   - Strips directory paths from user-supplied filenames, enforces `.pdf` suffix, streams chunks into a UUID filename under `TEMP_DIR`, checks `%PDF-` magic bytes, enforces `MAX_UPLOAD_SIZE_MB`, computes SHA-256, and skips duplicate indexing per `(content_hash, collection_name)` unless `force_reindex=true`.
   - Guarantees temp file deletion in a `finally` block and offloads CPU/GPU ingestion via `asyncio.to_thread`.

2. **Parser Abstraction (`app/parsers/`):**
   - `DoclingParser` (`docling==2.157.0`) extracts multi-column reading order, section headers (`SectionHeaderItem`), paragraphs (`TextItem`), table grids exported to Markdown (`TableItem`), and figure captions (`List[PictureItem]/Caption`) into `ParsedDocument`, keeping `docling_enable_ocr=false` for born-digital PDFs. Any runtime error triggers a logged warning and transparent fallback to `PyPDFParser`.
   - Page numbers come strictly from parser provenance (`prov[0].page_no`); missing sections remain `[]` rather than being invented.

3. **Chunking (`app/chunking/`):**
   - **Baseline (`RecursiveBaselineChunker`):** `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`).
   - **Upgraded (`StructureAwareTokenChunker`):** Groups sequential blocks within the same `section_path` up to `STRUCTURE_CHUNK_TOKENS=512` with `STRUCTURE_CHUNK_OVERLAP_TOKENS=64` (`tiktoken` `cl100k_base`) without merging unrelated sections unless oversized single blocks require sentence/token splitting.
   - Each `DocumentChunk` stores `document_id`, deterministic `chunk_id`, `document_title`, `section_path`, `page_start`, `page_end`, `block_type`, `token_count`, `source_filename`, and `parser_type`.

---

## 6. Advanced Retrieval Pipeline

1. **Vector, Fingerprint & Consistency Guarantees (`app/core/index_fingerprint.py`, `app/repositories/`, `app/services/document_service.py`):**
   - Native `chromadb` persistent collections (`hnsw:space=cosine`, `cosine_similarity = 1.0 - distance`) are isolated by a deterministic 15-field SHA-256 `IndexConfigFingerprint` covering parser backend/version/OCR settings, chunking strategy/size/overlap/tokenizer, embedding model/dim/normalization, similarity metric, sparse tokenizer, and schema version (`v2.0`). Changing `512 -> 256` tokens cleanly isolates indexes without mixing chunks.
   - `DocumentService.process_and_index()` serializes concurrent uploads via per-`(content_hash, collection_name)` `asyncio.Lock`, tracks SQLite states (`pending` -> `completed` / `failed`), rejects 0-chunk parses with `422`, purges prior Chroma + BM25 chunks on `force_reindex=true`, and rolls back Chroma writes if BM25 persistence fails.
   - **Legacy Index Recovery / Rebuild:** Pre-fingerprint indexes on disk are never silently deleted; rebuild legacy collections cleanly by re-uploading documents with `?force_reindex=true` or configuring clean persistence directories.

2. **Sparse BM25 & Hybrid RRF (`app/retrieval/tokenizer.py`, `app/repositories/bm25_store.py`, `app/retrieval/retrievers.py`):**
   - `scientific_tokenize` preserves technical identifiers such as `bge-m3`, `1/sqrt(d_k)`, `lstm`, `squad-v2`, `rouge-l`, and uppercase acronyms before lowercasing.
   - `_NonNegativeBM25Okapi` applies a Lucene-style non-negative IDF floor ($\ln(1 + \dots)$) so single-chunk document-scoped corpora never collapse to `0` IDF scores.
   - `HybridRRFRetriever` retrieves top `dense_top_k=20` and `sparse_top_k=20` candidates (optionally scoped to `document_id`), computes RRF scores $\sum_{m} w_m / (k + r_m)$ (`rrf_k=60`), and preserves `dense_rank`, `dense_score`, `sparse_rank`, `sparse_score`, `rrf_score`, and `rrf_rank` for diagnostics.
   - **Language-Aware Retrieval Profiles (`app/retrieval/profiles.py`):** Supports `english_hybrid_rerank`, `multilingual_dense`, `vietnamese_en` (`BGE-M3` dense selected on dev VI evaluation), `fast_bm25`, `auto_language` (deterministic mixed VI/EN + fallback routing), and `custom`.

3. **PyTorch Cross-Encoder Re-ranking (`app/retrieval/reranker.py`):**
   - `CrossEncoderReranker` loads `BAAI/bge-reranker-v2-m3` via `AutoTokenizer` + `AutoModelForSequenceClassification` in `model.eval()` with `fp16` on CUDA and `torch.inference_mode()`.
   - Constructs `(query, chunk_text)` pairs truncated to `reranker_max_length=512`, batches forward passes with explicit `attention_mask`, maps scalar logits through `torch.sigmoid(...)`, re-orders candidates to `final_top_k=5`, and records `rerank_ms`. Bypassing via `RERANKER_ENABLED=false` (or `vietnamese_en` / `multilingual_dense` profiles) uses `NoOpReranker`.

---

## 7. Citation Enforcement, Abstention Profiles & Data Privacy

- **Two-Level Token Budgeting & Context Construction (`app/generation/context_builder.py`):** `compute_available_evidence_budget()` deducts system prompt, query, conversation history, and safety margin tokens from `max_model_input_tokens=6000` (capped by `max_context_tokens=3000`); `ContextBuilder.build()` accounts explicitly for `<evidence ...>` headers, metadata, XML escaping, and separators using `tiktoken` (`cl100k_base` approximation).
- **Grounded Prompt & Privacy Boundary (`app/generation/prompts.py`, R09.5):**
  - *Local vs. External Data Transmission:* PDF parsing (`Docling`/`PyPDF`), chunking, `BGE-M3` embeddings, ChromaDB/BM25/SQLite indexing, and `BAAI/bge-reranker-v2-m3` re-ranking all execute **100% locally**. When `LLM_PROVIDER=openai_compatible` (e.g., Gemini), user questions and retrieved `<evidence>` excerpts are transmitted over HTTPS to the configured LLM API; set `LLM_PROVIDER=ollama` for fully local inference.
  - Instructs the LLM to treat `<evidence>` as untrusted data (defense-in-depth prompt-injection framing — **not** an absolute security guarantee), cite inline `[C#]`, distinguish observations from interpretation, and emit `INSUFFICIENT_EVIDENCE:` when support is missing.
- **Citation Validation & Bounded Repair (`app/generation/citation_validator.py`, `app/services/chat_service.py`):**
  - Classifies responses as `validly_cited`, `missing_citation`, `invalid_citation`, `explicit_abstention`, or `empty_response`. Missing or hallucinated citation outputs trigger at most **one bounded repair attempt** (`enable_citation_repair=true`, `max_citation_repair_attempts=1`) restricted to the same retrieved evidence; persistent invalid responses fail closed cleanly as `type="insufficient_evidence"`. Referential `[C#]` ID validity verifies provenance resolution, not full factual entailment.
- **Calibrated Runtime Abstention Profiles (`app/generation/abstention_profiles.py`, `configs/abstention_profiles.json`):**
  - Resolves compatible thresholds strictly matching active embedding model, chunk config, retrieval mode, and reranker state (`min_false_abstention` calibrated on QASPER `dev.json` with `FAR <= 0.05`: e.g., `0.0073` for `BGE-M3` Hybrid+Rerank vs. `0.0313` for RRF vs. `0.4473` for `BGE-M3` Dense), warning and refusing to silently apply incompatible cross-distribution thresholds.

---

## 8. Technology Stack

Core dependencies verified in [`requirements.lock`](requirements.lock) and [`pyproject.toml`](pyproject.toml):

| Layer | Package / Model | Exact Tested Version / ID |
|---|---|---|
| Runtime & API | Python, `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `httpx` | Python `3.11.9`, `fastapi==0.166.0`, `uvicorn==0.56.0`, `pydantic==2.14.4`, `httpx==0.29.0` |
| Deep Learning | `torch`, `torchvision`, `transformers`, `sentence-transformers` | `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `transformers==5.27.0`, `sentence-transformers==6.3.0` |
| PDF Parsing | `docling`, `pypdf` | `docling==2.157.0`, `pypdf==7.3.1` |
| Chunking & Tokens | `tiktoken`, `langchain-text-splitters` | `tiktoken==0.14.0`, `langchain-text-splitters==1.2.0` |
| Indexing & Retrieval | `chromadb`, `rank-bm25`, `numpy`, `scikit-learn` | `chromadb==1.5.9`, `rank-bm25==0.2.2`, `numpy==2.4.6` |
| Retrieval Models | Baseline dense, Multilingual dense, Multilingual reranker | `all-MiniLM-L6-v2` (384d), `BAAI/bge-m3` (1024d), `BAAI/bge-reranker-v2-m3` |
| LLM Integration | OpenAI-compatible API / Local Ollama | Verified with `gemini-3.5-flash-lite`; Ollama adapter targets `qwen3:8b` |
| Testing & Lint | `pytest`, `pytest-asyncio`, `ruff`, CI | `pytest==9.2.0` (`77` fast + `2` CUDA smoke), `ruff==0.17.6`, [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

### Tested Hardware & Environment Scope

- **GPU Workstation (Windows 11):** Intel Core i5-11400H (`~16 GB` RAM), NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM), Python `3.11.9`, `torch==2.6.0+cu124`. `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` peak at **`2264.3 MB`** VRAM in `fp16` (`batch_size=8`, `reranker_max_length=512`).
- **Clean CPU-Only Installation Verified:** Tested in an isolated fresh venv (`torch==2.15.0+cpu`, `pip install -e ".[dev]"`, `ruff` + `77` fast tests + `GET /health` `200 OK` recorded in `reports/validation/clean_env_check.json`).

---

## 9. Installation

### 1. Cross-Platform CPU-Only Installation (Recommended for Dev / CI / CPU Hosts)

Install CPU PyTorch **first** so transitive dependencies do not pull heavyweight CUDA wheels:

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 2. NVIDIA CUDA GPU + Docling Installation (Important Wheel-Order Note)

Installing `docling` or `pyproject.toml` dependencies before pinning PyTorch CUDA wheels can replace CUDA-enabled PyTorch with a CPU wheel. Install CUDA `torch` + `torchvision` first, constrain them while adding `docling`, and then install the project:

```powershell
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
echo "torch==2.6.0+cu124`ntorchvision==0.21.0+cu124" > .torch_constraints.txt
pip install -c .torch_constraints.txt "docling==2.157.0"
pip install -e ".[dev]"
```

[`requirements.lock`](requirements.lock) records the pinned Windows x64 + CUDA 12.4 reference snapshot (`pywin32` gated on `sys_platform == "win32"`); use `pyproject.toml` for portable CPU/Linux installs.

### 3. Configure Environment

```powershell
Copy-Item .env.example .env
# Edit .env and add your GEMINI_API_KEY (or switch LLM_PROVIDER=ollama)
```

Start the FastAPI server:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

---

## 10. Configuration

All settings are validated centrally via `Settings` in [`app/core/config.py`](app/core/config.py) and documented in [`.env.example`](.env.example):

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PERSIST_DIR` / `BM25_PERSIST_DIR` | `chroma_db` / `bm25_index` | Local persistence paths for vector & sparse indexes |
| `TEMP_DIR` / `REGISTRY_DB_PATH` | `temp_uploads` / `data/registry.sqlite3` | Safe UUID upload staging & SQLite dedup registry |
| `HF_HOME` / `TORCH_HOME` | `.cache/hf` / `.cache/torch` | Local cache roots inside workspace (avoids filling `C:`) |
| `MAX_UPLOAD_SIZE_MB` | `25` | Hard PDF upload size limit |
| `PARSER_BACKEND` / `DOCLING_ENABLE_OCR` | `docling` / `false` | Primary PDF parser (`docling` or `pypdf`) & fallback toggle |
| `CHUNKING_STRATEGY` / `STRUCTURE_CHUNK_TOKENS` | `structure_aware` / `512` | `structure_aware` (`512` tok, `64` overlap) or `recursive` (`1000`/`200`) |
| `EMBEDDING_MODEL_NAME` / `EMBEDDING_USE_FP16` | `BAAI/bge-m3` / `true` | Active embedding model (`all-MiniLM-L6-v2` baseline, `BAAI/bge-m3`, etc.) |
| `RETRIEVAL_MODE` / `RETRIEVAL_PROFILE` | `hybrid` / `custom` | `hybrid`, `dense`, `sparse`; profiles `english_hybrid_rerank`, `multilingual_dense`, `vietnamese_en`, `fast_bm25`, `auto_language`, `custom` |
| `RRF_K` / `FINAL_TOP_K` | `60` / `5` | RRF smoothing constant & top-k (`DENSE_TOP_K=20`, `SPARSE_TOP_K=20`) |
| `ABSTENTION_PROFILES_PATH` / `ABSTENTION_PROFILE_ID` | `configs/abstention_profiles.json` / `None` | Dev-calibrated per-retriever score thresholds (`min_false_abstention` on `dev.json`; `None` auto-matches compatible profile) |
| `MIN_EVIDENCE_SCORE` | `None` (empty) | Optional explicit override floor; rejects silent cross-distribution profile reuse |
| `RERANKER_ENABLED` / `RERANKER_MODEL_NAME` | `true` / `BAAI/bge-reranker-v2-m3` | Enables PyTorch cross-encoder re-ranking (`max_length=512`, `batch_size=8`, `fp16=true`) |
| `LLM_PROVIDER` / `OPENAI_MODEL` | `openai_compatible` / `gemini-3.5-flash-lite` | `openai_compatible` (Gemini via `OPENAI_BASE_URL` + `GEMINI_API_KEY` — sends excerpts externally) or local `ollama` (`qwen3:8b`) |
| `MAX_CONTEXT_TOKENS` / `MAX_MODEL_INPUT_TOKENS` | `3000` / `6000` | Evidence cap & total prompt input budget (`cl100k_base` estimator) |
| `ENABLE_CITATION_REPAIR` / `MAX_CITATION_REPAIR_ATTEMPTS` | `true` / `1` | Bounded citation repair on missing/invalid `[C#]` before failing closed to `insufficient_evidence` |
| `ENABLE_QUERY_TRANSLATION` / `ENABLE_QUERY_REWRITE` | `false` / `false` | Optional P1 toggles for VI -> EN BM25 translation & single-call query rewriting |

---

## 11. API Usage

Endpoints preserved and extended with backward-compatible fields:

- `GET /` and `GET /health` — Service readiness, indexed doc count, active collection, and 15-field `index_fingerprint` (`HealthResponse`).
- `POST /upload` — Multipart PDF upload (`file`, optional `?force_reindex=true`), returning `UploadResponse`.
- `POST /chat` — JSON query (`message` <= 4000 chars, optional `document_id`, `top_k` `1..50`, `language`, `retrieval_profile`, `enable_rerank`, `enable_query_rewrite`, `chat_history` <= 20 turns), returning `ChatResponse`.

### Upload Example (`vaswani2017_attention.pdf`)

```bash
curl -X POST "http://127.0.0.1:8000/upload" \
  -F "file=@data/sample_pdfs/vaswani2017_attention.pdf"
```

Verified response from live FastAPI pipeline (`DoclingParser` + `StructureAwareTokenChunker` `512` + `BAAI/bge-m3` + `BM25`):

```json
{
  "message": "Upload successful",
  "filename": "vaswani2017_attention.pdf",
  "num_chunks": 52,
  "document_id": "doc_bdfaa68d8984f0dc",
  "content_hash": "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697",
  "duplicate": false,
  "parser_type": "docling",
  "warnings": []
}
```

### Document-Scoped Question Answering Examples (English & Vietnamese)

**English Request:**

```bash
curl -X POST "http://127.0.0.1:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "How is Scaled Dot-Product Attention computed and why is it scaled by 1/sqrt(d_k)?",
    "document_id": "doc_bdfaa68d8984f0dc",
    "top_k": 5
  }'
```

Verified live response (`BAAI/bge-m3` + BM25 RRF + `BAAI/bge-reranker-v2-m3` + `gemini-3.5-flash-lite`, `retrieval_ms=62.8`, `rerank_ms=798.44`, `generation_ms=2604.28`):

```json
{
  "answer": "**Grounded Answer:**\n\nScaled Dot-Product Attention is computed by taking queries and keys of dimension $d_k$ and values of dimension $d_v$ [C1]. The dot products of the query with all keys are computed, each is divided by $\\sqrt{d_k}$, and a softmax function is applied to obtain the weights on the values [C1]. When computed simultaneously for a set of queries, keys, and values packed into matrices $Q$, $K$, and $V$, the output matrix is calculated using the attention function [C1]. \n\nThe mechanism is scaled by $\\frac{1}{\\sqrt{d_k}}$ to counteract the effect of large values of $d_k$ [C1]. Empirically, additive attention outperforms unscaled dot-product attention for larger values of $d_k$ [C1]. It is suspected that for large values of $d_k$, the dot products grow large in magnitude (assuming components of $q$ and $k$ are independent random variables with mean 0 and variance 1, their dot product has a variance of $d_k$) [C1, C2]. This pushes the softmax function into regions with extremely small gradients, which the scaling factor helps to counteract [C1].",
  "type": "rag",
  "abstained": false,
  "citations": [
    {
      "citation_id": "C1",
      "section_path": ["3.2.1 Scaled Dot-Product Attention"],
      "page_start": 4,
      "page_end": 4,
      "chunk_id": "84e5ccab5f14e673c0a63399",
      "evidence_text": "We call our particular attention \"Scaled Dot-Product Attention\" (Figure 2)..."
    },
    {
      "citation_id": "C2",
      "section_path": ["3.2.2 Multi-Head Attention"],
      "page_start": 4,
      "page_end": 5,
      "chunk_id": "dfe99447d69f804b2f383d5a",
      "evidence_text": "Instead of performing a single attention function with dmodel-dimensional keys, values and queries..."
    }
  ],
  "retrieval_metadata": {
    "retrieval_mode": "hybrid",
    "reranker_enabled": true,
    "valid_citation_ids": ["C1", "C2"],
    "invalid_citation_ids": [],
    "top_score": 0.9771
  }
}
```

**Vietnamese Query Against the Same English Paper:**

```json
{
  "message": "Kiến trúc Transformer sử dụng bao nhiêu lớp encoder và decoder, và kích thước d_model bằng bao nhiêu?",
  "document_id": "doc_bdfaa68d8984f0dc",
  "top_k": 5
}
```

Verified live response (`top_score=0.9404`, `retrieval_ms=36.24`, `rerank_ms=734.5`, `generation_ms=1520.77`, `valid_citation_ids=["C1", "C3", "C2"]`, `invalid_citation_ids=[]`): returns an accurate Vietnamese answer citing `[C1]` (`3.1 Encoder and Decoder Stacks`, p. 3) for $N = 6$, `[C2]` (`3.3 Position-wise Feed-Forward Networks`, p. 5) for $d_{model} = 512$, and `[C3]` (`6.3 English Constituency Parsing`, pp. 9–10) for the 4-layer / $d_{model} = 1024$ exception.

---

## 12. Evaluation Methodology & Reproducibility

1. **Disjoint 3-Split QASPER v0.3 Partitioning (`CC BY 4.0`, `reports/validation/qasper_split_manifest.json`):**
   - **`dev.json` (`31` papers, `75` Qs: `60` ans / `15` unans, seed `42`):** Used for chunking experiments, `R04` abstention profile calibration, and `R08` VI dev evaluation (`data/eval/qasper_vi_en_dev.json`).
   - **`test.json` (`34` papers, `100` Qs: `80` ans / `20` unans, seed `42`):** Preserved historical `inspected_regression` split (since manual V1 inspection informed `AbstentionPolicy.is_llm_abstention()`).
   - **`fresh_test.json` (`36` papers, `100` Qs: `80` ans / `20` unans, seed `2026`):** Untouched `fresh_held_out` split verified `0` paper/question overlap and evaluated after freezing commit `9d20019` (`reports/validation/benchmark_freeze_manifest.json`).
2. **Document-Aware Matching & Strict 9-Category QA (`R01`/`R02`):**
   - `app/evaluation/matching.py` enforces `resolved_paper_id == expected_paper_id` prior to block-provenance / normalized substring (`>=40` chars) / token-recall (`>=0.60`) alignment; `compute_retrieval_metrics()` grants gain only on newly uncovered evidence spans so duplicate overlapping chunks cannot inflate `Recall@K` or `nDCG@K`.
   - `compute_strict_qa_metrics()` assigns every question to 9 outcomes and scores `0.0` in strict F1/ROUGE-L on false abstentions, missing/invalid citations, malformed outputs, and failed requests, reporting conditional metrics separately with exact denominators.
3. **Real Scientific PDF End-to-End Evaluation (`scripts/run_pdf_e2e_v2.py` & `scripts/run_live_runtime_smoke.py`):** Evaluated separately from QASPER structured JSON on arXiv PDFs (`2005.11401`, `1706.03762`) plus subprocess cold-restart recovery.

### Reproducible Commands

```powershell
# 1. Automated fast suite (77 unit + API E2E tests) and Ruff lint
.\.venv\Scripts\pytest.exe -m "not slow" -v
.\.venv\Scripts\ruff.exe check app/ scripts/ tests/

# 2. Slow CUDA smoke test (all-MiniLM-L6-v2, BAAI/bge-m3, BAAI/bge-reranker-v2-m3)
.\.venv\Scripts\pytest.exe tests/integration/test_real_models_smoke.py -m slow -v

# 3. Calibrate dev abstention profiles & audit VI dataset (0 LLM calls)
.\.venv\Scripts\python.exe scripts/calibrate_abstention_profiles.py
.\.venv\Scripts\python.exe scripts/audit_vi_dataset.py

# 4. Run V2 retrieval benchmarks (test.json + fresh_test.json), offline strict regression, PDF E2E V2
.\.venv\Scripts\python.exe scripts/run_benchmark_v2.py --stage1-only
.\.venv\Scripts\python.exe scripts/run_strict_regression_from_v1.py
.\.venv\Scripts\python.exe scripts/run_pdf_e2e_v2.py

# 5. Live Gemini API evaluations (rate-limited for free-tier RPM)
.\.venv\Scripts\python.exe scripts/run_live_runtime_smoke.py
.\.venv\Scripts\python.exe scripts/run_crosslingual_v2.py --request-delay 4.5
.\.venv\Scripts\python.exe scripts/run_strict_qa_v2.py --request-delay 4.5
```

---

## 13. Verified Benchmark Results (V2 Freeze `9d20019`)

Historical V1 reports (`reports/benchmarks/*_v1.*`, `crosslingual_vi_en.*`, `pdf_e2e_report.*`) remain preserved unmodified; methodology deltas are reconciled in [`reports/validation/validation_summary.md`](reports/validation/validation_summary.md). All V2 experiments use pretrained models and `gemini-3.5-flash-lite` on Windows 11 / RTX 3050 Laptop `4 GB` VRAM (`torch==2.6.0+cu124`).

### A. Fresh Held-Out Retrieval Ablation (`fresh_test.json`, `36` Papers / `80` Answerable Qs, R02 Rules)

**Paper-Scoped (`document_id == paper_id`, separating `H0` recursive baseline vs. constant `structure_512` `A–E`):**

| Config | Chunking | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Idx Cov | Warm P50 (ms) | Mean (ms) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | `recursive_1000_200` | `0.4628` | `0.2450` | `0.4838` | `0.3048` | `0.9944` | `16.5` | `17.0` | `168.6` |
| `A_minilm_dense_baseline` | `structure_512` | `0.6294` | `0.3050` | `0.5729` | `0.3852` | `0.9981` | `47.1` | `56.8` | `168.6` |
| `B_bgem3_dense` | `structure_512` | **`0.8016`** | **`0.3275`** | **`0.7496`** | **`0.4546`** | `0.9981` | `85.4` | `130.1` | `1220.3` |
| `C_bm25_sparse` *(CPU)* | `structure_512` | `0.6956` | `0.2675` | `0.5696` | `0.3451` | `0.9981` | **`1.7`** | **`1.9`** | `8.1` |
| `D_bgem3_hybrid_rrf` | `structure_512` | `0.7724` | `0.3075` | `0.6610` | `0.4081` | `0.9981` | `43.7` | `45.8` | `1093.1` |
| `E_bgem3_hybrid_rerank` | `structure_512` | `0.7960` | `0.3150` | `0.7131` | `0.4280` | `0.9981` | `1167.2` | `1182.0` | `2264.3` |

**Corpus-Wide (`36` Papers Mixed Together, R02 Cross-Paper Filtering Applied):**

| Config | Recall@5 | MRR@5 | nDCG@5 | Wrong-Paper Filtered | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | `0.2211` | `0.3025` | `0.1815` | `6` | `16.0` |
| `A_minilm_dense_baseline` | `0.4250` | `0.4369` | `0.2582` | `15` | `20.5` |
| `B_bgem3_dense` | `0.5829` | `0.4867` | `0.3030` | `29` | `60.7` |
| `C_bm25_sparse` | `0.4238` | `0.4252` | `0.2614` | `25` | `3.5` |
| `D_bgem3_hybrid_rrf` | `0.5286` | `0.4544` | `0.2860` | `15` | `45.3` |
| **`E_bgem3_hybrid_rerank`** | **`0.6728`** | **`0.5842`** | **`0.3394`** | `27` | `1275.8` |

*(Inspected `test.json` Stage 1 V2 results under identical R02 rules & dev chunking comparison are recorded in [`reports/benchmarks/qasper_ablation_v2.md`](reports/benchmarks/qasper_ablation_v2.md).)*

### B. Fresh Held-Out Live Strict QA (`fresh_test.json`, `100` Questions, `gemini-3.5-flash-lite`, [`strict_qa_v2.md`](reports/benchmarks/strict_qa_v2.md))

| Config | Calibrated Thresh | Strict F1 | Cond F1 (`N`) | Strict ROUGE-L | Ans Resp Rate | Abs Acc | Unans F1 | False Abst | False Ans Unans | Cit Valid / Cov / Validly Cited | Req Success (`Failed`) | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `A_minilm_dense_baseline` | `0.1723` | `0.1803` | `0.2404` (`60`) | `0.1481` | `0.7500` | `0.7800` | `0.6207` | `0.2500` | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `154,201` |
| `D_bgem3_hybrid_rrf` | `0.0313` | **`0.2318`** | **`0.2649`** (`70`) | **`0.1968`** | **`0.8750`** | **`0.8800`** | **`0.7500`** | **`0.1250`** | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `196,406` |
| `E_bgem3_hybrid_rerank` | `0.0073` | `0.2279` | `0.2605` (`70`) | `0.1950` | **`0.8750`** | **`0.8800`** | **`0.7500`** | **`0.1250`** | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `187,051` |

### C. Real PDF E2E V2 & Cross-Lingual `VI -> EN` V2

- **PDF E2E V2 ([`pdf_e2e_v2.md`](reports/benchmarks/pdf_e2e_v2.md)):** Using fingerprint `6f1eb0c77802...`, `lewis2020_rag.pdf` yielded `152` Docling blocks / `69` chunks (`0.99954` top rerank score) and `vaswani2017_attention.pdf` yielded `129` blocks / `52` chunks (`0.985043` top score), vs. `19` and `15` raw blocks with PyPDF. Live restart recovery smoke (`live_runtime_smoke.json`) `PASSED`.
- **Cross-Lingual `VI -> EN` V2 (`35` AI-authored Qs, `PENDING_HUMAN_REVIEW`, [`crosslingual_vi_en_v2.md`](reports/benchmarks/crosslingual_vi_en_v2.md)):** Paper-scoped `VI_B_bgem3_dense` achieved `0.8342` `Recall@5` (`0.4452` `nDCG@5`, `33.6 ms`) vs. `VI_A_minilm` (`0.3284`). Indexing all `34` test papers together filtered `120–157` cross-paper distractors, with `VI_E1_hybrid_rerank_raw_vi` reaching `0.3431` vs. `VI_B = 0.2514` and `VI_A = 0.0421`. On independent dev data (`vi_dev_profile_eval.md`), `1_bgem3_dense_raw_vi` hit `0.9233` paper-scoped `Recall@5` (`76.1 ms`).
- **Query Rewriting Delta (`F11`, [`query_rewrite_delta.md`](reports/benchmarks/query_rewrite_delta.md)):** Single-call rewriting dropped paper-scoped `Recall@5` (`0.7269 -> 0.6496`, `+1448.5 ms`), keeping `ENABLE_QUERY_REWRITE=false` by default.

---

## 14. Limitations & Verification Boundaries

- **Pending Human Reviews:** `data/eval/qasper_vi_en.json` (`35/35`, `F10 = PARTIAL`) and [`reports/validation/fuzzy_match_audit.md`](reports/validation/fuzzy_match_audit.md) (`40/40`) remain `PENDING_HUMAN_REVIEW`.
- **External / Remote Verification Boundaries:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) is YAML-validated and passed locally in a clean CPU venv (`clean_env_check.json`), but remote GitHub Actions execution is `IMPLEMENTED_NOT_VERIFIED`; local `OllamaLLMProvider` live daemon inference is `NOT_RUN` (tested via async `httpx` unit mocks).
- **Hardware & Domain Bounds:** Cross-encoder re-ranking adds `~1.0–1.2s` mean latency per query (`2264.3 MB` peak VRAM); dev-calibrated abstention profiles target QASPER academic CS articles and do not guarantee cross-domain calibration; Docling classifies arXiv PDF titles as section headers (`title=null`); Windows Chroma mmap locks hold `data_level0.bin` open until process exit; legacy pre-fingerprint indexes require `force_reindex=true` or clean index rebuild.

---

## 15. Future Roadmap

Deliberately excluded from the current upgrade scope and tracked for future engineering iterations:

1. **Human Native Review Completion:** Have bilingual researchers audit [`reports/validation/vi_en_review_queue.md`](reports/validation/vi_en_review_queue.md) via `--apply-decisions` and review [`reports/validation/fuzzy_match_audit.md`](reports/validation/fuzzy_match_audit.md).
2. **Multimodal & Vision-Language Table/Figure Understanding:** Dedicated VLM/LaTeX OCR pipelines for complex multi-panel figures and scanned equations.
3. **Parent–Child & Hierarchical Retrieval:** Retrieve concise 256-token child chunks and expand parent 512–1024-token sections into context for multi-section questions.
4. **Domain Fine-Tuning / Calibration:** Contrastive bi-encoder or cross-encoder adaptation (`LoRA` / `QLoRA`) for scientific `VI -> EN` pairs and temperature calibration for abstention confidence.
5. **Self-Hosted Serving & Reading UI:** Web UI for reading PDFs alongside highlighted bounding-box citations, plus optional `vLLM` serving for high-throughput self-hosted generation.

---

## Documentation Index

- [`docs/validation-hardening-report.md`](docs/validation-hardening-report.md) — Complete `R01–R10` completion matrix, test evidence, human review status, and merge-readiness assessment
- [`docs/portfolio-evidence.md`](docs/portfolio-evidence.md) — AI Engineer portfolio brief and evidence-backed CV bullet points
- [`docs/implementation-report.md`](docs/implementation-report.md) — Initial upgrade report (`F01–F13`) + Validation & Hardening V2 addendum
- [`docs/engineering-notes.md`](docs/engineering-notes.md) — Deep technical notes (`Sections 1–22`) linking IR/NLP/PyTorch theory directly to `app/` modules
- [`reports/validation/validation_summary.md`](reports/validation/validation_summary.md) — Reconciliation of V1 vs. V2 metrics and methodology changes
- [`docs/validation-audit.md`](docs/validation-audit.md) & [`docs/audit-report.md`](docs/audit-report.md) — Independent audit findings prior to V2 and V1 fixes
