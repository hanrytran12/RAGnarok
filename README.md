# PaperLens

**Evidence-Grounded Scientific Research Paper Assistant**

**PaperLens** is a local-first Retrieval-Augmented Generation (RAG) assistant built for students, researchers, and engineers reading English academic PDFs. It supports both **English and Vietnamese queries**, preserves section-and-page provenance across complex multi-column papers, enforces inline citations (`[C1]`, `[C2]`, ...) resolved to retrieved evidence chunks, and abstains explicitly (`INSUFFICIENT_EVIDENCE`) rather than fabricating unsupported claims.

[Overview](#overview) · [Key Capabilities](#key-capabilities) · [Architecture](#architecture) · [Quick Start](#quick-start) · [API Reference](#api-reference--examples) · [Benchmarks](#evaluation--benchmark-results) · [Configuration & Privacy](#configuration--privacy) · [Limitations](#limitations--roadmap)

---

## Overview

Scientific papers mix multi-column layouts, nested headings, tables, figure captions, equations, and exact identifiers (model names, dataset versions, hyperparameters, and metrics). Conventional character-split RAG pipelines with English-only embeddings often lose reading order, fail on cross-lingual Vietnamese queries, mix incompatible index configurations, or emit unverified citations.

PaperLens addresses these failure modes with a transparent, single-service FastAPI pipeline designed to stay lightweight enough for a **4 GB VRAM laptop GPU** (NVIDIA RTX 3050) while also running cleanly in **CPU-only** environments:

- Parses multi-column academic PDFs with structural layout awareness (`Docling` with automatic `PyPDF` fallback).
- Preserves section hierarchy and page numbers inside token-bounded chunks (`tiktoken` `cl100k_base`).
- Combines multilingual dense vectors (`BAAI/bge-m3`), scientific-tokenized BM25, Reciprocal Rank Fusion (RRF), and a PyTorch cross-encoder reranker (`BAAI/bge-reranker-v2-m3`).
- Validates every generated inline `[C#]` marker against retrieved evidence, performs at most one bounded citation repair call when needed, and applies retriever-specific abstention thresholds calibrated on QASPER development data.

---

## Key Capabilities

- **Scientific Document Intelligence & Structure-Aware Chunking:**
  - `DoclingParser` (`docling==2.157.0`, `do_ocr=false` for born-digital PDFs) extracts reading order, section headers, paragraphs, Markdown tables, and figure captions into a parser-agnostic `ParsedDocument` model, falling back transparently to `PyPDFParser` (`pypdf==7.3.1`) on failure without inventing missing section titles or pages.
  - `StructureAwareTokenChunker` groups blocks within matching `section_path` boundaries up to `512` tokens (`64`-token overlap) so unrelated sections are not merged unnecessarily, while keeping `RecursiveBaselineChunker` (`1000`/`200`) configurable for controlled comparison.
- **Deterministic Index Fingerprinting & Safe Ingestion:**
  - A 15-field SHA-256 `IndexConfigFingerprint` ([`app/core/index_fingerprint.py`](app/core/index_fingerprint.py)) hashes parser backend/version/OCR settings, chunking strategy/size/overlap/tokenizer, embedding model/dimension/normalization, similarity metric, sparse tokenizer, and schema version (`2.0`) to isolate incompatible ChromaDB collections automatically.
  - Upload endpoints sanitize client filenames, validate `.pdf` extension and `%PDF-` magic bytes, enforce a `25 MB` limit, stage files via UUID names cleaned up in `finally`, offload blocking work via `asyncio.to_thread`, serialize identical `(content_hash, collection_name)` uploads with per-document `asyncio.Lock`, purge obsolete chunks on `?force_reindex=true`, and roll back ChromaDB on BM25 persistence failure.
- **Multilingual Hybrid Retrieval & PyTorch Cross-Encoder Re-ranking:**
  - ChromaDB persistent cosine collections (`similarity = 1.0 - cosine_distance`) using `BAAI/bge-m3` (`1024d`, `fp16`) fuse via weighted RRF (`k=60`) with `scientific_tokenize` + Lucene-floored BM25 (`_NonNegativeBM25Okapi`, safe even on single-chunk scoped documents).
  - `CrossEncoderReranker` scores `(query, chunk)` pairs via explicit PyTorch `AutoTokenizer` + `AutoModelForSequenceClassification` (`BAAI/bge-reranker-v2-m3`, `model.eval()`, `fp16`, `torch.inference_mode()`), with optional language-aware routing profiles (`english_hybrid_rerank`, `vietnamese_en`, `multilingual_dense`, `fast_bm25`, `auto_language`, `custom`).
- **Evidence Grounding, Citation Enforcement & Calibrated Abstention:**
  - Two-level token budgeting ([`app/generation/context_builder.py`](app/generation/context_builder.py)) deducts system instructions, user query, history, separators, and XML escaping overhead before packing `<evidence id="C#">` blocks.
  - `CitationValidator` classifies outputs into `validly_cited`, `missing_citation`, `invalid_citation`, `explicit_abstention`, or `empty_response`. Missing or unresolved `[C#]` outputs trigger at most **one** bounded repair pass over the exact same retrieved evidence, failing closed to `type="insufficient_evidence"` if grounding still fails.
  - `AbstentionProfileRegistry` ([`configs/abstention_profiles.json`](configs/abstention_profiles.json)) binds dev-calibrated score thresholds to compatible retrieval distributions (`dense`, `rrf`, `bm25`, `reranker_sigmoid`) and refuses to silently apply thresholds across incompatible score scales.
- **Dual Async LLM Backend:**
  - Async `httpx` providers supporting OpenAI-compatible endpoints (live-verified with Google Gemini `gemini-3.5-flash-lite`) and local Ollama servers (`qwen3:8b`).

---

## Architecture

```mermaid
flowchart TD
    U["Client PDF Upload (POST /upload)"] --> VAL["Upload Guardrails: Sanitize Filename + %PDF- Check + Size Limit"]
    VAL --> LOCK["Per-Document Lock + SQLite SHA-256 Registry"]
    LOCK -->|New or Reindex| PARSE["PDF Parser: Docling Primary / PyPDF Fallback"]
    PARSE --> MODEL["Normalized ParsedDocument (Sections, Blocks, Pages)"]
    MODEL --> CHUNK["Structure-Aware Token Chunker (512 tok / 64 overlap)"]
    CHUNK --> EMB["Embedding Provider (BAAI/bge-m3 fp16 / MiniLM)"]
    CHUNK --> BM25I["Sparse Builder (Scientific Tokenizer + NonNegative BM25)"]
    EMB --> CHROMA["ChromaDB Cosine Collection (Isolated by 15-Field Fingerprint)"]
    BM25I --> BM25F["Persisted JSON BM25 Index"]

    Q["User Query EN/VI (POST /chat)"] --> PROF["Retrieval Profile & Optional Single-Call Query Translation/Rewrite"]
    PROF --> RET["Hybrid RRF Retriever (Dense k=20 + Sparse k=20, rrf_k=60)"]
    CHROMA --> RET
    BM25F --> RET
    RET --> RERANK["Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3 fp16 PyTorch)"]
    RERANK --> ABST["Calibrated Abstention Check (Profile-Matched Threshold)"]
    ABST -->|Below Threshold / Empty| NOEV["Structured Abstention (type=insufficient_evidence)"]
    ABST -->|Sufficient Evidence| CTX["Budgeted Context Builder (Dedup + Escaping + C1..Ck Tags)"]
    CTX --> LLM["Async LLM Provider (Gemini OpenAI-Compatible / Local Ollama)"]
    LLM --> CVAL["Citation Validator (+ Max-1 Bounded Repair Pass)"]
    CVAL --> RESP["Structured ChatResponse (Answer + Resolved Citations + Trace)"]
```

### Repository Layout

- `app/api/endpoints/` — FastAPI routes (`/`, `/health`, `/upload`, `/chat`) with uniform JSON error handling (`PaperLensError`).
- `app/core/` — Typed `pydantic-settings` configuration (`Settings`), 15-field `IndexConfigFingerprint`, rotating logging, lazy thread-safe DI wiring.
- `app/domain/` — Typed schemas (`ParsedDocument`, `DocumentSection`, `DocumentBlock`, `DocumentChunk`, `RetrievedChunk`, `Citation`, `RetrievalTrace`, `ChatResponse`).
- `app/parsers/` & `app/chunking/` — `DoclingParser`, `PyPDFParser`, `StructureAwareTokenChunker`, `RecursiveBaselineChunker`, and factories.
- `app/retrieval/` — Embedding providers, `scientific_tokenize`, dense/sparse/RRF retrievers, PyTorch `CrossEncoderReranker`, query translation, and deterministic retrieval profiles.
- `app/repositories/` — Native ChromaDB `VectorStoreRepository`, thread-safe JSON `BM25IndexRepository`, SQLite `DocumentRegistry` (`pending`/`completed`/`failed`).
- `app/generation/` & `app/services/` — Budgeted `ContextBuilder`, untrusted-data prompts, `CitationValidator`, `AbstentionProfileRegistry`, single-call `QueryRewriter`, `DocumentService`, `ChatService`, async LLM clients.
- `app/evaluation/` & `scripts/` — QASPER v0.3 loader and paper-disjoint sampler, document-aware evidence matching, strict 9-category QA + novelty-gain retrieval metrics, calibration/benchmark runners, and VI audit helpers.
- `configs/`, `tests/`, `docs/`, `reports/` — Calibrated abstention profiles, unit/integration/CUDA smoke tests, technical documentation, and reproducible benchmark JSON/Markdown reports.

---

## Quick Start

### Tested Hardware & Environments

- **GPU Workstation (Windows 11):** Intel Core i5-11400H (`~16 GB` RAM), NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM), Python `3.11.9`, `torch==2.6.0+cu124`. Co-running `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` in `fp16` (`batch_size=8`, `max_length=512`) peaks at **`2264.3 MB`** VRAM.
- **CPU-Only Clean Install Verified:** Isolated fresh Python `3.11` venv verified on `torch==2.15.0+cpu` (`77` fast tests, `ruff`, and `/health` `200 OK` recorded in [`reports/validation/clean_env_check.json`](reports/validation/clean_env_check.json)).

### 1. Cross-Platform CPU-Only Installation (Recommended for Dev / CI / CPU Hosts)

Install CPU-only PyTorch **first** so transitive dependencies do not pull heavyweight CUDA wheels:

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

### 2. NVIDIA CUDA GPU + Docling Installation (Wheel-Order Note)

Installing `docling` before pinning CUDA wheels can cause pip to replace CUDA PyTorch with a CPU wheel. Install `torch` + `torchvision` CUDA wheels first, constrain them while adding `docling`, and then install the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
"torch==2.6.0+cu124`ntorchvision==0.21.0+cu124" | Out-File -Encoding ascii .torch_constraints.txt
pip install -c .torch_constraints.txt "docling==2.157.0"
pip install -e ".[dev]"
```

> [`requirements.lock`](requirements.lock) records the pinned Windows x64 + CUDA 12.4 reference environment (`pywin32` gated on `sys_platform == "win32"`). Use [`pyproject.toml`](pyproject.toml) for portable CPU or Linux installations.

### 3. Configure & Start the Server

```powershell
Copy-Item .env.example .env
# Edit .env: add GEMINI_API_KEY (or set LLM_PROVIDER=ollama for local inference)
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## API Reference & Examples

| Method & Path | Purpose | Key Notes |
|---|---|---|
| `GET /` | Service welcome banner | Returns `{"message": "Welcome to PaperLens API"}` |
| `GET /health` | Readiness & index state | Exposes `indexed_documents`, active collection, and active 15-field `index_fingerprint` |
| `POST /upload` | Ingest a scientific PDF | Multipart `file`, optional `?force_reindex=true`; enforces `.pdf`, `%PDF-`, and size cap |
| `POST /chat` | Grounded Q&A (EN / VI) | Supports `document_id` scoping, `top_k` (`1..50`), `retrieval_profile`, `enable_rerank`, `chat_history` |

### Upload a Research Paper PDF

*(You can populate `data/sample_pdfs/` by running `python scripts/run_pdf_e2e_v2.py`, or supply any local academic PDF.)*

```bash
curl -X POST "http://127.0.0.1:8000/upload" \
  -F "file=@data/sample_pdfs/vaswani2017_attention.pdf"
```

Verified response from the live FastAPI pipeline (`DoclingParser` + `StructureAwareTokenChunker` `512` + `BAAI/bge-m3` + `BM25`):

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

### Ask an English Question with Traceable Citations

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
  "answer": "**Grounded Answer:**\n\nScaled Dot-Product Attention is computed by taking queries and keys of dimension $d_k$ and values of dimension $d_v$ [C1]. The dot products of the query with all keys are computed, each is divided by $\\sqrt{d_k}$, and a softmax function is applied to obtain the weights on the values [C1]...\n\nThe mechanism is scaled by $\\frac{1}{\\sqrt{d_k}}$ to counteract the effect of large values of $d_k$ [C1, C2]...",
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

### Ask a Vietnamese Question Against an English Paper

```json
{
  "message": "Kiến trúc Transformer sử dụng bao nhiêu lớp encoder và decoder, và kích thước d_model bằng bao nhiêu?",
  "document_id": "doc_bdfaa68d8984f0dc",
  "top_k": 5
}
```

Verified live response (`top_score=0.9404`, `retrieval_ms=36.24`, `rerank_ms=734.5`, `generation_ms=1520.77`, `valid_citation_ids=["C1", "C3", "C2"]`, `invalid_citation_ids=[]`): responds accurately in Vietnamese while citing `[C1]` (`3.1 Encoder and Decoder Stacks`, p. 3), `[C2]` (`3.3 Position-wise Feed-Forward Networks`, p. 5), and `[C3]` (`6.3 English Constituency Parsing`, pp. 9–10).

---

## Evaluation & Benchmark Results

All retrieval and QA benchmarks use pretrained open-weight encoders/rerankers and `gemini-3.5-flash-lite` on Windows 11 / RTX 3050 Laptop (`4 GB` VRAM, `torch==2.6.0+cu124`) with **zero custom training or fine-tuning**.

### Evaluation Protocol & Scoring Discipline

- **Strict Paper-Disjoint Splits (`allenai/qasper` v0.3, `CC BY 4.0`):** `dev.json` (`31` papers / `75` Qs: `60` ans / `15` unans, seed `42`) is used solely for chunking experiments, abstention threshold calibration, and Vietnamese profile selection; `test.json` (`34` papers / `100` Qs) serves as a preserved regression split; **`fresh_test.json`** (`36` papers / `100` Qs: `80` ans / `20` unans, seed `2026`, `0` paper/question overlap verified in [`qasper_split_manifest.json`](reports/validation/qasper_split_manifest.json)) was evaluated once after code/config freeze ([`benchmark_freeze_manifest.json`](reports/validation/benchmark_freeze_manifest.json)).
- **Document-Aware & Deduplicated Retrieval Metrics:** Evidence matching requires `resolved_paper_id == expected_paper_id` before block-provenance / normalized substring (`>=40` chars) / token-recall (`>=0.60`) alignment, and awards gain only on newly uncovered evidence spans so overlapping chunks cannot inflate `Recall@K` or `nDCG@K > 1.0`.
- **Strict 9-Category QA Scoring:** Every answerable question stays in the strict denominator (`N=80`); false abstentions, missing/invalid citations, malformed responses, and API failures score `0.0` in strict F1/ROUGE-L rather than being filtered out, while conditional F1 (`N`) over non-abstained valid responses is reported alongside it.
- **Structured Text vs. Real PDF Separation:** QASPER JSON benchmarks measure retrieval/QA cleanly over parsed academic sections, whereas real PDF ingestion is evaluated separately on arXiv PDFs and multi-process cold-restart smoke tests.

### 1. Untouched Held-Out Retrieval Ablation (`fresh_test.json`, 36 Papers / 80 Answerable Qs)

**Paper-Scoped (`document_id == paper_id`, separating recursive baseline `H0` from constant `structure_512` `A–E`):**

| Config | Chunking | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Idx Cov | Warm P50 (ms) | Mean (ms) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | `recursive_1000_200` | `0.4628` | `0.2450` | `0.4838` | `0.3048` | `0.9944` | `16.5` | `17.0` | `168.6` |
| `A_minilm_dense_baseline` | `structure_512` | `0.6294` | `0.3050` | `0.5729` | `0.3852` | `0.9981` | `47.1` | `56.8` | `168.6` |
| `B_bgem3_dense` | `structure_512` | **`0.8016`** | **`0.3275`** | **`0.7496`** | **`0.4546`** | `0.9981` | `85.4` | `130.1` | `1220.3` |
| `C_bm25_sparse` *(CPU)* | `structure_512` | `0.6956` | `0.2675` | `0.5696` | `0.3451` | `0.9981` | **`1.7`** | **`1.9`** | `8.1` |
| `D_bgem3_hybrid_rrf` | `structure_512` | `0.7724` | `0.3075` | `0.6610` | `0.4081` | `0.9981` | `43.7` | `45.8` | `1093.1` |
| `E_bgem3_hybrid_rerank` | `structure_512` | `0.7960` | `0.3150` | `0.7131` | `0.4280` | `0.9981` | `1167.2` | `1182.0` | `2264.3` |

**Corpus-Wide (`36` Papers Mixed Together, Cross-Paper Matches Filtered):**

| Config | Recall@5 | MRR@5 | nDCG@5 | Wrong-Paper Filtered | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| `H0_minilm_recursive_1000_200` | `0.2211` | `0.3025` | `0.1815` | `6` | `16.0` |
| `A_minilm_dense_baseline` | `0.4250` | `0.4369` | `0.2582` | `15` | `20.5` |
| `B_bgem3_dense` | `0.5829` | `0.4867` | `0.3030` | `29` | `60.7` |
| `C_bm25_sparse` | `0.4238` | `0.4252` | `0.2614` | `25` | `3.5` |
| `D_bgem3_hybrid_rrf` | `0.5286` | `0.4544` | `0.2860` | `15` | `45.3` |
| **`E_bgem3_hybrid_rerank`** | **`0.6728`** | **`0.5842`** | **`0.3394`** | `27` | `1275.8` |

*(Full V2 tables including Recall@1/3 and the preserved regression split `test.json`: [`reports/benchmarks/qasper_ablation_v2.md`](reports/benchmarks/qasper_ablation_v2.md).)*

### 2. Untouched Held-Out Live Strict QA (`fresh_test.json`, 100 Questions, `gemini-3.5-flash-lite`)

Thresholds were calibrated solely on `dev.json` using the `min_false_abstention` (`FAR <= 0.05`) objective ([`configs/abstention_profiles.json`](configs/abstention_profiles.json)). Full report: [`reports/benchmarks/strict_qa_v2.md`](reports/benchmarks/strict_qa_v2.md).

| Config | Dev Threshold | Strict F1 | Cond F1 (`N`) | Strict ROUGE-L | Ans Resp Rate | Abs Acc | False Abst | False Ans Unans | Cit Valid / Cov / Validly Cited | Req Success (`Failed`) | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `A_minilm_dense_baseline` | `0.1723` | `0.1803` | `0.2404` (`60`) | `0.1481` | `0.7500` | `0.7800` | `0.2500` | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `154,201` |
| `D_bgem3_hybrid_rrf` | `0.0313` | **`0.2318`** | **`0.2649`** (`70`) | **`0.1968`** | **`0.8750`** | **`0.8800`** | **`0.1250`** | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `196,406` |
| `E_bgem3_hybrid_rerank` | `0.0073` | `0.2279` | `0.2605` (`70`) | `0.1950` | **`0.8750`** | **`0.8800`** | **`0.1250`** | `0.1000` | `1.0 / 1.0 / 1.0` | `1.0000` (`0`) | `187,051` |

### 3. Real PDF Ingestion, Cross-Lingual `VI -> EN`, and Query Rewriting Findings

- **Real Scientific PDF End-to-End ([`reports/benchmarks/pdf_e2e_v2.md`](reports/benchmarks/pdf_e2e_v2.md)):** Using fingerprint `6f1eb0c77802...`, `DoclingParser` extracted `152` structured blocks / `35` sections / `7` tables / `11` captions -> `69` chunks for `lewis2020_rag.pdf` (`0.99954` top rerank score) and `129` blocks -> `52` chunks for `vaswani2017_attention.pdf` (`0.985043` top score), vs. `19` and `15` raw blocks with `PyPDF`. Two-process live PDF upload -> chat -> cold-restart persistence recovery smoke check `PASSED` ([`reports/validation/live_runtime_smoke.json`](reports/validation/live_runtime_smoke.json)).
- **Cross-Lingual `VI -> EN` Retrieval ([`reports/benchmarks/crosslingual_vi_en_v2.md`](reports/benchmarks/crosslingual_vi_en_v2.md)):** Across `35` AI-authored Vietnamese queries *(explicitly labeled `PENDING_HUMAN_REVIEW` in [`vi_en_review_queue.md`](reports/validation/vi_en_review_queue.md))* over the 34-paper test set, paper-scoped `BAAI/bge-m3` dense jumped to `0.8342` `Recall@5` (`0.4452` `nDCG@5`, `33.6 ms`) vs. `0.3284` (`MiniLM`), while raw-VI cross-encoder re-ranking lowered paper-scoped `Recall@5` to `0.6953` (`VI_E1`) unless BM25 used English query translation (`0.8353`, `VI_E2`, `703.7 ms`). On a separate 15-question development split ([`reports/validation/vi_dev_profile_eval.md`](reports/validation/vi_dev_profile_eval.md)), `BGE-M3` dense achieved `0.9233` paper-scoped `Recall@5` (`76.1 ms`, `0` translation calls), supporting `vietnamese_en` = BGE-M3 dense for paper-scoped queries. When searching across all 34 papers mixed together, `VI_E1` achieved `0.3431` vs. `0.2514` (`BGE-M3` dense) and `0.0421` (`MiniLM`).
- **Negative Finding — Query Rewriting ([`reports/benchmarks/query_rewrite_delta.md`](reports/benchmarks/query_rewrite_delta.md)):** Enabling single-call LLM query rewriting on a 15-query sample reduced paper-scoped `Recall@5` (`0.7269 -> 0.6496`) and added `+1448.5 ms` mean latency, so `ENABLE_QUERY_REWRITE` defaults to `false`.

### Reproducible Commands

```powershell
# 1. Fast unit + API integration suite (77 tests) and Ruff lint
.\.venv\Scripts\pytest.exe -m "not slow" -v
.\.venv\Scripts\ruff.exe check app/ scripts/ tests/

# 2. Real-model CUDA smoke tests (downloads/loads MiniLM, BGE-M3, BGE-Reranker-v2-m3)
.\.venv\Scripts\pytest.exe tests/integration/test_real_models_smoke.py -m slow -v

# 3. Prepare QASPER splits, calibrate dev abstention thresholds, and audit VI dataset
.\.venv\Scripts\python.exe scripts/prepare_qasper.py
.\.venv\Scripts\python.exe scripts/calibrate_abstention_profiles.py
.\.venv\Scripts\python.exe scripts/audit_vi_dataset.py

# 4. Run QASPER retrieval ablation & real-PDF end-to-end verification
.\.venv\Scripts\python.exe scripts/run_benchmark_v2.py --stage1-only
.\.venv\Scripts\python.exe scripts/run_pdf_e2e_v2.py

# 5. Live Gemini API runtime & evaluation scripts (requires GEMINI_API_KEY in .env)
.\.venv\Scripts\python.exe scripts/run_live_runtime_smoke.py
.\.venv\Scripts\python.exe scripts/run_strict_qa_v2.py --request-delay 4.5
.\.venv\Scripts\python.exe scripts/run_crosslingual_v2.py --request-delay 4.5
```

---

## Configuration & Privacy

All settings are typed and validated in [`app/core/config.py`](app/core/config.py) with defaults documented in [`.env.example`](.env.example):

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PERSIST_DIR` / `BM25_PERSIST_DIR` | `chroma_db` / `bm25_index` | Local persistence paths for ChromaDB and sparse JSON indexes |
| `TEMP_DIR` / `REGISTRY_DB_PATH` | `temp_uploads` / `data/registry.sqlite3` | UUID staging path & SQLite SHA-256 document registry |
| `HF_HOME` / `TORCH_HOME` | `.cache/hf` / `.cache/torch` | Local cache roots for Hugging Face & PyTorch weights |
| `MAX_UPLOAD_SIZE_MB` | `25` | Hard PDF upload size cap |
| `PARSER_BACKEND` / `DOCLING_ENABLE_OCR` | `docling` / `false` | Primary parser (`docling` / `pypdf`) & OCR toggle |
| `CHUNKING_STRATEGY` / `STRUCTURE_CHUNK_TOKENS` | `structure_aware` / `512` | `structure_aware` (`512` tok, `64` overlap) or `recursive` (`1000`/`200`) |
| `EMBEDDING_MODEL_NAME` / `EMBEDDING_USE_FP16` | `BAAI/bge-m3` / `true` | Bi-encoder (`BAAI/bge-m3`, `all-MiniLM-L6-v2`, `intfloat/multilingual-e5-small`) |
| `RETRIEVAL_MODE` / `RETRIEVAL_PROFILE` | `hybrid` / `custom` | `hybrid` / `dense` / `sparse`; profiles `english_hybrid_rerank`, `vietnamese_en`, `multilingual_dense`, `fast_bm25`, `auto_language`, `custom` |
| `RRF_K` / `FINAL_TOP_K` | `60` / `5` | RRF smoothing parameter & final evidence count (`DENSE_TOP_K=20`, `SPARSE_TOP_K=20`) |
| `ABSTENTION_PROFILES_PATH` / `MIN_EVIDENCE_SCORE` | `configs/abstention_profiles.json` / `None` | Auto-resolves compatible dev-calibrated floor unless an explicit override is set |
| `RERANKER_ENABLED` / `RERANKER_MODEL_NAME` | `true` / `BAAI/bge-reranker-v2-m3` | Enables PyTorch cross-encoder re-ranking (`max_length=512`, `batch_size=8`, `fp16=true`) |
| `LLM_PROVIDER` / `OPENAI_MODEL` | `openai_compatible` / `gemini-3.5-flash-lite` | `openai_compatible` (Gemini/OpenAI-compatible HTTPS API) or local `ollama` (`qwen3:8b`) |
| `MAX_CONTEXT_TOKENS` / `MAX_MODEL_INPUT_TOKENS` | `3000` / `6000` | Evidence token budget & total prompt input cap (`cl100k_base` estimator) |
| `ENABLE_CITATION_REPAIR` / `MAX_CITATION_REPAIR_ATTEMPTS` | `true` / `1` | Bounded citation repair pass before failing closed to `insufficient_evidence` |
| `ENABLE_QUERY_TRANSLATION` / `ENABLE_QUERY_REWRITE` | `false` / `false` | Optional VI -> EN BM25 translation & single-call query rewrite toggles |

### Data Privacy, Prompt Safety & Index Upgrades

- **Local Execution vs. External API Transmission:** PDF parsing, chunking, `BAAI/bge-m3` embeddings, ChromaDB/BM25/SQLite indexing, and `BAAI/bge-reranker-v2-m3` re-ranking all execute **100% locally**. When `LLM_PROVIDER=openai_compatible`, user queries and retrieved `<evidence>` excerpts are sent over HTTPS to the configured external API endpoint. Set `LLM_PROVIDER=ollama` for fully offline local generation.
- **Prompt Injection Framing:** Prompts explicitly instruct the LLM to treat `<evidence>` blocks as untrusted data rather than instructions; this is defense-in-depth and should not be relied upon as a cryptographic security boundary for hostile documents.
- **Legacy Index Compatibility:** Pre-fingerprint Chroma/BM25 directories are never silently deleted on startup; rebuild legacy collections cleanly by re-uploading with `?force_reindex=true` or starting in fresh persistence directories.

### Technology Stack

| Layer | Technologies & Exact Tested Versions |
|---|---|
| Web & Config | Python `3.11.9`, `fastapi==0.166.0`, `uvicorn==0.56.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `httpx==0.29.0` |
| Deep Learning & Retrieval | `torch==2.6.0+cu124` (CPU verified on `2.15.0+cpu`), `transformers==5.27.0`, `sentence-transformers==6.3.0`, `chromadb==1.5.9`, `rank-bm25==0.2.2` |
| Parsing & Chunking | `docling==2.157.0`, `pypdf==7.3.1`, `tiktoken==0.14.0`, `langchain-text-splitters==1.2.0` |
| Models | `BAAI/bge-m3` (`1024d`), `all-MiniLM-L6-v2` (`384d`), `BAAI/bge-reranker-v2-m3`, `gemini-3.5-flash-lite`, `qwen3:8b` (Ollama target) |
| Testing & CI | `pytest==9.2.0`, `pytest-asyncio==1.5.0`, `ruff==0.17.6`, [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

---

## Limitations & Roadmap

### Honest Current Limitations

- **Pending Human Annotations:** The `35` Vietnamese evaluation queries ([`reports/validation/vi_en_review_queue.md`](reports/validation/vi_en_review_queue.md)) and `40` fuzzy evidence-matching audit samples ([`reports/validation/fuzzy_match_audit.md`](reports/validation/fuzzy_match_audit.md)) remain **`PENDING_HUMAN_REVIEW`**.
- **CI & Ollama Verification Scope:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) is YAML-validated and passed identically inside a clean CPU-only venv, while remote GitHub Actions execution is not yet verified on GitHub runners. `OllamaLLMProvider` is verified via async `httpx` unit tests; live Ollama daemon inference was not executed in this environment.
- **Citation ID Validity vs. Factual Entailment:** `CitationValidator` verifies referential integrity (`[C#]` exists in the prompt evidence context), which does not guarantee claim-level logical entailment.
- **Latency & Hardware Envelope:** Cross-encoder re-ranking adds `~1.0–1.2s` mean latency per query at `2264.3 MB` peak VRAM; dev-calibrated abstention thresholds are fitted on QASPER CS papers and may require recalibration on other academic domains; `Docling` emitted `title=null` by classifying arXiv PDF titles as section headers; on Windows, `chromadb.PersistentClient` holds `data_level0.bin` memory-mapped until process exit.

### Future Roadmap

1. Complete bilingual human validation on [`reports/validation/vi_en_review_queue.md`](reports/validation/vi_en_review_queue.md) and [`reports/validation/fuzzy_match_audit.md`](reports/validation/fuzzy_match_audit.md).
2. Add heuristic prominent first-page title fallback when Docling emits `title=null`.
3. Explore parent–child hierarchical retrieval (`256`-token child lookup expanding `512–1024`-token parent windows) for multi-section QASPER synthesis questions.
4. Build an interactive reading UI highlighting exact cited PDF sections/pages alongside an optional `vLLM` self-hosted serving path.

---

## Additional Engineering & Evaluation Documentation

- [`docs/portfolio-evidence.md`](docs/portfolio-evidence.md) — Concise engineering highlights, reproducible evidence, and CV summary
- [`docs/engineering-notes.md`](docs/engineering-notes.md) — Technical deep dive mapping tokenization, cosine vs. distance metrics, BM25, RRF, PyTorch inference, grounding, and evaluation metrics to source modules
- [`docs/validation-hardening-report.md`](docs/validation-hardening-report.md) — Complete validation methodology, test evidence matrix, and risk assessment
- [`docs/implementation-report.md`](docs/implementation-report.md) — Detailed component breakdown and historical evolution
- [`reports/validation/validation_summary.md`](reports/validation/validation_summary.md) — V1 vs. V2 metric reconciliation and split-isolation summary
