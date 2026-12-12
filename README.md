# RAGnarok — Evidence-Grounded Scientific Research Paper Assistant

RAGnarok is an evidence-grounded Retrieval-Augmented Generation (RAG) Research Paper Assistant designed for reading, understanding, and querying English scientific research papers in PDF format, with support for both **English and Vietnamese questions**, section-and-page traceable citations (`[C1]`, `[C2]`, ...), and calibrated insufficient-evidence abstention.

This repository is an incremental, tested upgrade over the original ~250-LOC FastAPI RAG prototype (`6de7356`), preserving the Research Paper Assistant identity and FastAPI API surface while fixing critical retrieval/safety defects and introducing scientific PDF parsing, structure-aware chunking, multilingual dense + sparse hybrid retrieval, cross-encoder re-ranking, and reproducible QASPER benchmarking.

---

## 1. Project Overview

Academic papers combine multi-column layouts, nested section hierarchies, tables, figure captions, equations, and domain-specific terminology (model names, dataset identifiers, acronyms, and numerical metrics). A naive prototype using `PyPDFLoader`, fixed character splits, English-only 384d embeddings (`all-MiniLM-L6-v2`), and unvalidated generation struggles with cross-lingual Vietnamese queries, loses structural provenance, and risks fabricating unsupported claims.

RAGnarok upgrades that pipeline incrementally without introducing multi-agent loops or unnecessary microservice infrastructure:

- **Scientific Document Intelligence:** `DoclingParser` primary structural extraction with graceful `PyPDFParser` fallback into a parser-independent `ParsedDocument` domain model, followed by `StructureAwareTokenChunker` (`512` tokens, `64` token overlap).
- **Multilingual Hybrid Retrieval & Re-ranking:** Isolated `BAAI/bge-m3` (`1024d`, `fp16`) cosine collections in ChromaDB fused with scientific-tokenized BM25 via Reciprocal Rank Fusion (RRF, `k=60`), re-ranked by PyTorch `BAAI/bge-reranker-v2-m3` (`fp16`, `torch.inference_mode()`).
- **Grounded Generation & Traceable Citations:** Deduplicated context assembly within a configurable token budget, untrusted-data prompt framing, structured citation resolution (`[C#]` -> `document_id`, `section_path`, `page_start`–`page_end`, `chunk_id`, `evidence_text`), and dev-calibrated abstention (`INSUFFICIENT_EVIDENCE:`).
- **Dual LLM Backend:** Async `httpx` client supporting both OpenAI-compatible endpoints (verified with Google Gemini `gemini-3.5-flash-lite`) and local Ollama instances (`qwen3:8b`).

---

## 2. Research Paper Assistant Use Cases

RAGnarok is built specifically for students, researchers, and engineers reading scientific PDFs:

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

- `app/api/endpoints/` — FastAPI routes (`/upload`, `/chat`, `/health`)
- `app/core/` — `Settings` (`pydantic-settings`), structured logging, standard exception handlers, lazy DI wiring
- `app/domain/` — Typed domain models (`ParsedDocument`, `DocumentChunk`, `RetrievedChunk`, `Citation`, `RetrievalTrace`, `ChatResponse`)
- `app/parsers/` — `DoclingParser`, `PyPDFParser`, `ParserFactory` (+ legacy compatibility wrapper in `app/utils/pdf_parser.py`)
- `app/chunking/` — `StructureAwareTokenChunker`, `RecursiveBaselineChunker`, `ChunkerFactory`
- `app/retrieval/` — `SentenceTransformerEmbeddingProvider`, `scientific_tokenize`, `DenseRetriever`, `SparseBM25Retriever`, `HybridRRFRetriever`, PyTorch `CrossEncoderReranker`, `QueryTranslator`
- `app/repositories/` — Native ChromaDB `VectorStoreRepository`, `BM25IndexRepository`, SQLite `DocumentRegistry`
- `app/generation/` — `ContextBuilder`, untrusted-data prompt builder, `CitationValidator`, `AbstentionPolicy`, `QueryRewriter`
- `app/evaluation/` — QASPER v0.3 loader/sampler, evidence substring/token-overlap matcher, retrieval/QA/abstention metrics, `BenchmarkRunner`
- `scripts/` & `configs/benchmarks/` — Reproducible dataset preparation and benchmark runners
- `reports/benchmarks/` — Machine-readable JSON results, Markdown tables, and manual faithfulness audit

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
| **F09** | Ablation & Error Analysis | Stage 1 chunking + A–E retrieval (paper-scoped & corpus-wide), Stage 2 Gemini QA, real PDF E2E, and 18-item manual faithfulness audit |
| **F10** | Cross-Lingual VI -> EN QA *(P1)* | Multilingual BGE-M3 dense retrieval, optional Gemini VI -> EN BM25 query translation, 35-question aligned VI/EN dataset *(pending native human review)* |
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

1. **Vector & Embedding Isolation (`app/retrieval/embeddings.py`, `app/repositories/vector_store.py`):**
   - Native `chromadb` persistent collections named deterministically via `collection_name_for(model_name, dimension, chunking_strategy)` (e.g., separating `384d` `all-MiniLM-L6-v2` from `1024d` `BAAI/bge-m3`), enforcing `hnsw:space=cosine` and converting `cosine_similarity = 1.0 - distance`. Attempting to upsert vectors of the wrong dimension raises `EmbeddingMismatchError`.
   - `SentenceTransformerEmbeddingProvider` supports `fp16` on CUDA, normalized L2 embeddings, configurable batch size (`8`), and explicit `.unload()` to reclaim GPU memory.

2. **Sparse BM25 & Hybrid RRF (`app/retrieval/tokenizer.py`, `app/repositories/bm25_store.py`, `app/retrieval/retrievers.py`):**
   - `scientific_tokenize` preserves technical identifiers such as `bge-m3`, `1/sqrt(d_k)`, `lstm`, `squad-v2`, `rouge-l`, and uppercase acronyms before lowercasing.
   - `_NonNegativeBM25Okapi` applies a Lucene-style non-negative IDF floor ($\ln(1 + \dots)$) so single-chunk document-scoped corpora never collapse to `0` IDF scores.
   - `HybridRRFRetriever` retrieves top `dense_top_k=20` and `sparse_top_k=20` candidates (optionally scoped to `document_id`), computes RRF scores $\sum_{m} w_m / (k + r_m)$ (`rrf_k=60`), and preserves `dense_rank`, `dense_score`, `sparse_rank`, `sparse_score`, `rrf_score`, and `rrf_rank` for diagnostics.

3. **PyTorch Cross-Encoder Re-ranking (`app/retrieval/reranker.py`):**
   - `CrossEncoderReranker` loads `BAAI/bge-reranker-v2-m3` via `AutoTokenizer` + `AutoModelForSequenceClassification` in `model.eval()` with `fp16` on CUDA and `torch.inference_mode()`.
   - Constructs `(query, chunk_text)` pairs truncated to `reranker_max_length=512`, batches forward passes with explicit `attention_mask`, maps scalar logits through `torch.sigmoid(...)`, re-orders candidates to `final_top_k=5`, and records `rerank_ms`. Bypassing via `RERANKER_ENABLED=false` uses `NoOpReranker`.

---

## 7. Citation and Evidence Grounding

- **Context Construction (`app/generation/context_builder.py`):** Deduplicates exact and punctuation-normalized duplicate chunks, fits top-ranked evidence into `MAX_CONTEXT_TOKENS=3000`, formats headers with document title, section path, and page span, and assigns stable labels `[C1]`, `[C2]`, ...
- **Grounded Prompt (`app/generation/prompts.py`):** Instructs the model to treat retrieved blocks strictly as untrusted data (resisting prompt injection inside PDFs), cite inline `[C#]` tags for factual claims, distinguish observations from interpretation, respond in the user's language (`EN` or `VI`), and emit `INSUFFICIENT_EVIDENCE:` when evidence is missing.
- **Citation Validation (`app/generation/citation_validator.py`):** Extracts `[C#]` references from generated output and separates `valid_ids` (resolving each to `Citation(citation_id, document_id, document_title, section_path, page_start, page_end, chunk_id, evidence_text)`) from hallucinated `invalid_citation_ids`. As demonstrated in `reports/benchmarks/manual_faithfulness_audit.md`, valid ID existence checks referential integrity only and does not prove semantic entailment.
- **Abstention Policy (`app/generation/abstention.py`):** Abandons generation before calling the LLM if retrieval returns empty candidates or `top_score < MIN_EVIDENCE_SCORE` (when configured), and detects `INSUFFICIENT_EVIDENCE:` sentinel markers returned anywhere in the model response.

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
| Testing & Lint | `pytest`, `pytest-asyncio`, `ruff` | `pytest==9.2.0`, `pytest-asyncio==1.5.0`, `ruff==0.17.6` |

### Tested Hardware & VRAM Footprint

- **Host Machine:** Windows 11, Intel Core i5-11400H (12 threads, 15.71 GB RAM), **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, CUDA driver 13.3)**.
- **4 GB VRAM Fit:** Running `BAAI/bge-m3` (`~1.2 GB` `fp16`) + `BAAI/bge-reranker-v2-m3` (`~1.1 GB` additional `fp16`) peaks at `2264.2 MB` VRAM during hybrid+rerank evaluation (`batch_size=8`, `reranker_max_length=512`), fitting within 4 GB VRAM when LLM inference is offloaded to an API (`gemini-3.5-flash-lite`). On CPU-only hosts, set `EMBEDDING_DEVICE=cpu`, `RERANKER_DEVICE=cpu`, and `EMBEDDING_USE_FP16=false`, `RERANKER_USE_FP16=false` (or use `all-MiniLM-L6-v2` / `intfloat/multilingual-e5-small`).

---

## 9. Installation

### 1. Create Virtual Environment & Install Core Dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Preserve CUDA PyTorch + Install Docling (Recommended Order for NVIDIA GPUs)

Installing `docling` directly can cause `pip` to replace CUDA-enabled PyTorch with a CPU wheel if constraints are omitted. Run Step 1 (`python -m venv .venv` and activate), install PyTorch + `torchvision` from your CUDA index first, pin them when adding `docling`, and then install the project dependencies (`pip install -e ".[dev]"` if Step 1 has not already installed dependencies, or `--no-deps` afterwards):

```powershell
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
echo "torch==2.6.0+cu124`ntorchvision==0.21.0+cu124" > .torch_constraints.txt
pip install -c .torch_constraints.txt "docling==2.157.0"
pip install -e ".[dev]"
```

Or to reproduce the exact verified Windows environment:

```powershell
pip install -r requirements.lock
```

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
| `RETRIEVAL_MODE` / `RRF_K` / `FINAL_TOP_K` | `hybrid` / `60` / `5` | `hybrid`, `dense`, or `sparse`; candidate counts `DENSE_TOP_K=20`, `SPARSE_TOP_K=20` |
| `MIN_EVIDENCE_SCORE` | `None` (empty) | Optional pre-generation abstention floor (dev-calibrated per mode; leave empty for non-empty guard + LLM abstention) |
| `RERANKER_ENABLED` / `RERANKER_MODEL_NAME` | `true` / `BAAI/bge-reranker-v2-m3` | Enables PyTorch cross-encoder re-ranking (`max_length=512`, `batch_size=8`, `fp16=true`) |
| `LLM_PROVIDER` / `OPENAI_MODEL` | `openai_compatible` / `gemini-3.5-flash-lite` | `openai_compatible` (Gemini via `OPENAI_BASE_URL` + `GEMINI_API_KEY`) or `ollama` (`qwen3:8b`) |
| `MAX_CONTEXT_TOKENS` / `LLM_MAX_RETRIES` | `3000` / `3` | Prompt evidence budget & HTTP 429/5xx exponential backoff retries |
| `ENABLE_QUERY_TRANSLATION` / `ENABLE_QUERY_REWRITE` | `false` / `false` | Optional P1 toggles for VI -> EN BM25 translation & single-call query rewriting |

---

## 11. API Usage

Endpoints preserved and extended with backward-compatible fields:

- `GET /` and `GET /health` — Service readiness and active pipeline configuration snapshot (`HealthResponse`).
- `POST /upload` — Multipart PDF upload (`file`, optional `?force_reindex=true`), returning `UploadResponse`.
- `POST /chat` — JSON query (`message`, optional `document_id`, `top_k`, `language`, `enable_rerank`, `enable_query_rewrite`, `chat_history`), returning `ChatResponse`.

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

## 12. Evaluation Methodology

### Distinction Between Structured-Text Evaluation and Real PDF Evaluation

1. **QASPER Structured-Text Evaluation (`allenai/qasper` v0.3, `CC BY 4.0`, seed `42`):**
   - Downloaded directly from official AllenAI v0.3 archives (`scripts/prepare_qasper.py`).
   - Strictly partitioned at the **paper level** (`0` overlapping papers between splits):
     - **Development split:** `31` papers, `75` questions (`60` answerable, `15` unanswerable) — used to evaluate chunking configs (`recursive_1000_200`, `structure_256`, `structure_512`) and calibrate abstention thresholds.
     - **Held-out Test split:** `34` papers, `100` questions (`80` answerable, `20` unanswerable) — used solely for held-out retrieval (`A`–`E`) and Stage 2 QA (`A`, `D`, `E`) comparisons.
   - Retrieval metrics (`Recall@K`, `Precision@K`, `Hit@K`, `MRR@K`, `nDCG@K`) align retrieved chunks to annotated evidence via normalized substring containment (`min_substring_chars=40`) or token-overlap recall (`token_recall_threshold=0.60` fallback) in [`app/evaluation/matching.py`](app/evaluation/matching.py) rather than fragile exact chunk equality.
   - Stage 2 LLM QA evaluates answerable responses (with `[C#]` tags stripped before scoring) via QASPER Token F1 and ROUGE-L, `Citation ID Validity Rate`, and abstention accuracy/unanswerable F1 — supplemented by a **manual faithfulness audit of 18 examples** because citation ID validity alone does not verify semantic support.
2. **Real Scientific PDF End-to-End Evaluation (`scripts/run_pdf_e2e.py`):**
   - Evaluates actual multi-column arXiv PDFs (`2005.11401` Lewis et al. 2020 and `1706.03762` Vaswani et al. 2017) comparing `PyPDFParser` vs `DoclingParser` block/section/table/caption recovery and citation grounding.

### Reproducible Commands

```powershell
# 1. Automated fast tests (58 unit + API E2E tests) and linter
.\.venv\Scripts\pytest.exe -m "not slow" -v
.\.venv\Scripts\ruff.exe check app/ scripts/ tests/

# 2. Slow CUDA smoke test (loads real all-MiniLM-L6-v2, BAAI/bge-m3, BAAI/bge-reranker-v2-m3)
.\.venv\Scripts\pytest.exe tests/integration/test_real_models_smoke.py -m slow -v

# 3. Prepare QASPER v0.3 dev/test splits
.\.venv\Scripts\python.exe scripts/prepare_qasper.py

# 4. Run Stage 1 retrieval ablation (+ optional Stage 2 Gemini QA with --request-delay 4.2)
.\.venv\Scripts\python.exe scripts/run_benchmark.py --stage1-only
.\.venv\Scripts\python.exe scripts/run_benchmark.py --stage2-only --request-delay 4.2

# 5. Run real arXiv PDF parsing & E2E check
.\.venv\Scripts\python.exe scripts/run_pdf_e2e.py

# 6. Run P1 cross-lingual VI->EN & query-rewriting evaluations
.\.venv\Scripts\python.exe scripts/run_crosslingual_benchmark.py --with-translation --request-delay 4.2
.\.venv\Scripts\python.exe scripts/run_query_rewrite_benchmark.py --limit 15 --request-delay 4.2
```

---

## 13. Actual Benchmark Results

All numbers below come from real model inference on RTX 3050 Laptop (`torch==2.6.0+cu124`) and live `gemini-3.5-flash-lite` requests (`reports/benchmarks/`):

### A. Chunking Study (QASPER Dev, Paper-Scoped, `BAAI/bge-m3` Dense, 31 Papers / 60 Answerable Qs)

| Strategy | Chunks | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Unmatched Gold Ev | Index Duration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `recursive_1000_200` | 1751 | 0.6253 | 0.2767 | 0.8000 | 0.5472 | 0.4115 | 102 / 222 | 23.82 |
| `structure_256` | 1122 | 0.6938 | 0.3233 | 0.8667 | 0.6014 | 0.4712 | 88 / 222 | 29.45 |
| **`structure_512` (selected)** | **751** | **0.7610** | **0.3933** | **0.9000** | **0.6081** | **0.5151** | **67 / 222** | 37.24 |

### B. Retrieval Ablation (QASPER Held-Out Test — 34 Papers / 80 Answerable Qs, `structure_512`)

**Primary Slice (Paper-Scoped Retrieval, `document_id == paper_id`):**

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Warm P50 (ms) | Warm P95 (ms) | Rerank Mean (ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.6102 | 0.3450 | 0.8125 | 0.5513 | 0.4225 | 37.14 | 51.42 | 0.00 | 168.6 |
| `B_bgem3_dense` | 0.7397 | 0.4100 | 0.9000 | **0.7304** | 0.5281 | 106.86 | 258.72 | 0.00 | 1225.1 |
| `C_bm25_sparse` *(CPU)* | 0.6900 | 0.3800 | 0.8625 | 0.5485 | 0.4533 | **2.27** | **4.29** | 0.00 | 1091.2* |
| `D_bgem3_hybrid_rrf` | 0.7115 | 0.3900 | 0.8875 | 0.7246 | 0.5128 | 59.81 | 115.25 | 0.00 | 1093.0 |
| **`E_bgem3_hybrid_rerank`** | **0.7816** | **0.4125** | **0.9375** | 0.7179 | **0.5375** | 1383.45 | 1768.19 | 1112.46 | 2264.2 |

*Note: `C_bm25_sparse` runs purely on CPU (`bm25_index`); `1091.2 MB` reflects residual CUDA peak memory statistics before clearing the previous GPU stage.*

**Secondary Slice (Corpus-Wide Retrieval Across All 34 Held-Out Papers):**

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | 0.3762 | 0.2600 | 0.6250 | 0.3406 | 0.2769 |
| `B_bgem3_dense` | 0.4881 | 0.2975 | 0.7250 | 0.4600 | 0.3396 |
| `C_bm25_sparse` | 0.4347 | 0.2675 | 0.6875 | 0.3931 | 0.3046 |
| `D_bgem3_hybrid_rrf` | 0.4997 | 0.2925 | 0.7500 | 0.4279 | 0.3348 |
| **`E_bgem3_hybrid_rerank`** | **0.6423** | **0.3575** | **0.8375** | **0.5988** | **0.4493** |

### C. Stage 2 Grounded QA & Citation Evaluation (QASPER Held-Out Test, `100` Questions, `gemini-3.5-flash-lite`)

| Config | Calibrated Thresh | Token F1 | ROUGE-L | Cit ID Valid | Abstain Acc | Unans F1 | False Abstain Rate | Failed Reqs | Gen P50 (ms) | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_minilm_dense_baseline` | `0.172316` | 0.1661 | 0.1401 | 1.0000 | 0.6800 | 0.5152 | 0.3625 | 0 | 2634.9 | 148,430 |
| `D_bgem3_hybrid_rrf` | `0.031098` | 0.1715 | 0.1526 | 1.0000 | 0.7400 | 0.5517 | 0.2750 | 0 | 2162.2 | 189,388 |
| **`E_bgem3_hybrid_rerank`** | `0.000070` | **0.1749** | **0.1539** | **1.0000** | **0.8000** | **0.6154** | **0.2000** | 0 | **1724.5** | 194,084 |

- **Scoring Note:** Stage 2 preserves all 298 live `gemini-3.5-flash-lite` responses verbatim and applies the deterministic `AbstentionPolicy.is_llm_abstention()` sentinel matcher (`INSUFFICIENT_EVIDENCE:` detected anywhere at a word/line boundary, capturing self-abstained multi-paragraph responses such as `cc8f495c` and `a926d71e`).
- **Manual Faithfulness Audit (`n = 18` inspected outputs on `E`, [`manual_faithfulness_audit.md`](reports/benchmarks/manual_faithfulness_audit.md)):** `15/18` (`83.3%`) fully supported / correct abstentions (`11` supported + `4` correct abstentions), `2/18` (`11.1%`) retrieval-limited false abstentions (`2b32cf05`, `b9686a16`), and `1/18` (`5.6%`) cited a valid `[C1]` ID with flawed reasoning (`a8675869`). Token F1 (~0.17) is systematically compressed because RAGnarok produces explanatory cited prose whereas QASPER gold answers are largely terse spans or `"Yes"`/`"No"`.

### D. Real Scientific PDF Ingestion (`PyPDFParser` vs `DoclingParser`, [`pdf_e2e_report.md`](reports/benchmarks/pdf_e2e_report.md))

| Paper | PyPDF Blocks | PyPDF (ms) | Docling Parser | Docling Blocks | Sections | Tables | Captions | Chunks (`512`) | Docling (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `lewis2020_rag.pdf` (`2005.11401`) | 19 | 933.9 | `docling` | 152 | 35 | 7 | 11 | 69 | 96412.9 *(cold)* |
| `vaswani2017_attention.pdf` (`1706.03762`) | 15 | 1200.8 | `docling` | 129 | 27 | 4 | 9 | 52 | 22591.4 *(warmed)* |

### E. Cross-Lingual Retrieval (`VI -> EN`, 35 AI-Authored Questions / 10 Held-Out Papers, [`crosslingual_vi_en.md`](reports/benchmarks/crosslingual_vi_en.md))

*Translation Dataset Status: `ai_authored_pending_human_review`.*

| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `VI_A_minilm_dense` | 0.3284 | 0.2571 | 0.6571 | 0.4038 | 0.2860 | 15.91 |
| `VI_C_bm25_raw_vi` | 0.2866 | 0.1543 | 0.4000 | 0.2714 | 0.1979 | 1.67 |
| **`VI_B_bgem3_dense`** | **0.8342** | **0.4629** | **0.9714** | 0.7033 | **0.5336** | 51.51 |
| `VI_D_bgem3_hybrid_raw_bm25` | 0.8146 | 0.4514 | **0.9714** | 0.6876 | 0.5156 | 45.29 |
| `VI_D_translated_bm25_hybrid` | 0.7666 | 0.4171 | 0.9429 | **0.7362** | 0.5183 | 54.32 |
| `VI_E_bgem3_hybrid_rerank` *(honest negative)* | 0.6953 | 0.3943 | 0.9143 | 0.6419 | 0.4655 | 612.10 |

### F. Query Rewriting Delta (`F11`, 15 Sampled Conversational Follow-Up Queries, [`query_rewrite_delta.md`](reports/benchmarks/query_rewrite_delta.md))

| Mode | Recall@5 | MRR@5 | nDCG@5 | Mean Latency Delta (ms) | Token Cost (Prompt / Comp) |
|---|---:|---:|---:|---:|---:|
| **Baseline (No Rewrite)** | **0.7269** | **0.7244** | **0.4840** | 0.0 | 0 / 0 |
| Single-Call Query Rewrite | 0.6496 | 0.5689 | 0.4216 | +1448.5 (`P50=1379.0`) | 1896 / 1303 |

Expanding short paper-scoped queries with full paper titles caused lexical/embedding term dilution across sections (`-0.0773` `Recall@5`), so `ENABLE_QUERY_REWRITE` remains `false` by default.

---

## 14. Limitations

- **Hardware Latency & Memory Budget:** Cross-encoder re-ranking adds `~1.11s` mean latency per query (`P50 = 1383.45 ms`) on an RTX 3050 Laptop (4 GB VRAM); Docling cold startup takes `~96.4s` (warmed `~22.6s` for 15 pages).
- **Docling Paper Title Extraction:** On both sample arXiv PDFs (`lewis2020_rag.pdf`, `vaswani2017_attention.pdf`), Docling classified the paper title block as a section header rather than a title node, yielding `document_title = null` unless supplied externally.
- **Compressed RRF Abstention Scale:** RRF ranks map into a narrow `[0, ~0.0328]` score interval, making dev-calibrated thresholds brittle (`0.031098` -> `27.50%` false abstentions on `D`) compared to calibrated reranker probabilities (`20.00%` on `E`, `0.6154` Unans F1). Default `MIN_EVIDENCE_SCORE` is therefore `None` so pre-generation guards block empty results while leaving borderline cases to grounded LLM abstention.
- **Zero-Shot Cross-Lingual Reranker Degradation:** On the 35-question `VI -> EN` set, re-ranking translated-BM25 hybrid candidates (`VI_D_translated_bm25_hybrid = 0.7666` R@5) with `BAAI/bge-reranker-v2-m3` on raw Vietnamese queries (`VI_E`) lowered `Recall@5` to `0.6953`, whereas `BAAI/bge-m3` dense alone achieved `0.8342`.
- **Pending Verification Items:** The 35-question `qasper_vi_en.json` set is marked `ai_authored_pending_human_review`; native speaker translation verification is pending. Additionally, Ollama support was verified via async `httpx` unit mocks rather than a live daemon because Ollama is not installed on the development machine.
- **Single-Node Storage & Multi-Section Coverage:** ChromaDB HNSW indexes hold Windows mmap file handles until process exit, and `top_k=5` limits complete recall on QASPER questions whose gold evidence spans `5+` separate sections.

---

## 15. Future Roadmap

Deliberately excluded from the current upgrade scope and tracked for future engineering iterations:

1. **Human Native Review & Dual-Mode VI Tuning:** Have bilingual researchers audit `data/eval/qasper_vi_en.json`, and configure cross-lingual requests to skip `bge-reranker-v2-m3` (or translate prior to reranking) to retain BGE-M3's `0.8342` `Recall@5`.
2. **Multimodal & Vision-Language Table/Figure Understanding:** Dedicated VLM/LaTeX OCR pipelines for complex multi-panel figures and handwritten/scanned equations.
3. **Parent–Child & Hierarchical Retrieval:** Retrieve concise 256-token child chunks and expand parent 512–1024-token sections into the context window for multi-section questions.
4. **Domain Fine-Tuning / Calibration:** Contrastive bi-encoder or cross-encoder adaptation (`LoRA` / `QLoRA`) for scientific VI -> EN pairs and temperature calibration for abstention confidence.
5. **Self-Hosted Serving & Reading UI:** Web UI for reading PDFs alongside highlighted bounding-box citations, plus optional `vLLM` serving for high-throughput self-hosted generation.

---

## Documentation Index

- [`docs/audit-report.md`](docs/audit-report.md) — Baseline repository audit (`6de7356`) documenting original defects
- [`docs/implementation-report.md`](docs/implementation-report.md) — Complete engineering report (Executive Summary, F01–F13 Matrix, Benchmarks, Technical Decisions, Known Issues)
- [`docs/engineering-notes.md`](docs/engineering-notes.md) — AI Engineering technical study notes tying retrieval/NLP/PyTorch theory directly to `app/` source files
- [`reports/benchmarks/manual_faithfulness_audit.md`](reports/benchmarks/manual_faithfulness_audit.md) — Manual citation support inspection and 6-category failure analysis
