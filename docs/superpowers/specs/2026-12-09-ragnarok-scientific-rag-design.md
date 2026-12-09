# DESIGN SPEC: RAGnarok — Advanced Scientific RAG Upgrade (Approach A)

Date: 2026-12-09
Repository: `D:\Clone\RAGnarok` (`https://github.com/hanrytran12/RAGnarok`)
Branch: `feat/scientific-rag-upgrade`

## 1. Intent & Why

Upgrade RAGnarok from a ~250 LOC FastAPI RAG prototype into an evidence-grounded **Research Paper Assistant (Advanced Scientific RAG)** for students, researchers, and academic users reading English scientific PDFs (including Vietnamese questions about English papers), with traceable citations, abstention on insufficient evidence, reproducible QASPER benchmarks, automated tests, and AI Engineering portfolio documentation before December 15, 2026.

## 2. Goals, Non-Goals, and Anti-Goals

- **Goals**:
  - Complete and empirically verify all P0 features (F01–F09, F12–F13) across Milestones M1–M4.
  - Implement P1 features (F10 Cross-lingual VI→EN, F11 Query Rewriting) in Milestone M5 after M1–M4 are verified.
  - Maintain backward compatibility for `POST /upload` (`message`, `filename`, `num_chunks`) and `POST /chat` (`answer`, `sources`, `type`) while adding structured citation, abstention, and trace fields.
  - Execute real model inference for retrieval/reranking/QA benchmarks and report honest empirical results.
- **Non-Goals (Explicitly Out of Scope)**:
  - Frontend application, financial domain adaptation, multi-agent systems, GraphRAG / knowledge graphs, full agentic RAG loops, automatic internet research, VLM-based figure understanding, LoRA/QLoRA fine-tuning, vLLM production deployment, Kubernetes, microservices, custom agent harness, administrative dashboards.
- **Anti-Goals**:
  - Inventing benchmark results or suppressing unfavorable configurations.
  - Mixing embeddings from different models/dimensions inside one ChromaDB collection.
  - Silently dropping failed requests during evaluation.
  - Fabricating answers or citations when evidence is insufficient.
  - Filling the C: drive or triggering CUDA OOM on the 4 GB VRAM GPU.

## 3. Hardware, Environment & Global Constraints

- **Hardware**: Windows, Python 3.11.9, Intel Core i5-11400H (6C/12T), 15.71 GB RAM, NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM, CUDA driver 13.3), C: ~28.38 GB free, D: ~150.96 GB free.
- **D: Drive Isolation**: Create virtual environment at `D:\Clone\RAGnarok\.venv` and default `HF_HOME=D:\Clone\RAGnarok\.cache\hf`, `TORCH_HOME=D:\Clone\RAGnarok\.cache\torch` (gitignored).
- **4 GB VRAM Management**:
  - Install PyTorch with CUDA (`cu124` / `cu126`).
  - Run `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` in `torch.float16` on CUDA (`float32` on CPU), configurable small batch size (default `8`), `reranker_max_length=512`, `torch.inference_mode()`.
  - Expose `.unload()` (`del model; gc.collect(); torch.cuda.empty_cache()`) and run benchmark retrieval/reranking and LLM generation in two decoupled stages.
  - Support configurable lightweight fallbacks (`intfloat/multilingual-e5-small`, `BAAI/bge-reranker-base`) if hardware constraints require.
- **Dependency Management**: PEP 621 `pyproject.toml` with optional `[docling]` and `[dev]` extras, plus `requirements.lock`.
- **Repository Safety**: Preserve uncommitted user changes; never push, publish releases, or modify remote settings without explicit authorization.

## 4. Selected Architecture & Decisions Made

- **Selected Approach**: **Approach A** — Modular Python/PyTorch built incrementally on the FastAPI + DI skeleton, replacing `langchain_community.Chroma` / `SentenceTransformerEmbeddings` with native `chromadb` + `sentence-transformers` + PyTorch `transformers` + `rank-bm25`.
- **LLM Backend (Option 1 confirmed by user)**: Dual async `httpx.AsyncClient` provider (`LLM_PROVIDER=openai_compatible | ollama`):
  - `openai_compatible`: defaults configured for Gemini OpenAI-compatible API (`base_url=https://generativelanguage.googleapis.com/v1beta/openai/`, `model=gemini-3.5-flash-lite`, reading `OPENAI_API_KEY` or `GEMINI_API_KEY`), with exponential backoff on HTTP 429/5xx and token usage tracking.
  - `ollama`: async `POST {ollama_base_url}/api/chat` (`stream=false`), configurable local model (`qwen3:8b` / `qwen3:4b`).
- **QASPER Scope Decision**: Primary retrieval evaluation is **paper-scoped** (`document_id == paper_id`) matching single-paper assistant usage, plus a secondary **corpus-wide** slice (prepending paper title to query) to verify cross-document scaling.
- **QA Metrics & Ablation Scope**: Retrieval metrics run on all 5 configs (**A–E**) + 3 chunking configs; full LLM QA (QASPER Token F1 after stripping `[C\d+]`, ROUGE-L, Citation ID Validity, Unanswerable Abstention Accuracy, plus manual faithfulness inspection on 15–20 examples) runs on key milestones **A (Baseline)**, **D (Hybrid)**, and **E (Hybrid+Rerank)**.

## 5. Component Specifications

### 5.1 API & Error Handling (F01, F08)
- `GET /` → `{"message": "Welcome to RAGnarok API"}`
- `GET /health` → service status, version, active parser/chunker/embedding/retrieval/reranker/LLM settings, device, indexed document count.
- `POST /upload`: validates `.pdf` extension on sanitized basename, `%PDF-` magic bytes, non-empty size `<= MAX_UPLOAD_SIZE_MB` (default 25 MB); streams to `{TEMP_DIR}/{uuid4().hex}.pdf` with guaranteed `finally` cleanup; computes SHA-256 `content_hash`; skips duplicate in active collection unless `force_reindex=True`; executes blocking parsing/indexing via `asyncio.to_thread`; preserves `message`, `filename`, `num_chunks` and adds `document_id`, `content_hash`, `duplicate`, `parser_type`, `warnings`.
- `POST /chat`: preserves `message: str`, adds optional `document_id`, `top_k`, `language`, `enable_rerank`, `enable_query_rewrite`, `chat_history`; preserves `answer`, `sources`, `type` (`"rag" | "insufficient_evidence" | "intent"`) and adds `citations`, `abstained`, `retrieval_metadata`.
- Standard JSON error envelope via global exception handlers: `{"error": {"code": str, "message": str, "details": dict | None}}`.

### 5.2 Storage & Collection Isolation (F01, F05, F06)
- **SQLite Document Registry (`data/registry.sqlite3`)**: tracks `documents` and `index_records` per collection.
- **ChromaDB (`app/repositories/vector_store.py`)**: native `chromadb.PersistentClient`; deterministic collection name `collection_name_for(embedding_model, dim, chunking_strategy)` with `metadata={"hnsw:space": "cosine"}`; converts cosine distance $d$ to similarity $1.0 - d$; validates embedding dimension and raises `EmbeddingMismatchError` on mismatch; supports `document_id` filtering.
- **BM25 Store (`app/repositories/bm25_store.py`)**: persisted JSON index per collection sharing exact `DocumentChunk` / `chunk_id` items with ChromaDB; scientific tokenizer preserving hyphenated terms, model/dataset names, version strings, abbreviations, and Unicode letters; non-negative Lucene-style IDF floor so 0–1 chunk document-scoped filters never crash or collapse.

### 5.3 Scientific Parsing & Structure-Aware Chunking (F03, F04)
- **Normalized Models (`app/domain/models.py`)**: `SourceLocation`, `DocumentMetadata`, `DocumentBlock`, `DocumentSection`, `ParsedDocument`, `DocumentChunk` (including `document_id`, `chunk_id`, `document_title`, `section_path`, `page_start`, `page_end`, `block_type`, `token_count`, `source_filename`, `parser_type`, `chunk_index`), `RetrievedChunk`, `Citation`, `RetrievalTrace`, `ChatTurn`.
- **Parsers (`app/parsers/`)**: `PyPDFParser` (baseline/fallback, 1-based pages, never invents sections) and `DoclingParser` (`do_ocr=False`, multi-column reading order, title, abstract, headings, Markdown tables, captions, formulas, page provenance, graceful fallback to `PyPDFParser` with warning).
- **Chunkers (`app/chunking/`)**: `RecursiveCharacterChunker` (1000/200 baseline) and `StructureAwareTokenChunker` (tiktoken `cl100k_base`, section-aligned, 256 vs 512 tokens evaluated on QASPER dev, deterministic SHA-256 `chunk_id`).

### 5.4 Retrieval & Reranking Engine (F05, F06, F07)
- `SentenceTransformerEmbeddingProvider`: `all-MiniLM-L6-v2` (384d baseline), `BAAI/bge-m3` (1024d primary multilingual), `intfloat/multilingual-e5-small` (384d fallback), normalized embeddings, `fp16` on CUDA.
- `DenseRetriever`, `SparseBM25Retriever`, `HybridRRFRetriever` ($\text{RRF}(c) = \sum w_r / (k_{\text{rrf}} + \text{rank}_r(c))$, default $k_{\text{rrf}}=60$, merges by `chunk_id`, preserves raw dense/sparse/RRF scores and ranks).
- `CrossEncoderReranker`: explicit PyTorch `AutoTokenizer` + `AutoModelForSequenceClassification` (`BAAI/bge-reranker-v2-m3`, fallback `BAAI/bge-reranker-base`), batched pair inference with `attention_mask`, `.eval()`, `fp16`, `torch.inference_mode()`, separate `rerank_latency_ms`, bypassable.

### 5.5 Grounded QA, Citations & Abstention (F08)
- `ContextBuilder`: deduplicates chunks, prioritizes highest rank, enforces `max_context_tokens`, formats `[C1]..[Cn]` evidence blocks inside `<evidence>` delimiters.
- Grounded prompt: evidence-only answers, fact vs interpretation, zero invented findings/numbers/citations, untrusted-data framing against prompt injection, user-language matching, `INSUFFICIENT_EVIDENCE:` abstention signal.
- `CitationValidator`: partitions `[C\d+]` tags into `valid_ids` (resolved to `Citation` objects) and `invalid_ids`; explicitly notes ID validity does not prove factual entailment.
- `AbstentionPolicy`: calibrated retrieval/rerank score threshold tuned on QASPER dev + LLM abstention detection.

### 5.6 Evaluation & Benchmarks (F02, F09, F10, F11)
- **QASPER v0.3 (CC BY 4.0)**: official `qasper-train-dev-v0.3.tgz` + `qasper-test-and-evaluator-v0.3.tgz`, deterministic paper-level sampling (`seed=42`, zero paper overlap between dev and held-out test).
- **Evidence Matching**: normalized substring containment (`>= 40` chars) OR token recall `>= 0.60`, reporting unmatched gold evidence counts.
- **Separation**: structured-text QASPER benchmark vs real open-access CC-BY PDF end-to-end ingestion benchmark.
- **Ablation**: A (MiniLM+Dense), B (BGE-M3+Dense), C (BM25), D (BGE-M3+Hybrid RRF), E (Hybrid+BGE-Reranker-v2-m3) + chunking study on dev (`Recursive` vs `Structure-256` vs `Structure-512`). Reports JSON + Markdown + failure cases + manual faithfulness audit.
- **P1 Extensions (M5)**: F10 curated VI→EN dataset (`data/eval/qasper_vi_en.json`, ~35 questions) + optional LLM BM25 query translation; F11 optional single-call JSON `QueryRewriter` + delta benchmark.

### 5.7 Testing & Documentation (F12, F13)
- **16 Mandatory Unit Test Categories** (mocked models, fast execution) + **Integration Tests** (`@pytest.mark.integration` / `@pytest.mark.slow`).
- **Docs**: `docs/audit-report.md`, `README.md` (15 sections, Mermaid diagrams, honest benchmarks, no marketing hype), `docs/implementation-report.md` (F01–F13 status matrix), `docs/engineering-notes.md` (14 interview topics mapped to source code).
