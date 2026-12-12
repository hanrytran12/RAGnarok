# Repository Audit Report — RAGnarok (Baseline State)

**Audit Date:** 2026-12-09
**Audited Commit:** `6de7356` (`main` branch prior to `feat/scientific-rag-upgrade`)
**Target Environment:** Windows 11, Python 3.11.9, Intel i5-11400H (15.71 GB RAM), NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM, CUDA driver 13.3).

---

## 1. Initial Architecture & Code Inventory

The pre-upgrade repository consists of ~250 lines of Python across 15 files (`app/` + `README.md` + `.gitignore`):

| Component | File | Initial Implementation |
|---|---|---|
| API Entrypoint | `app/main.py` | FastAPI app exposing `GET /`, `POST /upload`, `POST /chat` |
| Endpoints | `app/api/endpoints/upload.py`, `chat.py` | Thin wrappers calling `DocumentService` and `ChatService` |
| Config & DI | `app/core/config.py`, `dependencies.py` | Raw `os.getenv` constants; module-level singleton getters |
| Schemas | `app/schemas/request.py`, `response.py` | `ChatRequest(message: str)`, `ChatResponse(answer, sources, type)` |
| PDF Parsing & Chunking | `app/utils/pdf_parser.py` | `PyPDFLoader` + `RecursiveCharacterTextSplitter(1000, 200)` |
| Embeddings | `app/services/embedding_service.py` | `langchain_community.embeddings.SentenceTransformerEmbeddings` (`all-MiniLM-L6-v2`) |
| Vector Store | `app/repositories/vector_store.py` | `langchain_community.vectorstores.Chroma` |
| Chat & Intent | `app/services/chat_service.py`, `intent_service.py` | Single dense search (`k=3`), threshold filter, Ollama chat or static Vietnamese fallback |
| LLM Provider | `app/services/llm_provider.py` | Synchronous `ollama.chat(model="qwen3:8b")` |

---

## 2. Verified Defects, Technical Debt, and Risks

### 2.1 Critical & High-Severity Issues

1. **Inverted / Ambiguous Score vs. Distance Filtering (`app/services/chat_service.py:19-21`, `app/repositories/vector_store.py:11-12`)**
   - `VectorStoreRepository.search_similar()` calls `similarity_search_by_vector_with_relevance_scores(...)` (which returns relevance scores where **higher = more relevant** in LangChain's Chroma wrapper, typically in `[0, 1]`), yet `ChatService.chat()` binds the returned float to a variable named `distance` and filters with `if distance < thresold:` (`thresold: float = 1.0`, also misspelled).
   - Effect: At `threshold < 1.0`, the filter discards the *most* relevant chunks and keeps low-similarity noise; at `threshold = 1.0`, it passes almost everything indiscriminately.

2. **Unsafe Upload Handling & Path Traversal (`app/services/document_service.py:17-27`)**
   - Uses `tmp_path = os.path.join(TEMP_DIR, file.filename)` directly with the client-supplied `file.filename`. A malicious filename (e.g., `../../outside.pdf`) can traverse outside `TEMP_DIR`, `file.filename=None` raises `TypeError`, and concurrent uploads of files with the same name collide/overwrite one another.
   - Missing file extension check, `%PDF-` magic-byte verification, empty-file rejection, and upload byte-size limit (`unbounded` reads).

3. **Blocking Synchronous Model & I/O Calls Inside `async def` Handlers**
   - `ChatService.chat()` (`async def`, `app/services/chat_service.py:13-28`) executes synchronous `embed_query()`, synchronous Chroma search, and calls `await self.llm_provider.generate(...)` where `LLMProvider.generate()` (`app/services/llm_provider.py:7-15`) is an `async def` that invokes synchronous `ollama.chat(...)` directly on the event loop.
   - `DocumentService.process_and_index()` (`app/services/document_service.py:14-24`) synchronously runs PDF parsing, chunking, embedding, and indexing directly on the async event loop.

4. **Missing Collection / Dimension Isolation (`app/core/dependencies.py:22-26`, `app/repositories/vector_store.py:4-5`)**
   - A single persistent Chroma collection (`chroma_db`) is shared across configurations with no model identifier or embedding dimension guard. Switching from `all-MiniLM-L6-v2` (384d) to `BAAI/bge-m3` (1024d) fails or corrupts retrieval if a collection already exists.

5. **Duplicate Document Ingestion & Missing Identifiers (`app/services/document_service.py`, `app/utils/pdf_parser.py`)**
   - Re-uploading the same PDF appends duplicate chunks into ChromaDB with no SHA-256 deduplication, no `document_id`, and no deterministic `chunk_id`.

6. **Missing Dependency Manifest & Non-Reproducible Environment**
   - No `pyproject.toml`, `requirements.txt`, lockfile, or `.env.example` existed in the repository. Only 4 packages (`fastapi`, `huggingface_hub`, `pydantic`, `pydantic_core`) were installed in the global Python 3.11 environment; `torch`, `chromadb`, `sentence-transformers`, `ollama`, `pypdf`, and `pytest` were missing.

### 2.2 Medium-Severity Technical Debt & Product Gaps

- **API Import & Error Handling**: `app/api/endpoints/upload.py:1` imports `Depends` from `fastapi.param_functions` (internal module); no global FastAPI exception handlers; unhandled errors produce generic 500 stack traces.
- **Deprecated APIs**: `langchain_community.vectorstores.Chroma`, `SentenceTransformerEmbeddings`, and `self.store.persist()` trigger LangChain/Chroma deprecation paths.
- **Scientific Document Loss (`app/utils/pdf_parser.py`)**: `PyPDFLoader` loses multi-column reading order, section hierarchy, tables, figure captions, and formula blocks, and preserves only coarse page text.
- **No Lexical / Sparse Retrieval or Reranking**: Exact model names, dataset identifiers, acronyms, and numerical metrics rely purely on a 384d English-centric dense encoder (`all-MiniLM-L6-v2`).
- **No Citation Traceability or Calibrated Abstention**: Answers list raw chunk strings (`sources: List[str]`) with no `[C1]` citation IDs, section/page attribution, validation against supplied evidence, or calibrated abstention on unanswerable queries.
- **Zero Tests & Empty Documentation**: No `tests/` directory existed, and `README.md` was `# RAGnarok`.

---

## 3. Environment & Hardware Constraints Discovered During Audit

- **4 GB VRAM Limit (RTX 3050 Laptop)**: `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` in `fp32` exceed 4 GB VRAM if co-loaded, and local `qwen3:8b` via Ollama overflows into CPU RAM. Upgrade requires `torch.float16` on CUDA, small batch sizes (`batch_size=8`), sequential VRAM `.unload()` between benchmark stages, and configurable LLM provider support (Gemini OpenAI-compatible API + Ollama).
- **Local Disk Constraint**: Drive `C:` has ~28.38 GB free while Drive `D:` has ~150.96 GB free. The project `.venv` and Hugging Face/PyTorch caches are explicitly pinned to `D:\Clone\RAGnarok`.
- **Ollama Not Installed Locally**: No `ollama` binary or local server on port 11434 was present at audit time; Dual Provider (`openai_compatible` + `ollama`) cleanly preserves local Ollama support while enabling immediate real LLM benchmarking via Gemini API.

---

## 4. Audit Summary & Upgrade Direction

Rather than rewriting the FastAPI + DI skeleton, the upgrade incrementally retains API compatibility while introducing:
1. Foundation & Safety (F01): `pyproject.toml`, `pydantic-settings`, structured logging, global exception envelope, SQLite document registry, UUID temp upload safety, magic-byte & size validation, `asyncio.to_thread` offloading.
2. Reproducible Baseline & QASPER Benchmark (F02): QASPER v0.3 direct ingestion (paper-level dev/test split) and evaluation harness before advanced retrieval changes.
3. Scientific Intelligence & Retrieval (F03–F08): Docling + PyPDF fallback, structure-aware token chunking, BGE-M3 + isolated ChromaDB, scientific BM25 + RRF hybrid, BGE-Reranker-v2-m3, grounded prompt + citation validator + calibrated abstention.
