# PaperLens — AI Engineering Portfolio Evidence Brief

## 1. Concise Project Summary

**PaperLens** is an evidence-grounded Retrieval-Augmented Generation (RAG) Research Paper Assistant for reading and querying English academic PDFs using **English or Vietnamese questions**, returning answers with section-and-page traceable citations (`[C1]`, `[C2]`, ...) and explicit insufficient-evidence abstentions. Starting from a broken ~250-LOC prototype (`6de7356`), the codebase was incrementally upgraded, benchmarked on `allenai/qasper` v0.3 (`CC BY 4.0`) and arXiv PDFs, and independently validated through a strict hardening sprint (`R01–R10`) under a frozen `4 GB` VRAM budget (RTX 3050 Laptop GPU) using pretrained open-weight retrieval/reranking models and API/local LLM inference (no custom model training or fine-tuning).

---

## 2. Verified Technology Stack

- **API & Domain Architecture:** Python `3.11.9`, FastAPI `0.166.0`, Uvicorn `0.56.0`, Pydantic `2.14.4` / `pydantic-settings`, SQLite document state registry, async `httpx`.
- **Scientific Document Intelligence:** `docling==2.157.0` (`DoclingParser` with `do_ocr=false` for multi-column layout, tables, figure captions) + `pypdf==7.3.1` fallback (`PyPDFParser`), `tiktoken==0.14.0` (`StructureAwareTokenChunker`, `cl100k_base`), `langchain-text-splitters==1.2.0` (`RecursiveBaselineChunker`).
- **Retrieval & PyTorch Inference:** `sentence-transformers==6.3.0`, `transformers==5.27.0`, PyTorch `2.6.0+cu124` (and CPU-only verified on `2.15.0+cpu`), `BAAI/bge-m3` (`1024d`, `fp16`), `all-MiniLM-L6-v2` (`384d` baseline), `chromadb==1.5.9` (`hnsw:space=cosine`), `rank-bm25==0.2.2` (`_NonNegativeBM25Okapi` + `scientific_tokenize`), weighted Reciprocal Rank Fusion (`rrf_k=60`), direct PyTorch `CrossEncoderReranker` for `BAAI/bge-reranker-v2-m3` (`eval()`, `torch.inference_mode()`, `fp16`).
- **Generation Backends:** Async `OpenAICompatibleLLMProvider` (live-verified on Google Gemini `gemini-3.5-flash-lite`) and `OllamaLLMProvider` (targeting `qwen3:8b`, verified locally via `httpx` mocks).
- **Quality & Evaluation:** `pytest==9.2.0` (`77` fast tests + `2` slow CUDA smoke tests), `ruff==0.17.6`, GitHub Actions workflow ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)), QASPER v0.3 evaluation harness ([`app/evaluation/`](../app/evaluation/)).

---

## 3. Major Implemented AI Engineering Components

1. **Scientific Document Intelligence & Deterministic Indexing (`app/parsers/`, `app/chunking/`, `app/core/index_fingerprint.py`, `app/services/document_service.py`):**
   - Parser-agnostic `ParsedDocument` -> `DocumentSection` / `DocumentBlock` -> `DocumentChunk` pipeline propagating `section_path`, page spans, and `source_block_ids`.
   - 15-field SHA-256 `IndexConfigFingerprint` isolating ChromaDB collections across embedding model, dimension, parser backend/OCR settings, chunking strategy, chunk/overlap size, and tokenizer; per-`(content_hash, collection_name)` `asyncio.Lock`, SQLite `pending`->`completed`/`failed` lifecycle, stale-chunk purging on `force_reindex`, and Chroma+BM25 rollback on partial failure.
2. **Multilingual Hybrid Retrieval & PyTorch Cross-Encoder Re-ranking (`app/retrieval/`, `app/repositories/`):**
   - Dimension-isolated cosine similarity in ChromaDB (`1.0 - cosine_distance`), scientific lexical tokenizer preserving hyphens/version numbers/acronyms, Lucene-floored single-paper-safe BM25, deterministic `chunk_id`-keyed RRF fusion, and batched `fp16` `BAAI/bge-reranker-v2-m3` scoring within `~2.26 GB` peak VRAM.
3. **Citation Enforcement, Abstention Profiles & Language Profiles (`app/generation/`, `app/retrieval/profiles.py`, `app/services/chat_service.py`):**
   - Two-level token budget estimation (`max_model_input_tokens=6000`, `max_context_tokens=3000`) accounting for prompts, history, separators, and XML tag escaping.
   - Dev-calibrated per-retriever `AbstentionProfileRegistry` rejecting cross-distribution threshold mismatches (dense cosine vs. RRF vs. BM25 vs. reranker sigmoid probabilities).
   - 5-class `CitationValidator` enforcement (`validly_cited`, `missing_citation`, `invalid_citation`, `explicit_abstention`, `empty_response`) with bounded max-1-call citation repair and fail-closed `insufficient_evidence` downgrade.
   - Deterministic `auto_language` / `vietnamese_en` / `english_hybrid_rerank` / `multilingual_dense` / `fast_bm25` routing with mixed Vietnamese–English and fallback handling.
4. **Scientific Evaluation & Hardening Suite (`app/evaluation/`, `scripts/`):**
   - Strictly paper-disjoint QASPER splits (`dev` 31 papers/75 Qs, `inspected_regression` 34 papers/100 Qs, `fresh_held_out` 36 papers/100 Qs; 0 overlap), R02 document-aware matching + novelty-gain deduplicated `Recall@K` / `nDCG@K` (`<= 1.0`), and 9-category strict vs. conditional QA scoring (`compute_strict_qa_metrics`).

---

## 4. Verified Experimental Results (All Pretrained Inference, Frozen `9d20019`)

### A. Fresh Held-Out QASPER Stage 1 Retrieval (`fresh_test.json`: `36` Papers, `80` Answerable Qs, R02 Rules)
- **Chunking Ablation (`dev.json`, `60` Answerable Qs, `BGE-M3` Dense):** `structure_512` lifted `Recall@5` from `0.6268` (`recursive_1000_200`, `1,751` chunks) to **`0.7636`** (`751` chunks, reducing unmatched gold spans `101 -> 65`).
- **Fresh Held-Out Retrieval (`fresh_test.json`, [`qasper_ablation_v2.md`](../reports/benchmarks/qasper_ablation_v2.md)):**
  - *Paper-Scoped `Recall@5` (`nDCG@5`):* `H0` (`MiniLM` recursive `1000/200`) = `0.4628` (`0.3048`) -> `A` (`MiniLM` `structure_512`) = `0.6294` (`0.3852`) -> `C_bm25_sparse` = `0.6956` (`0.3451`, `1.9 ms`) -> `D_bgem3_hybrid_rrf` = `0.7724` (`0.4081`) -> `E_bgem3_hybrid_rerank` = `0.7960` (`0.4280`, `2264.3 MB` peak VRAM) -> `B_bgem3_dense` = **`0.8016`** (`0.4546`).
  - *Corpus-Wide 34+ Papers (`Recall@5` / `MRR@5` / Wrong-Paper Filtered):* `H0` = `0.2211` / `0.3025` (`6`) -> `A` = `0.4250` / `0.4369` (`15`) -> `B` = `0.5829` / `0.4867` (`29`) -> `D` = `0.5286` / `0.4544` (`15`) -> **`E_bgem3_hybrid_rerank` = `0.6728` / `0.5842`** (`27`).

### B. Fresh Held-Out Live Strict QA (`fresh_test.json`, `100` Qs = `80/20`, `gemini-3.5-flash-lite`, `0` Failed Calls)
From [`strict_qa_v2.md`](../reports/benchmarks/strict_qa_v2.md) using `dev`-calibrated `min_false_abstention` thresholds:
- **`A_minilm_dense_baseline` (`0.1723`):** Strict F1 `0.1803`, Cond F1 `0.2404` (`60/80`), Abstention Acc `0.7800`, Unans F1 `0.6207`, False Abst `0.2500`, False Ans on Unans `0.1000`, Cit ID Validity/Coverage **`1.0000`**.
- **`D_bgem3_hybrid_rrf` (`0.0313`):** Strict F1 **`0.2318`** (`+28.6%` relative over `A`), Cond F1 **`0.2649`** (`70/80`), Abstention Acc **`0.8800`**, Unans F1 **`0.7500`**, False Abst **`0.1250`** (halved vs `A`), Cit ID Validity/Coverage **`1.0000`**.
- **`E_bgem3_hybrid_rerank` (`0.0073`):** Strict F1 `0.2279`, Cond F1 `0.2605` (`70/80`), Abstention Acc **`0.8800`**, Unans F1 **`0.7500`**, False Abst **`0.1250`**, Cit ID Validity/Coverage **`1.0000`** — while saving `6` LLM calls pre-generation (`94` vs `100` requests) and peaking at `2264.3 MB` VRAM.

### C. Offline Strict Regression, Real PDF E2E & Cross-Lingual VI -> EN
- **Offline Strict Re-Scoring on V1 (`test.json`, [`strict_qa_v2_regression.md`](../reports/benchmarks/strict_qa_v2_regression.md)):** Exposing dropped pre-abstentions lowered `A` F1 `0.1661 -> 0.1640` (`36.25%` false abstention) and `D` `0.1715 -> 0.1694` (`27.50%`), while `E` held `0.1749` (`20.00%` false abstention).
- **Real Scientific PDF E2E (`pdf_e2e_v2.md`):** On `lewis2020_rag.pdf` and `vaswani2017_attention.pdf`, `DoclingParser` extracted `152` blocks (`35` sections, `7` tables) and `129` blocks (`27` sections, `4` tables) vs `19` and `15` raw blocks via `PyPDFParser`; live FastAPI smoke test verified Docling + BGE-M3 + rerank + Gemini citations + cold subprocess restart recovery (`reports/validation/live_runtime_smoke.json`).
- **Cross-Lingual `VI -> EN` (`crosslingual_vi_en_v2.md`, `35` AI-authored Qs awaiting human review):** Paper-scoped `VI_B_bgem3_dense` jumped from `0.3284` (`MiniLM`) to **`0.8342` `Recall@5`** in `33.6 ms` (`0` translation tokens). On independent dev (`vi_dev_profile_eval.md`, `15` Qs), `1_bgem3_dense_raw_vi` hit **`0.9233` `Recall@5`** (`76.1 ms`).

---

## 5. Honest Negative Findings & Trade-Offs

- **Cross-Encoder Reranker Latency vs. Precision:** Adds `~970–1182 ms` mean latency (`P50 = 1167.2 ms` on `fresh_test` on RTX 3050 Laptop `4 GB` VRAM); worth enabling for corpus-wide search (`0.5286 -> 0.6728` Recall@5) or English QA, while skippable for low-latency BM25 (`1.7–1.9 ms`) or single-paper Vietnamese queries.
- **Zero-Shot Cross-Lingual Reranking Degradation:** Raw-Vietnamese `BAAI/bge-reranker-v2-m3` dropped paper-scoped `VI -> EN` Recall@5 (`0.8342 -> 0.6953` in `crosslingual_vi_en_v2.md`), whereas full EN translation before reranking recovered `0.8353` at `+7.9s` translation + `~704 ms` rerank latency.
- **Query Rewriting (`F11`) Negative Delta:** Single-call LLM query rewriting degraded paper-scoped `Recall@5` (`0.7269 -> 0.6496`, `+1448.5 ms`) due to title term dilution (`query_rewrite_delta.md`), remaining `ENABLE_QUERY_REWRITE=false` by default.
- **Known Limitations:** `qasper_vi_en.json` (`35/35`) and `fuzzy_match_audit.md` (`40/40`) remain `PENDING_HUMAN_REVIEW` (`F10 = PARTIAL`); local `OllamaLLMProvider` is tested via HTTP mocks (daemon not installed locally); remote GitHub Actions CI is configured (`ci.yml`) and passed locally in a clean CPU venv but has not yet executed remotely on GitHub; Docling cold-loads slowly and emits `document_title=null` on arXiv layouts classifying titles as section headers.

---

## 6. Key Source Links

- Retrieval & Reranking: [`app/retrieval/embeddings.py`](../app/retrieval/embeddings.py), [`app/retrieval/tokenizer.py`](../app/retrieval/tokenizer.py), [`app/retrieval/retrievers.py`](../app/retrieval/retrievers.py), [`app/retrieval/reranker.py`](../app/retrieval/reranker.py), [`app/retrieval/profiles.py`](../app/retrieval/profiles.py)
- Parsing, Chunking & Fingerprinting: [`app/parsers/docling_parser.py`](../app/parsers/docling_parser.py), [`app/chunking/structure_chunker.py`](../app/chunking/structure_chunker.py), [`app/core/index_fingerprint.py`](../app/core/index_fingerprint.py), [`app/services/document_service.py`](../app/services/document_service.py)
- Grounding, Abstention & Citation Enforcement: [`app/generation/context_builder.py`](../app/generation/context_builder.py), [`app/generation/abstention_profiles.py`](../app/generation/abstention_profiles.py), [`app/generation/citation_validator.py`](../app/generation/citation_validator.py), [`app/services/chat_service.py`](../app/services/chat_service.py)
- Evaluation Harness & Reports: [`app/evaluation/matching.py`](../app/evaluation/matching.py), [`app/evaluation/metrics.py`](../app/evaluation/metrics.py), [`app/evaluation/runner.py`](../app/evaluation/runner.py), [`app/evaluation/vi_audit.py`](../app/evaluation/vi_audit.py), [`reports/validation/validation_summary.md`](../reports/validation/validation_summary.md)

---

## 7. Evidence-Backed CV Bullet Points

*(Every metric and claim below uses only verified pretrained inference and repository checks; avoid overstating training, scale, or human verification.)*

- Upgraded an unvalidated FastAPI RAG prototype into an evidence-grounded Scientific Research Paper Assistant supporting English & Vietnamese queries via `Docling` layout parsing, `tiktoken` structure-aware chunking (`512` tok), isolated `BAAI/bge-m3` cosine collections (`ChromaDB`), scientific-tokenized `BM25` + RRF fusion, and PyTorch `fp16` `BAAI/bge-reranker-v2-m3` cross-encoder re-ranking within `2.26 GB` peak GPU VRAM.
- Engineered a QASPER v0.3 evaluation harness with paper-disjoint splits (`dev`/`regression`/`fresh_held_out`), document-aware block-provenance matching, novelty-gain deduplicated `nDCG@5`, and 9-category strict QA scoring; on an untouched 100-question held-out split (`36` papers, `gemini-3.5-flash-lite`), improved corpus-wide `Recall@5` from `0.4250` (`MiniLM`) to `0.6728` (`Hybrid+Rerank`), lifted strict answer F1 from `0.1803` to `0.2318` / `0.2279` (`Hybrid` / `+Rerank`), halved false abstentions (`25.0% -> 12.5%`), and maintained `100%` citation ID validity and coverage (`0` failed requests).
- Implemented cross-lingual `VI -> EN` retrieval (`0.8342` paper-scoped `Recall@5` on `BAAI/bge-m3` vs. `0.3284` `MiniLM`), deterministic 15-field SHA-256 index fingerprinting, per-document locking with SQLite/Chroma/BM25 consistency rollback, bounded single-attempt citation repair, and `77` fast unit/integration tests + `2` CUDA smoke checks (`ruff`-clean).
