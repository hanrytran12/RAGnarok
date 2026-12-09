# Engineering Notes & Interview Preparation — RAGnarok

This document maps core Retrieval-Augmented Generation (RAG), Information Retrieval, and PyTorch engineering concepts directly to their implementation in the RAGnarok codebase.

---

## 1. Tokenization (NLP, Subword BPE vs. Scientific Lexical Tokenization)

RAGnarok uses **three distinct tokenization layers**, each matched to its downstream task:

- **Token-budgeted chunking & context accounting (`tiktoken` `cl100k_base`)**:
  - `StructureAwareTokenChunker._encode()` in `app/chunking/structure_chunker.py` and `ContextBuilder._count_tokens()` in `app/generation/context_builder.py` use byte-pair encoding (`cl100k_base`) with `disallowed_special=()`. Passing `disallowed_special=()` prevents crashes when scientific papers discuss special token literals like `<|endoftext|>`.
- **Dense Transformer & Cross-Encoder subword tokenization (`SentencePiece` / WordPiece)**:
  - `SentenceTransformerEmbeddingProvider` (`app/retrieval/embeddings.py`) and `CrossEncoderReranker` (`app/retrieval/reranker.py`) rely on `AutoTokenizer` (XLM-RoBERTa Unigram/SentencePiece for `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3`; WordPiece for `all-MiniLM-L6-v2`). Subword splitting handles out-of-vocabulary terms and cross-lingual morphology across English and Vietnamese.
- **Scientific lexical tokenization (`scientific_tokenize`)**:
  - Implemented in `app/retrieval/tokenizer.py` using the regex `r"[^\W_]+(?:[-.@][^\W_]+)*"` (`re.UNICODE`). Standard whitespace/punctuation splitting breaks identifiers such as `BGE-M3`, `all-MiniLM-L6-v2`, `F1-score`, `v0.3`, `GPT-4o`, and `nDCG@5` into generic fragments. Preserving internal `-`, `.`, and `@` inside alphanumeric spans retains exact model, dataset, version, and metric tokens while preserving Vietnamese diacritic characters.

---

## 2. Embeddings (Dense Semantic Representation)

- Implemented in `app/retrieval/embeddings.py` (`SentenceTransformerEmbeddingProvider`) and wrapped by `app/services/embedding_service.py`.
- A bi-encoder maps a passage $p$ or query $q$ independently into a fixed-dimensional vector $v \in \mathbb{R}^d$ via transformer encoding + pooling + $L_2$ normalization (`normalize_embeddings=True`).
- **Baseline (`all-MiniLM-L6-v2`, 384d)**: Fast English-oriented 6-layer MiniLM model; weak on Vietnamese-to-English semantic alignment.
- **Primary (`BAAI/bge-m3`, 1024d)**: XLM-RoBERTa-based multilingual encoder supporting 100+ languages and up to 8192 tokens, enabling cross-lingual retrieval (Vietnamese queries matching English scientific passages).
- **Collection Isolation**: Mixing 384d and 1024d embeddings in one vector store fails or corrupts distances. `collection_name_for(embedding_model, expected_dim, chunking_strategy)` in `app/repositories/vector_store.py` isolates Chroma collections deterministically, and `VectorStoreRepository` enforces `expected_dim` via `EmbeddingMismatchError`.

---

## 3. Cosine Similarity vs. Distance Metrics

- For $L_2$-normalized vectors ($\|u\|_2 = \|v\|_2 = 1$), cosine similarity equals the dot product:
  $$\text{sim}_{\cos}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = u \cdot v \in [-1, 1]$$
- ChromaDB's `hnsw:space="cosine"` returns **cosine distance** $d = 1 - \text{sim}_{\cos}(u, v) \in [0, 2]$, where **smaller is closer**.
- The original prototype (`app/services/chat_service.py` pre-upgrade) called a relevance-score wrapper (`higher = better`) yet filtered with `distance < threshold` (`smaller = better`).
- The upgraded `VectorStoreRepository.search()` (`app/repositories/vector_store.py`) configures `metadata={"hnsw:space": "cosine"}` explicitly and converts $s = 1.0 - d$ so `dense_score` monotonically represents cosine similarity (`higher = more similar`).

---

## 4. Dense vs. Sparse Retrieval

| Dimension | Dense (`DenseRetriever`) | Sparse (`SparseBM25Retriever`) |
|---|---|---|
| Representation | Learned semantic vectors ($\mathbb{R}^{384}$ / $\mathbb{R}^{1024}$) | High-dimensional bag-of-words term weights |
| Strengths | Paraphrases, synonyms, cross-lingual VI→EN queries | Exact acronyms, model names (`Qwen3-8B`), numbers, rare terms |
| Weaknesses | Can blur exact identifiers or rare out-of-domain tokens | Zero recall when vocabulary does not overlap (e.g., VI→EN without translation) |
| RAGnarok Code | `app/retrieval/retrievers.py`, `app/repositories/vector_store.py` | `app/retrieval/retrievers.py`, `app/repositories/bm25_store.py` |

---

## 5. BM25 (Best Matching 25) & Small-Corpus Edge Case

- Implemented in `app/repositories/bm25_store.py` (`BM25IndexRepository`, `_NonNegativeBM25Okapi`).
- Standard BM25 scores a document $D$ against query $Q$:
  $$\text{BM25}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- **Single-Paper Scope Pitfall**: Classic Robertson–Sparck Jones $\text{IDF}(t) = \ln \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}$ turns zero or negative whenever $\text{df}(t) \ge N / 2$ (which happens frequently when scoping search to a single short paper with $N=1$ or $N=2$ chunks).
- **Fix in `_NonNegativeBM25Okapi`**: Uses the non-negative Lucene IDF formula $\ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$, ensuring strictly positive weights even for $N=1, \text{df}=1$, and returns `[]` safely when the index or scoped document is empty.
- Persists chunks in JSON alongside ChromaDB sharing exact `chunk_id` keys so hybrid fusion aligns identically.

---

## 6. Reciprocal Rank Fusion (RRF)

- Implemented in `reciprocal_rank_fusion()` and `HybridRRFRetriever` (`app/retrieval/retrievers.py`).
- Raw cosine similarities ($\approx [0.2, 0.9]$) and unbounded BM25 scores ($\approx [0, 30+]$) live on incompatible scales and cannot be summed directly without distribution-sensitive calibration.
- RRF merges candidate rankings purely by rank position $r_i(c)$:
  $$\text{RRF}(c) = \sum_{i \in \{\text{dense}, \text{sparse}\}} \frac{w_i}{k_{\text{rrf}} + r_i(c)}, \quad k_{\text{rrf}} = 60$$
- The smoothing constant $k_{\text{rrf}} = 60$ dampens top-rank spikes while rewarding chunks retrieved near the top of **both** dense and sparse lists.
- Every fused `RetrievedChunk` retains `dense_score`, `dense_rank`, `sparse_score`, `sparse_rank`, `rrf_score`, and `rrf_rank` for diagnostics and ablation analysis.

---

## 7. Bi-Encoder vs. Cross-Encoder

- **Bi-Encoder (`SentenceTransformerEmbeddingProvider`)**: Encodes query and all $N$ chunks independently: $O(N)$ offline indexing + $O(1)$ query encoding + sub-millisecond ANN vector lookup. Cannot compute token-level cross-attention between query tokens and document tokens.
- **Cross-Encoder (`CrossEncoderReranker`, `app/retrieval/reranker.py`)**: Concatenates `[CLS] query [SEP] chunk [SEP]` and runs full self-attention jointly across query and passage tokens, yielding higher-precision relevance logits at $O(K)$ forward passes per query (where $K \approx 20$).
- **Two-Stage Architecture**: First-stage hybrid retrieval narrows thousands of chunks down to $K \le 20$ candidates in milliseconds; second-stage `BAAI/bge-reranker-v2-m3` re-ranks those candidates down to `top_k=5`.

---

## 8. Transformer Inference Internals

`CrossEncoderReranker.rerank()` (`app/retrieval/reranker.py`) explicitly implements the Hugging Face PyTorch inference loop instead of hiding it:
1. **Pair construction**: Builds `(query, chunk.text)` pairs in mini-batches of `batch_size`.
2. **Tokenization & attention masks**: Calls `AutoTokenizer` with `padding=True`, `truncation=True`, `max_length=512`, `return_tensors="pt"`, producing padded `input_ids` and binary `attention_mask` tensors so padding tokens receive $-\infty$ attention bias before softmax.
3. **Device placement & evaluation mode**: Calls `model.eval()` (disabling dropout) and moves input tensors onto `self.device` (`cuda` or `cpu`).
4. **No-gradient forward pass & logit mapping**: Runs `with torch.inference_mode():` and maps raw classification logits through `torch.sigmoid(logits.float())` to bounded `(0, 1)` scores.

---

## 9. PyTorch Inference Optimization (4 GB VRAM Constraints)

Targeting an NVIDIA RTX 3050 Laptop (4 GB VRAM):
- **Half-precision (`fp16`)**: `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` (~568M parameters each) require ~2.2 GB each in `fp32` (overflowing 4 GB if co-loaded or batched). Loading with `dtype=torch.float16` on CUDA halves weight memory to ~1.1 GB each while preserving ranking quality.
- **`torch.inference_mode()`**: Faster and lower-overhead than `torch.no_grad()` because it disables both autograd tracking and view-version counting.
- **Micro-batching (`batch_size=8`, `max_length=512`)**: Caps peak activation memory during self-attention ($O(B \cdot L^2)$) inside 4 GB VRAM.
- **Sequential `.unload()` + Two-Stage Benchmark**: Both `SentenceTransformerEmbeddingProvider.unload()` and `CrossEncoderReranker.unload()` release references, call `gc.collect()`, and run `torch.cuda.empty_cache()` so benchmark stages never contend for VRAM.

---

## 10. Scientific Document Intelligence & Structure-Aware Chunking

- **Parsing (`app/parsers/`)**: `DoclingParser` (`do_ocr=False` to avoid pointless OCR latency on digital PDFs) preserves multi-column reading order, title, abstract, nested section paths, Markdown tables, figure captions, formulas, and 1-based `SourceLocation` page spans, while `PyPDFParser` provides a zero-dependency baseline and automatic fallback when Docling raises an error (`parser_type="pypdf_fallback"` + warning).
- **Chunking (`app/chunking/structure_chunker.py`)**: `StructureAwareTokenChunker` groups blocks strictly within identical `section_path` tuples (never merging unrelated sections across headings), keeps tables/captions/formulas atomic where possible, token-splits oversized sections with sliding token overlap (`cl100k_base`), and generates deterministic SHA-256 `chunk_id`s alongside all 10 required metadata fields (`document_id`, `chunk_id`, `document_title`, `section_path`, `page_start`, `page_end`, `block_type`, `token_count`, `source_filename`, `parser_type`).

---

## 11. RAG Grounding & Context Construction

- **Context Construction (`app/generation/context_builder.py`)**: Deduplicates retrieved chunks by `chunk_id` and normalized-text hash, preserves rank priority, enforces `max_context_tokens`, and wraps each passage in `<evidence id="C1" ...>...</evidence>` metadata envelopes.
- **Prompting (`app/generation/prompts.py`)**: Instructs the LLM to treat `<evidence>` strictly as **untrusted data** (mitigating indirect prompt injection inside PDFs), separate facts from interpretation, avoid inventing metrics/citations, match the user's language (Vietnamese or English), and emit `INSUFFICIENT_EVIDENCE:` when support is missing.

---

## 12. Retrieval Evaluation Metrics

Implemented in `app/evaluation/metrics.py` and `app/evaluation/matching.py`:
- **Evidence Matching**: Bridges QASPER paragraph-level evidence annotations to arbitrary chunk boundaries via normalized substring containment ($\ge 40$ chars) or token recall ($\ge 0.60$), tracking unmatched gold evidence transparently.
- **HitRate@K**: Fraction of queries with $\ge 1$ matching chunk in top $K$.
- **Recall@K**: Fraction of distinct annotated gold evidence passages covered by top $K$ chunks.
- **Precision@K**: Fraction of top $K$ retrieved slots matching at least one gold passage.
- **MRR@K (Mean Reciprocal Rank)**: Average of $1 / \text{rank}_1$ for the first relevant chunk within top $K$.
- **nDCG@K**: Discounted cumulative gain $\sum_{i=1}^K \frac{\text{rel}_i}{\log_2(i+1)}$ normalized by $\text{IDCG}@K$, rewarding systems that place relevant passages at rank 1 rather than rank 5.
- **QA & Abstention Metrics**: Citation tags `[C\d+]` are stripped before computing QASPER Token F1, ROUGE-L, and Exact Match; unanswerable detection is scored via accuracy, precision, recall, F1, and false-abstention rate.

---

## 13. Hallucination Mitigation & Citation Limitations

RAGnarok defends at three checkpoints (`app/generation/` & `app/services/chat_service.py`):
1. **Pre-generation Abstention (`AbstentionPolicy`)**: Empty retrieval or top scores below the QASPER-dev-calibrated threshold trigger `abstained=True` (`type="insufficient_evidence"`) without invoking the LLM.
2. **Post-generation Abstention Detection**: Recognizes `INSUFFICIENT_EVIDENCE:` responses from the LLM.
3. **Citation ID Validation (`CitationValidator`)**: Extracts inline `[C#]` markers and partitions them into `valid_ids` (resolved to `Citation` provenance) vs. `invalid_ids` (hallucinated markers not supplied in context).
- **Important Engineering Distinction**: Citation ID validity verifies **referential integrity** (that `[C1]` existed in the prompt), NOT **factual entailment** (that `[C1]` logically proves the claim). Verifying claim-level entailment requires NLI / manual faithfulness auditing (`reports/benchmarks/manual_faithfulness_audit.md`).

---

## 14. Latency vs. Accuracy Trade-offs

- **Indexing & Storage**: Switching from `all-MiniLM-L6-v2` (384d) to `BAAI/bge-m3` (1024d) increases embedding compute, memory footprint, and Chroma index size by $\sim 2.7\times$, in exchange for multilingual (VI→EN) capability and stronger semantic retrieval.
- **Hybrid RRF**: Adds negligible BM25 latency (a few milliseconds in Python over local chunks) on top of dense search while rescuing exact identifier queries (`Qwen3`, `F1-score`, dataset versions).
- **Cross-Encoder Reranking**: Adds $O(K)$ transformer forward passes per query (controlled by `reranker_enabled`, `dense_top_k`/`sparse_top_k`, `max_length=512`, `fp16`), creating an explicit knob between response time and top-rank precision.
- **Optional Query Translation / Rewriting (F10/F11)**: Trades an extra LLM round-trip for lexical alignment (`app/retrieval/query_translation.py`: `QueryTranslator` + `HybridRRFRetriever.retrieve_with_queries`) or conversational coreference resolution (`app/generation/query_rewriter.py`: single-call JSON `QueryRewriter`); both default to disabled unless empirically justified.
