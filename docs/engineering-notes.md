# Engineering Notes & Interview Preparation — PaperLens

This document maps core Retrieval-Augmented Generation (RAG), Information Retrieval, and PyTorch engineering concepts directly to their implementation in the PaperLens codebase.

---

## 1. Tokenization (NLP, Subword BPE vs. Scientific Lexical Tokenization)

PaperLens uses **three distinct tokenization layers**, each matched to its downstream task:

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
| PaperLens Code | `app/retrieval/retrievers.py`, `app/repositories/vector_store.py` | `app/retrieval/retrievers.py`, `app/repositories/bm25_store.py` |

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

PaperLens defends at three checkpoints (`app/generation/` & `app/services/chat_service.py`):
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

---

## 15. Strict Evaluation Denominators & Selective Risk (`R01`)

Implemented in `app/evaluation/metrics.py` (`OUTCOME_CATEGORIES`, `compute_strict_qa_metrics`) and `app/evaluation/runner.py` (`run_stage2_qa_for_config`):

- **Why Conditional-Only Metrics Mislead:** Excluding pre-generation abstentions, post-generation abstentions, missing/invalid citations, empty outputs, or HTTP `429`/`503` failures from answer F1/ROUGE-L hides system fragility. In `reports/benchmarks/qasper_ablation_v1.json`, `A` and `D` silently dropped pre-abstained answerable items (`79/80` denominators), masking `A`'s `36.25%` false-abstention rate inside conditional F1.
- **Strict vs. Conditional Separation:**
  - Every evaluation query maps into exactly one of **9 mutually exclusive `OUTCOME_CATEGORIES`**: `answerable_answered_correct`, `answerable_answered_incorrect`, `answerable_false_abstention`, `unanswerable_correct_abstention`, `unanswerable_false_answer`, `llm_request_failure`, `invalid_response`, `missing_citation`, and `invalid_citation`.
  - **Strict Token F1 / ROUGE-L / Exact Match** score `0.0` for false abstentions, missing/invalid citations, malformed responses, and LLM failures across the full eligible answerable population (`total_answerable`). **Conditional metrics** score only `validly_cited` non-abstained responses and report `conditional_answerable_count` explicitly.
  - LLM request failures never count toward abstention accuracy or correct abstentions (`request_success_rate` and `generation_failure_rate` track reliability separately).
- **Risk-Penalized Selective Utility:** Inside `evaluate_calibration_objectives()` (`app/generation/abstention_profiles.py`), naive `coverage * selective_accuracy` algebraically simplifies to `(answered / total) * (tp / answered) = tp / total`, making `threshold = -inf` artificially optimal regardless of false answers. Replacing that with risk-penalized selective utility `(tp - fp) / total` (alongside explicit `selective_risk = 1.0 - selective_accuracy`) forces threshold selection to trade off true answer coverage against false answers on unanswerables.

---

## 16. Document-Aware Evidence Matching & Novelty-Gain Metrics (`R02`)

Implemented in `app/evaluation/matching.py`, `app/evaluation/metrics.py` (`compute_retrieval_metrics`), and `app/evaluation/qasper.py`:

- **Preventing Cross-Paper False Positives:** During corpus-wide evaluation across dozens of papers, `match_chunk_to_evidence()` checks `resolve_document_paper_id(chunk, paper_id_map) == expected_paper_id` **before** running text alignment. Mismatched documents immediately return `wrong_paper=True` and accumulate zero evidence matches while incrementing `wrong_paper_candidates_filtered` diagnostics.
- **Hierarchical Alignment Priority:**
  1. `block_provenance`: Exact overlap between chunk `source_block_ids` (propagated through `StructureAwareTokenChunker` and `VectorStoreRepository`) and `map_evidence_to_block_ids(paper_doc, evidence_list)`.
  2. `exact_normalized`: Exact normalized string match.
  3. `substring`: Contiguous normalized substring containment (`>= 40` chars, rejecting generic short headings).
  4. `token_recall`: Fallback token-overlap recall (`>= 0.60`), flagging `ambiguous_indices` when evidence text is very short (`< 6` tokens) or multiple chunks match without uniqueness, and exporting a bounded sample to `reports/validation/fuzzy_match_audit.md` marked `PENDING_HUMAN_REVIEW`.
- **Novelty-Gain Deduplicated Retrieval Metrics:** Classic `sum(rel_i / log2(rank_i + 1))` can exceed `1.0` when `k` chunks cover overlapping windows of the **same** gold evidence passage (observed on `34/80` `A` and `42/80` `E` candidate lists in V1). `compute_retrieval_metrics()` grants gain only when a rank introduces at least one *previously unseen* evidence index (`seen_ev`) and computes `idcg` with one optimal rank per unique evidence span (`<= K`), guaranteeing `evidence_recall@k <= 1.0`, `novel_precision@k <= 1.0`, and `ndcg@k <= 1.0`, while separating **indexing coverage** (`evaluate_indexing_coverage`) from **top-K retrieval coverage**.

---

## 17. Fresh Held-Out Split Isolation & Freeze Protocol (`R03`)

Implemented in `app/evaluation/qasper.py` (`sample_qasper_subset`, `build_split_manifest`) and `scripts/prepare_qasper.py` / `scripts/run_benchmark_v2.py`:

- Because post-V1 error inspection of `test.json` motivated refinements to `AbstentionPolicy.is_llm_abstention()`, `data/qasper/splits/test.json` (`34` papers / `100` Qs) is preserved strictly as an **`inspected_regression`** set.
- `scripts/prepare_qasper.py` excludes all paper IDs and question IDs from `dev.json` (`31` papers / `75` Qs) and `test.json` when sampling `data/qasper/splits/fresh_test.json` (`36` papers / `100` Qs = `80` answerable / `20` unanswerable, seed `2026`), programmatically verifying `paper_overlap_verified_zero=true` and `question_id_overlap_verified_zero=true` in `reports/validation/qasper_split_manifest.json`.
- Prior to touching `fresh_test.json`, `scripts/run_benchmark_v2.py` freezes code revision (`git_commit_sha`), SHA-256 hashes of all splits and calibrated profiles, and 15-field `IndexConfigFingerprint`s into `reports/validation/benchmark_freeze_manifest.json`.

---

## 18. Distribution-Specific Runtime Abstention Profiles (`R04`)

Implemented in `app/generation/abstention_profiles.py` (`AbstentionProfile`, `AbstentionProfileRegistry`) and `configs/abstention_profiles.json`:

- Dense cosine (`[0, 1]`), RRF rank fusion (`[0, ~0.0328]`), sparse BM25 (unbounded TF-IDF), and cross-encoder sigmoid probabilities occupy incompatible numerical domains. Reusing one scalar `MIN_EVIDENCE_SCORE` silently corrupts abstention behavior whenever retrieval settings change.
- `AbstentionProfileRegistry.resolve()` verifies exact parameter compatibility (`embedding_model`, `retrieval_mode`, `chunking_strategy`, `chunk_tokens`, `chunk_overlap`, `reranker_enabled`, `reranker_model`, `rrf_k`/weights, `final_top_k`, `candidate_k`) before enabling a calibrated threshold, rejecting mismatched profiles with explicit diagnostics rather than failing silently.
- **Two-Stage Calibration Trade-off (`dev.json`, `75` Qs):** Selecting `min_false_abstention` (`false_abstention_rate <= 0.05` on dev) over `unanswerable_f1` sets conservative pre-generation floors (`0.0073` for `E_bgem3_hybrid_rerank`, `0.0313` for `D_bgem3_hybrid_rrf`, `0.4473` for `B_bgem3_dense`, `0.1723` for `A_minilm_dense_baseline`, `2.7900` for `C_bm25_sparse`), pruning clearly irrelevant retrieval hits without triggering `E`'s `21.7%` dev false-abstention penalty under `unanswerable_f1`, while leaving subtle within-paper gaps to the grounded LLM prompt.

---

## 19. Citation Enforcement, Bounded Repair & Context Budgeting (`R05`)

Implemented in `app/generation/citation_validator.py`, `app/generation/context_builder.py`, `app/generation/prompts.py`, and `app/services/chat_service.py`:

- **Classification & Enforcement:** `classify_response()` assigns every LLM completion to `validly_cited`, `missing_citation`, `invalid_citation`, `explicit_abstention`, or `empty_response`. Missing-citation or invalid-citation outputs are **never** returned as successful `type="rag"` grounded answers.
- **Bounded Repair (`<= 1` Call):** When `enable_citation_repair=True` and a completion lacks valid citations or invents out-of-range `[C#]` tags, `build_citation_repair_messages()` issues at most `max_citation_repair_attempts=1` repair pass constrained strictly to the original `<evidence>` tags. If repair still fails validation, `ChatService` downgrades cleanly to `type="insufficient_evidence"` with `abstained=True` and logs `citation_repair_attempted`, `citation_repair_succeeded`, latency, and tokens on `RetrievalTrace`.
- **Two-Level Token Budgeting:** `compute_available_evidence_budget()` subtracts `system_prompt`, `user_query`/`resolved_query`, `chat_history`, and a `64`-token safety margin from `max_model_input_tokens=6000` (capping evidence at `max_context_tokens=3000`), while `ContextBuilder.build()` accounts explicitly for `<evidence ...>` headers, metadata attributes, XML/bracket escaping overhead, and `\n\n` chunk separators using `cl100k_base` (documented as an estimation proxy since Gemini uses a separate proprietary tokenizer).

---

## 20. Deterministic Index Fingerprinting & Single-Process Consistency (`R06`)

Implemented in `app/core/index_fingerprint.py`, `app/repositories/vector_store.py`, `app/repositories/document_registry.py`, and `app/services/document_service.py`:

- `compute_index_fingerprint()` hashes a canonical JSON payload of all 15 index-affecting settings (`index_schema_version`, `parser_backend`, `parser_version`, `docling_enable_ocr`, `parser_fallback_to_pypdf`, `chunking_strategy`, `chunk_size`, `chunk_overlap`, `structure_chunk_tokens`, `structure_chunk_overlap_tokens`, `chunk_tokenizer`, `embedding_model_name`, `embedding_revision`, `embedding_dim`, `embedding_normalize`, `similarity_metric`, `sparse_tokenizer`) — excluding API keys and absolute local paths — into a 64-char SHA-256 digest surfaced on `/health` and collection names (`collection_name_for(..., config_fingerprint=...)`). Changing chunk size `512 -> 256` cleanly isolates indexes.
- **Safe Ingestion & Rollback:** `DocumentService.process_and_index()` guards duplicate `(content_hash, collection_name)` requests with a per-key `asyncio.Lock`, persists SQLite states (`pending` -> `completed` / `failed`), raises `422 DOCUMENT_PARSING_ERROR` if zero chunks are produced, purges existing Chroma + BM25 chunks before `force_reindex=true` replacement (preventing stale searchable fragments), and rolls back Chroma upserts if BM25 persistence fails. Legacy SQLite registries migrate non-destructively via `ALTER TABLE`, while pre-fingerprint collections require explicit re-upload/reindex recovery.

---

## 21. Language-Aware Retrieval Profiles (`R08`) & Dataset Audit (`R07`)

Implemented in `app/retrieval/profiles.py` and `app/evaluation/vi_audit.py`:

- `resolve_retrieval_profile()` provides deterministic, transparent profile routing across `english_hybrid_rerank`, `multilingual_dense`, `vietnamese_en`, `fast_bm25`, `auto_language`, and `custom` without LLM router overhead. Mixed Vietnamese–English queries (e.g., `"BGE-M3 và Cross-encoder... hoạt động như thế nào?"`) are detected as `vi` (`is_mixed_language=True`) via unambiguous Vietnamese diacritics + stopwords (`detect_query_language_hint()`), while unsupported scripts/languages fall back safely to `multilingual_dense` and very short ambiguous ASCII queries fall back to `english_hybrid_rerank`.
- Independent `qasper_vi_en_dev.json` (`15` dev-split Qs, `0` overlap) validation confirmed `vietnamese_en` (`BGE-M3` dense) achieved `0.9233` paper-scoped `Recall@5` in `76.1 ms` with `0` translation cost, outperforming translated hybrid+rerank (`0.8678`, `+7.9s` translation) in single-paper mode while cross-paper multi-document search remains an explicit accuracy–latency trade-off (`0.7344` vs `0.5067` corpus-wide).
- `audit_vi_en_dataset()` enforces QID/PID linkage, numeric consistency, English acronym preservation, negation polarity, and question-type consistency across all `35` questions in `reports/validation/vi_en_review_queue.md`, rejecting automated reviewer identities so only real human authorization updates `verification_status`.

---

## 22. CI Portability, Security Guardrails & Windows Runtime Behavior (`R09`)

- **Portable CI & Lockfile Discipline:** [.github/workflows/ci.yml](.github/workflows/ci.yml) installs CPU PyTorch (`https://download.pytorch.org/whl/cpu`) prior to `pip install -e ".[dev]"` so transitive dependencies (`docling`/`sentence-transformers`) do not swap PyTorch variants unexpectedly; `requirements.lock` explicitly documents Windows x64 + CUDA 12.4 scope with `; sys_platform == "win32"` on `pywin32` and no editable VCS URLs. Verified cleanly on a fresh temporary `.venv_clean_check` (`reports/validation/clean_env_check.json`).
- **API Input & Secret Hygiene:** `ChatRequest` (`app/schemas/request.py`) enforces `message <= 4000` chars, `top_k in [1, 50]`, `chat_history <= 20` turns (`ChatTurn.content <= 4000`), and JSON error handlers redact secrets/stack traces cleanly. Using `LLM_PROVIDER=openai_compatible` transmits retrieved document chunks to the external LLM endpoint (local privacy requires `LLM_PROVIDER=ollama`), while prompt framing mitigates indirect prompt injection as defense-in-depth rather than an absolute boundary.
- **Windows Chroma Handle Lifecycle:** Because `chromadb.PersistentClient` holds OS mmap handles on `data_level0.bin` until Python process exit on Windows, benchmark runners isolate index work directories per run/split rather than unlinking active Chroma dirs in-process, and `scripts/run_live_runtime_smoke.py` verifies real index persistence cleanly across separate cold OS subprocess restarts.
