from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel

from app.chunking.recursive_chunker import RecursiveCharacterChunker
from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import Settings, get_settings
from app.core.exceptions import LLMProviderError
from app.core.logging import get_logger
from app.domain.models import DocumentChunk, RetrievedChunk
from app.evaluation.matching import (
    evaluate_indexing_coverage,
    match_chunk_to_evidence,
)
from app.evaluation.metrics import (
    compute_answer_metrics,
    compute_latency_summary,
    compute_retrieval_metrics,
    compute_strict_qa_metrics,
)
from app.evaluation.qasper import (
    QasperDatasetSplit,
    QasperQuestion,
    map_evidence_to_block_ids,
    qasper_paper_to_parsed_document,
)
from app.generation.abstention import AbstentionPolicy, calibrate_threshold
from app.generation.citation_validator import CitationValidator
from app.generation.context_builder import ContextBuilder
from app.generation.prompts import build_grounded_messages
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.vector_store import VectorStoreRepository, collection_name_for
from app.retrieval.embeddings import SentenceTransformerEmbeddingProvider
from app.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from app.retrieval.retrievers import (
    DenseRetriever,
    HybridRRFRetriever,
    SparseBM25Retriever,
)
from app.services.llm_provider import BaseLLMProvider, LLMResponse

logger = get_logger(__name__)


class ChunkingSpec(BaseModel):
    name: str
    strategy: Literal["recursive", "structure_aware"] = "structure_aware"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    chunk_tokens: int = 512
    overlap_tokens: int = 64


class AblationExperimentConfig(BaseModel):
    name: str
    retrieval_mode: Literal["dense", "sparse", "hybrid"]
    embedding_model: str | None = None
    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rrf_k: int = 60
    dense_top_k: int = 20
    sparse_top_k: int = 20
    batch_size: int = 8
    use_fp16: bool = True
    run_stage2_qa: bool = False


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _process_rss_mb() -> float | None:
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        return round(proc.memory_info().rss / (1024**2), 2)
    except (ImportError, OSError):
        return None


def _collect_environment_snapshot(settings: Settings) -> dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "cpu_count": os.cpu_count(),
        "embedding_batch_size": settings.embedding_batch_size,
        "reranker_max_length": settings.reranker_max_length,
    }


def _build_chunker(spec: ChunkingSpec):
    if spec.strategy == "recursive":
        return RecursiveCharacterChunker(
            chunk_size=spec.chunk_size, chunk_overlap=spec.chunk_overlap
        )
    return StructureAwareTokenChunker(
        chunk_tokens=spec.chunk_tokens, overlap_tokens=spec.overlap_tokens
    )


def _build_retriever(
    cfg: AblationExperimentConfig,
    embedder: Any | None,
    vstore: VectorStoreRepository | None,
    bstore: BM25IndexRepository | None,
) -> Any:
    need_dense = cfg.retrieval_mode in {"dense", "hybrid"}
    need_sparse = cfg.retrieval_mode in {"sparse", "hybrid"}
    dense_ret = DenseRetriever(embedder, vstore) if (need_dense and vstore is not None) else None
    sparse_ret = SparseBM25Retriever(bstore) if (need_sparse and bstore is not None) else None
    if cfg.retrieval_mode == "dense":
        return dense_ret
    if cfg.retrieval_mode == "sparse":
        return sparse_ret
    assert dense_ret is not None and sparse_ret is not None
    return HybridRRFRetriever(
        dense_retriever=dense_ret,
        sparse_retriever=sparse_ret,
        mode="hybrid",
        rrf_k=cfg.rrf_k,
        dense_top_k=cfg.dense_top_k,
        sparse_top_k=cfg.sparse_top_k,
    )


def _chunk_split(
    split: QasperDatasetSplit, spec: ChunkingSpec
) -> tuple[list[DocumentChunk], dict[str, list[DocumentChunk]]]:
    chunker = _build_chunker(spec)
    all_chunks: list[DocumentChunk] = []
    by_paper: dict[str, list[DocumentChunk]] = {}
    for pid in split.paper_ids:
        parsed = qasper_paper_to_parsed_document(split.papers[pid], paper_id=pid)
        chunks = chunker.chunk(parsed)
        by_paper[pid] = chunks
        all_chunks.extend(chunks)
    return all_chunks, by_paper


def _aggregate_retrieval_metrics(
    per_query_metrics: list[dict[str, float]],
) -> dict[str, float]:
    if not per_query_metrics:
        return {}
    keys = per_query_metrics[0].keys()
    return {
        k: round(sum(row[k] for row in per_query_metrics) / len(per_query_metrics), 4)
        for k in keys
    }


def _evaluate_candidates_against_qasper(
    questions: list[QasperQuestion],
    candidates_by_qid: dict[str, list[RetrievedChunk]],
    ks: tuple[int, ...] = (1, 3, 5),
    *,
    split: QasperDatasetSplit | None = None,
    paper_id_map: dict[str, str] | None = None,
    indexed_chunks_by_paper: dict[str, list[DocumentChunk]] | None = None,
    max_audit_samples: int = 40,
) -> tuple[dict[str, float], dict[str, Any]]:
    answerable_rows: list[dict[str, float]] = []
    total_gold = 0
    total_matched_in_top_k = 0
    total_indexed_matched = 0
    wrong_paper_filtered = 0
    ambiguous_match_count = 0
    method_counts: dict[str, int] = {}
    fuzzy_audit_samples: list[dict[str, Any]] = []
    max_k = max(ks) if ks else 5
    parsed_docs_cache: dict[str, Any] = {}

    for q in questions:
        if q.unanswerable or not q.annotated_evidence:
            continue

        evidence_block_map: dict[int, set[str]] | None = None
        if split is not None and q.paper_id in split.papers:
            if q.paper_id not in parsed_docs_cache:
                parsed_docs_cache[q.paper_id] = qasper_paper_to_parsed_document(
                    split.papers[q.paper_id], paper_id=q.paper_id
                )
            evidence_block_map = map_evidence_to_block_ids(
                parsed_docs_cache[q.paper_id], q.annotated_evidence
            )

        cands = candidates_by_qid.get(q.question_id, [])
        ranked_matches: list[set[int]] = []
        unique_covered: set[int] = set()

        for cand in cands:
            detail = match_chunk_to_evidence(
                cand.chunk,
                q.paper_id,
                q.annotated_evidence,
                paper_id_map=paper_id_map,
                evidence_block_map=evidence_block_map,
            )
            if detail.wrong_paper:
                wrong_paper_filtered += 1
                ranked_matches.append(set())
                continue
            ranked_matches.append(detail.matched_indices)
            unique_covered.update(detail.matched_indices)
            ambiguous_match_count += len(detail.ambiguous_indices)
            for ev_idx, method in detail.match_methods.items():
                method_counts[method] = method_counts.get(method, 0) + 1
                if method in {"substring", "token_recall"} and len(fuzzy_audit_samples) < max_audit_samples:
                    fuzzy_audit_samples.append(
                        {
                            "question_id": q.question_id,
                            "paper_id": q.paper_id,
                            "method": method,
                            "ambiguous": ev_idx in detail.ambiguous_indices,
                            "evidence": q.annotated_evidence[ev_idx],
                            "chunk_preview": cand.chunk.text[:220],
                        }
                    )

        row = compute_retrieval_metrics(
            ranked_matches[:max_k], total_relevant=len(q.annotated_evidence), ks=ks
        )
        answerable_rows.append(row)

        top_unique_covered: set[int] = set()
        for m in ranked_matches[:max_k]:
            top_unique_covered.update(m)

        total_gold += len(q.annotated_evidence)
        total_matched_in_top_k += len(top_unique_covered)

        if indexed_chunks_by_paper is not None:
            paper_chunks = indexed_chunks_by_paper.get(q.paper_id, [])
            idx_cov = evaluate_indexing_coverage(
                paper_chunks,
                q.paper_id,
                q.annotated_evidence,
                paper_id_map=paper_id_map,
                evidence_block_map=evidence_block_map,
            )
            total_indexed_matched += len(idx_cov.matched_indices)

    summary = _aggregate_retrieval_metrics(answerable_rows)
    coverage_stats: dict[str, Any] = {
        "answerable_questions_evaluated": len(answerable_rows),
        "total_gold_evidence_passages": total_gold,
        "matched_gold_evidence_in_top_k": total_matched_in_top_k,
        "unmatched_gold_evidence_in_top_k": total_gold - total_matched_in_top_k,
        "gold_evidence_coverage_rate": (
            round(total_matched_in_top_k / total_gold, 4) if total_gold > 0 else 0.0
        ),
        "wrong_paper_candidates_filtered": wrong_paper_filtered,
        "ambiguous_evidence_matches": ambiguous_match_count,
        "match_method_counts": method_counts,
        "fuzzy_audit_samples": fuzzy_audit_samples,
    }
    if indexed_chunks_by_paper is not None:
        coverage_stats["indexing_matched_gold_evidence"] = total_indexed_matched
        coverage_stats["indexing_gold_evidence_coverage_rate"] = (
            round(total_indexed_matched / total_gold, 4) if total_gold > 0 else 0.0
        )
    return summary, coverage_stats


class BenchmarkRunner:
    """Two-stage VRAM-safe benchmark harness for chunking, retrieval ablation, and QA."""

    def __init__(
        self,
        *,
        work_dir: str | Path = "data/benchmark_indexes",
        embedding_factory: Callable[..., Any] | None = None,
        reranker_factory: Callable[..., Any] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.apply_cache_env()
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._embedding_factory = embedding_factory or (
            lambda model_name, **kw: SentenceTransformerEmbeddingProvider(
                model_name, settings=self.settings, **kw
            )
        )
        self._reranker_factory = reranker_factory or (
            lambda model_name, **kw: CrossEncoderReranker(
                model_name, settings=self.settings, **kw
            )
        )

    def _build_indexes(
        self,
        *,
        split_label: str,
        chunks: list[DocumentChunk],
        chunking_name: str,
        embedder: Any | None,
        build_dense: bool,
        build_sparse: bool,
    ) -> tuple[VectorStoreRepository | None, BM25IndexRepository | None, dict[str, Any]]:
        exp_dir = self.work_dir / split_label / chunking_name
        vstore: VectorStoreRepository | None = None
        bstore: BM25IndexRepository | None = None
        stats: dict[str, Any] = {
            "num_chunks": len(chunks),
            "indexing_duration_s": 0.0,
            "embedding_duration_s": 0.0,
            "index_size_bytes": 0,
        }

        if build_sparse:
            bm25_dir = exp_dir / "bm25"
            if bm25_dir.exists():
                shutil.rmtree(bm25_dir)
            t0 = time.perf_counter()
            bstore = BM25IndexRepository(bm25_dir, collection_name=chunking_name)
            bstore.add_chunks(chunks)
            stats["indexing_duration_s"] += round(time.perf_counter() - t0, 3)
            stats["index_size_bytes"] += _dir_size_bytes(bm25_dir)

        if build_dense and embedder is not None:
            col_name = collection_name_for(
                embedder.model_name, embedder.dimension, chunking_name
            )
            chroma_dir = exp_dir / "chroma" / col_name
            if chroma_dir.exists():
                shutil.rmtree(chroma_dir)
            t_emb0 = time.perf_counter()
            vectors = embedder.embed_documents([c.text for c in chunks])
            emb_elapsed = time.perf_counter() - t_emb0
            t_idx0 = time.perf_counter()
            vstore = VectorStoreRepository(
                chroma_dir,
                collection_name=col_name,
                expected_dim=embedder.dimension,
                embedding_model=embedder.model_name,
            )
            # Chroma batches cleanly in chunks of 500
            for start in range(0, len(chunks), 500):
                vstore.add_chunks(
                    chunks[start : start + 500], vectors[start : start + 500]
                )
            idx_elapsed = time.perf_counter() - t_idx0
            stats["embedding_duration_s"] = round(emb_elapsed, 3)
            stats["indexing_duration_s"] = round(
                stats["indexing_duration_s"] + emb_elapsed + idx_elapsed, 3
            )
            stats["index_size_bytes"] += _dir_size_bytes(chroma_dir)

        return vstore, bstore, stats

    def _run_queries(
        self,
        *,
        questions: list[QasperQuestion],
        retriever: Any,
        reranker: Any,
        candidate_k: int,
        final_top_k: int,
        paper_scoped: bool,
    ) -> tuple[dict[str, list[RetrievedChunk]], dict[str, Any]]:
        candidates_by_qid: dict[str, list[RetrievedChunk]] = {}
        cold_ms: float | None = None
        warmed_total_ms: list[float] = []
        retrieval_latencies_ms: list[float] = []
        rerank_latencies_ms: list[float] = []

        for idx, q in enumerate(questions):
            query_text = (
                q.question
                if (paper_scoped or not q.paper_title)
                else f"{q.paper_title}: {q.question}"
            )
            doc_filter = q.paper_id if paper_scoped else None

            t0 = time.perf_counter()
            t_ret0 = time.perf_counter()
            raw_cands = retriever.retrieve(query_text, candidate_k, document_id=doc_filter)
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0

            final_cands, rr_ms = reranker.rerank(
                query_text, raw_cands, top_k=final_top_k
            )
            total_ms = (time.perf_counter() - t0) * 1000.0

            candidates_by_qid[q.question_id] = final_cands
            retrieval_latencies_ms.append(ret_ms)
            rerank_latencies_ms.append(rr_ms)
            if idx == 0:
                cold_ms = total_ms
            else:
                warmed_total_ms.append(total_ms)

        latency_stats = {
            "cold_first_query_ms": round(cold_ms or 0.0, 2),
            "warmed_total_latency": compute_latency_summary(warmed_total_ms),
            "retrieval_latency": compute_latency_summary(retrieval_latencies_ms),
            "rerank_latency": compute_latency_summary(rerank_latencies_ms),
        }
        return candidates_by_qid, latency_stats

    def run_chunking_study(
        self,
        *,
        dev_split: QasperDatasetSplit,
        chunking_specs: list[ChunkingSpec] | None = None,
        embedding_model: str = "BAAI/bge-m3",
        final_top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], ChunkingSpec]:
        specs = chunking_specs or [
            ChunkingSpec(name="recursive_1000_200", strategy="recursive", chunk_size=1000, chunk_overlap=200),
            ChunkingSpec(name="structure_256", strategy="structure_aware", chunk_tokens=256, overlap_tokens=32),
            ChunkingSpec(name="structure_512", strategy="structure_aware", chunk_tokens=512, overlap_tokens=64),
        ]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        embedder = self._embedding_factory(
            embedding_model,
            device=self.settings.embedding_device,
            batch_size=self.settings.embedding_batch_size,
            use_fp16=self.settings.embedding_use_fp16,
        )
        # Warm embedding load before indexing loop
        _ = embedder.embed_query("warmup")

        results: list[dict[str, Any]] = []
        best_spec = specs[0]
        best_score = (-1.0, -1.0)
        noop = NoOpReranker()

        try:
            for spec in specs:
                chunks, by_paper = _chunk_split(dev_split, spec)
                vstore, _, idx_stats = self._build_indexes(
                    split_label="dev_chunking",
                    chunks=chunks,
                    chunking_name=spec.name,
                    embedder=embedder,
                    build_dense=True,
                    build_sparse=False,
                )
                assert vstore is not None
                retriever = DenseRetriever(embedder, vstore)
                cands, lat_stats = self._run_queries(
                    questions=dev_split.questions,
                    retriever=retriever,
                    reranker=noop,
                    candidate_k=final_top_k,
                    final_top_k=final_top_k,
                    paper_scoped=True,
                )
                eval_ks = tuple(k for k in (1, 3, 5, 10) if k <= final_top_k) or (final_top_k,)
                metrics, cov = _evaluate_candidates_against_qasper(
                    dev_split.questions,
                    cands,
                    ks=eval_ks,
                    split=dev_split,
                    indexed_chunks_by_paper=by_paper,
                )
                entry = {
                    "chunking_name": spec.name,
                    "config": spec.model_dump(),
                    "index_stats": idx_stats,
                    "metrics": metrics,
                    "evidence_coverage": cov,
                    "latency": lat_stats,
                }
                results.append(entry)
                score_tuple = (
                    metrics.get("mrr@5", 0.0),
                    metrics.get("recall@5", 0.0),
                )
                if score_tuple > best_score:
                    best_score = score_tuple
                    best_spec = spec
        finally:
            embedder.unload()

        return results, best_spec

    def run_stage1_suite(
        self,
        *,
        dev_split: QasperDatasetSplit,
        test_split: QasperDatasetSplit,
        ablation_configs: list[AblationExperimentConfig],
        chunking_spec: ChunkingSpec | None = None,
        final_top_k: int = 5,
        run_chunking_study: bool = True,
    ) -> dict[str, Any]:
        chunking_results: list[dict[str, Any]] = []
        selected_chunking = chunking_spec or ChunkingSpec(
            name="structure_512",
            strategy="structure_aware",
            chunk_tokens=512,
            overlap_tokens=64,
        )

        if run_chunking_study:
            chunking_results, selected_chunking = self.run_chunking_study(
                dev_split=dev_split, final_top_k=final_top_k
            )

        dev_chunks, _ = _chunk_split(dev_split, selected_chunking)
        test_chunks, test_chunks_by_paper = _chunk_split(test_split, selected_chunking)

        # Group configs by embedding_model to share indexes and avoid VRAM thrashing
        embedder_cache: dict[str, Any] = {}
        dev_stores: dict[str, tuple[VectorStoreRepository | None, BM25IndexRepository | None, dict[str, Any]]] = {}
        test_stores: dict[str, tuple[VectorStoreRepository | None, BM25IndexRepository | None, dict[str, Any]]] = {}

        ablation_results: dict[str, Any] = {}
        stage1_candidates: dict[str, dict[str, list[dict[str, Any]]]] = {}

        for cfg in ablation_configs:
            logger.info("Running Stage 1 evaluation for %s", cfg.name)

            need_dense = cfg.retrieval_mode in {"dense", "hybrid"}
            emb_key = cfg.embedding_model or "__sparse_only__"

            # Unload previous distinct embedder before resetting CUDA peak stats
            for existing_key in list(embedder_cache.keys()):
                if existing_key != emb_key:
                    embedder_cache.pop(existing_key).unload()

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            embedder = None
            if need_dense:
                assert cfg.embedding_model is not None
                if emb_key not in embedder_cache:
                    embedder_cache[emb_key] = self._embedding_factory(
                        cfg.embedding_model,
                        device=self.settings.embedding_device,
                        batch_size=cfg.batch_size,
                        use_fp16=cfg.use_fp16,
                    )
                embedder = embedder_cache[emb_key]

            if emb_key not in dev_stores:
                dev_stores[emb_key] = self._build_indexes(
                    split_label="dev",
                    chunks=dev_chunks,
                    chunking_name=f"{selected_chunking.name}_{emb_key.replace('/', '_')}",
                    embedder=embedder,
                    build_dense=embedder is not None,
                    build_sparse=True,
                )
            if emb_key not in test_stores:
                test_stores[emb_key] = self._build_indexes(
                    split_label="test",
                    chunks=test_chunks,
                    chunking_name=f"{selected_chunking.name}_{emb_key.replace('/', '_')}",
                    embedder=embedder,
                    build_dense=embedder is not None,
                    build_sparse=True,
                )

            dev_vstore, dev_bstore, _ = dev_stores[emb_key]
            test_vstore, test_bstore, test_idx_stats = test_stores[emb_key]

            reranker: Any = (
                self._reranker_factory(
                    cfg.reranker_model,
                    device=self.settings.reranker_device,
                    batch_size=cfg.batch_size,
                    max_length=self.settings.reranker_max_length,
                    use_fp16=cfg.use_fp16,
                )
                if cfg.reranker_enabled
                else NoOpReranker()
            )

            cand_k = (
                max(final_top_k, cfg.dense_top_k, cfg.sparse_top_k)
                if cfg.reranker_enabled
                else final_top_k
            )

            try:
                # 1. Calibrate abstention threshold on DEV split
                dev_ret = _build_retriever(cfg, embedder, dev_vstore, dev_bstore)
                dev_cands, _ = self._run_queries(
                    questions=dev_split.questions,
                    retriever=dev_ret,
                    reranker=reranker,
                    candidate_k=cand_k,
                    final_top_k=final_top_k,
                    paper_scoped=True,
                )
                dev_scores = [
                    float(dev_cands[q.question_id][0].final_score)
                    if dev_cands.get(q.question_id)
                    else 0.0
                    for q in dev_split.questions
                ]
                dev_labels = [not q.unanswerable for q in dev_split.questions]
                calibrated_thresh = calibrate_threshold(dev_scores, dev_labels)

                # 2. Evaluate TEST split (paper-scoped primary + corpus-wide secondary)
                eval_ks = tuple(k for k in (1, 3, 5, 10) if k <= final_top_k) or (final_top_k,)
                test_ret = _build_retriever(cfg, embedder, test_vstore, test_bstore)
                test_cands_scoped, lat_scoped = self._run_queries(
                    questions=test_split.questions,
                    retriever=test_ret,
                    reranker=reranker,
                    candidate_k=cand_k,
                    final_top_k=final_top_k,
                    paper_scoped=True,
                )
                scoped_metrics, scoped_cov = _evaluate_candidates_against_qasper(
                    test_split.questions,
                    test_cands_scoped,
                    ks=eval_ks,
                    split=test_split,
                    indexed_chunks_by_paper=test_chunks_by_paper,
                )

                test_cands_corpus, lat_corpus = self._run_queries(
                    questions=test_split.questions,
                    retriever=test_ret,
                    reranker=reranker,
                    candidate_k=cand_k,
                    final_top_k=final_top_k,
                    paper_scoped=False,
                )
                corpus_metrics, corpus_cov = _evaluate_candidates_against_qasper(
                    test_split.questions,
                    test_cands_corpus,
                    ks=eval_ks,
                    split=test_split,
                    indexed_chunks_by_paper=test_chunks_by_paper,
                )

                peak_vram_mb = (
                    round(torch.cuda.max_memory_allocated() / (1024**2), 2)
                    if torch.cuda.is_available()
                    else 0.0
                )

                ablation_results[cfg.name] = {
                    "config": cfg.model_dump(),
                    "chunking": selected_chunking.model_dump(),
                    "device": embedder.device if embedder is not None else "cpu",
                    "model_load_time_ms": {
                        "embedding_ms": round(getattr(embedder, "load_time_ms", 0.0), 2),
                        "reranker_ms": round(getattr(reranker, "load_time_ms", 0.0), 2),
                    },
                    "peak_vram_mb": peak_vram_mb,
                    "process_rss_mb": _process_rss_mb(),
                    "index_stats": test_idx_stats,
                    "calibrated_threshold": round(calibrated_thresh, 6),
                    "paper_scoped_metrics": scoped_metrics,
                    "paper_scoped_coverage": scoped_cov,
                    "paper_scoped_latency": lat_scoped,
                    "corpus_wide_metrics": corpus_metrics,
                    "corpus_wide_coverage": corpus_cov,
                    "corpus_wide_latency": lat_corpus,
                }
                stage1_candidates[cfg.name] = {
                    qid: [c.model_dump() for c in cands]
                    for qid, cands in test_cands_scoped.items()
                }
            finally:
                reranker.unload()

        for emb in embedder_cache.values():
            emb.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "environment": _collect_environment_snapshot(self.settings),
            "dataset": {
                "name": "allenai/qasper",
                "version": test_split.dataset_version,
                "license": test_split.license,
                "seed": test_split.seed,
                "dev_papers": dev_split.total_papers,
                "dev_questions": dev_split.total_questions,
                "test_papers": test_split.total_papers,
                "test_questions": test_split.total_questions,
                "test_answerable": test_split.answerable_count,
                "test_unanswerable": test_split.unanswerable_count,
                "evaluation_note": (
                    "Evaluated on QASPER structured paper text (title, abstract, sections, captions), "
                    "not raw PDF layout parsing."
                ),
            },
            "selected_chunking": selected_chunking.model_dump(),
            "chunking_study": chunking_results,
            "ablation_results": ablation_results,
            "stage1_candidates": stage1_candidates,
            "stage2_qa_results": {},
        }

    def save_reports(
        self,
        report: dict[str, Any],
        *,
        json_path: str | Path,
        md_path: str | Path,
        candidates_path: str | Path | None = None,
    ) -> None:
        j_path = Path(json_path)
        j_path.parent.mkdir(parents=True, exist_ok=True)
        m_path = Path(md_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)

        # Optionally offload large candidate list so the main JSON stays clean and scannable
        serializable = dict(report)
        if candidates_path is not None and "stage1_candidates" in serializable:
            c_path = Path(candidates_path)
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_text(
                json.dumps(serializable.pop("stage1_candidates"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            serializable["stage1_candidates_file"] = str(c_path)

        j_path.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        m_path.write_text(_render_markdown_report(serializable), encoding="utf-8")


async def run_stage2_qa_for_config(
    *,
    config_name: str,
    questions: list[QasperQuestion],
    candidates_by_qid: dict[str, list[RetrievedChunk]],
    llm_provider: BaseLLMProvider,
    abstention_threshold: float | None = None,
    max_context_tokens: int = 3000,
    request_delay_seconds: float = 0.0,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run grounded LLM answer generation & strict R01 QA/citation/abstention evaluation."""
    import asyncio

    context_builder = ContextBuilder()
    validator = CitationValidator()
    policy = AbstentionPolicy(min_evidence_score=abstention_threshold)

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    cached_by_qid: dict[str, dict[str, Any]] = {}
    if ckpt_file is not None and ckpt_file.exists():
        loaded_ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
        for item in loaded_ckpt.get("records", []):
            if not item.get("failed"):
                cached_by_qid[item["question_id"]] = item

    gen_latencies: list[float] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    attempted_llm_requests = 0
    failures: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []

    def _flush_checkpoint() -> None:
        if ckpt_file is None:
            return
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        ckpt_file.write_text(
            json.dumps({"config_name": config_name, "records": records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    for q in questions:
        if q.question_id in cached_by_qid:
            rec = dict(cached_by_qid[q.question_id])
            records.append(rec)
            if not rec.get("pre_generation_abstained"):
                attempted_llm_requests += 1
                if rec.get("latency_ms"):
                    gen_latencies.append(float(rec["latency_ms"]))
                prompt_tokens_total += int(rec.get("prompt_tokens") or 0)
                completion_tokens_total += int(rec.get("completion_tokens") or 0)
            continue

        cands = candidates_by_qid.get(q.question_id, [])
        pre_abstain, reason = policy.should_abstain_pre_generation(cands)
        if pre_abstain:
            records.append(
                {
                    "question_id": q.question_id,
                    "paper_id": q.paper_id,
                    "question": q.question,
                    "unanswerable_gold": q.unanswerable,
                    "abstained_pred": True,
                    "pre_generation_abstained": True,
                    "response_classification": "explicit_abstention",
                    "answer": f"INSUFFICIENT_EVIDENCE: {reason}",
                    "reference_answers": q.reference_answers,
                    "valid_citations": [],
                    "invalid_citations": [],
                    "failed": False,
                }
            )
            _flush_checkpoint()
            continue

        context_str, cit_map = context_builder.build(
            cands, max_context_tokens=max_context_tokens
        )
        sys_prompt, usr_prompt = build_grounded_messages(
            query=q.question, context=context_str, language="en"
        )
        attempted_llm_requests += 1

        try:
            if request_delay_seconds > 0 and attempted_llm_requests > 1:
                await asyncio.sleep(request_delay_seconds)
            resp: LLMResponse = await llm_provider.generate(sys_prompt, usr_prompt)
        except LLMProviderError as exc:
            failures.append(
                {
                    "question_id": q.question_id,
                    "paper_id": q.paper_id,
                    "error": str(exc),
                }
            )
            records.append(
                {
                    "question_id": q.question_id,
                    "paper_id": q.paper_id,
                    "question": q.question,
                    "unanswerable_gold": q.unanswerable,
                    "failed": True,
                    "error": str(exc),
                }
            )
            _flush_checkpoint()
            continue

        gen_latencies.append(resp.latency_ms)
        if resp.prompt_tokens:
            prompt_tokens_total += resp.prompt_tokens
        if resp.completion_tokens:
            completion_tokens_total += resp.completion_tokens

        validation = validator.validate(resp.content, cit_map)
        is_empty = not resp.content.strip()
        is_abstained = policy.is_llm_abstention(resp.content)
        if is_empty:
            resp_class = "empty_response"
        elif is_abstained:
            resp_class = "explicit_abstention"
        elif validation.invalid_ids:
            resp_class = "invalid_citation"
        elif not validation.valid_ids:
            resp_class = "missing_citation"
        else:
            resp_class = "validly_cited"

        ans_metrics: dict[str, float] | None = None
        if (
            not q.unanswerable
            and q.reference_answers
            and resp_class == "validly_cited"
        ):
            ans_metrics = compute_answer_metrics(resp.content, q.reference_answers)

        records.append(
            {
                "question_id": q.question_id,
                "paper_id": q.paper_id,
                "question": q.question,
                "unanswerable_gold": q.unanswerable,
                "abstained_pred": is_abstained,
                "invalid_response": is_empty,
                "response_classification": resp_class,
                "answer": resp.content,
                "reference_answers": q.reference_answers,
                "valid_citations": validation.valid_ids,
                "invalid_citations": validation.invalid_ids,
                "answer_metrics": ans_metrics,
                "latency_ms": round(resp.latency_ms, 2),
                "prompt_tokens": resp.prompt_tokens or 0,
                "completion_tokens": resp.completion_tokens or 0,
                "failed": False,
            }
        )
        _flush_checkpoint()

    strict = compute_strict_qa_metrics(records, questions)
    lat_summary = compute_latency_summary(gen_latencies)

    return {
        "config_name": config_name,
        "total_questions": len(questions),
        "attempted_llm_requests": attempted_llm_requests,
        "failed_requests": len(failures),
        "failures": failures,
        "abstention_threshold": abstention_threshold,
        # Strict primary metrics (backward-compatible answerable_* aliases now point cleanly to strict)
        "answerable_token_f1": strict["strict_token_f1"],
        "answerable_rouge_l": strict["strict_rouge_l"],
        "answerable_exact_match": strict["strict_exact_match"],
        "strict_token_f1": strict["strict_token_f1"],
        "strict_rouge_l": strict["strict_rouge_l"],
        "strict_exact_match": strict["strict_exact_match"],
        "conditional_token_f1": strict["conditional_token_f1"],
        "conditional_rouge_l": strict["conditional_rouge_l"],
        "conditional_exact_match": strict["conditional_exact_match"],
        "conditional_answerable_count": strict["conditional_answerable_count"],
        "answerable_response_rate": strict["answerable_response_rate"],
        "request_success_rate": strict["request_success_rate"],
        "generation_failure_rate": strict["generation_failure_rate"],
        "citation_id_validity_rate": strict["citation_metrics"]["citation_id_validity"],
        "citation_metrics": strict["citation_metrics"],
        "abstention_metrics": strict["abstention_metrics"],
        "outcome_counts": strict["outcome_counts"],
        "denominators": strict["denominators"],
        "by_answer_type": strict["by_answer_type"],
        "generation_latency": {k: round(v, 2) for k, v in lat_summary.items()},
        "token_usage": {
            "prompt_tokens": prompt_tokens_total,
            "completion_tokens": completion_tokens_total,
            "total_tokens": prompt_tokens_total + completion_tokens_total,
        },
        "records": records,
    }


def _render_markdown_report(report: dict[str, Any]) -> str:
    env = report.get("environment", {})
    ds = report.get("dataset", {})
    lines = [
        "# PaperLens QASPER Ablation Benchmark Report",
        "",
        "## Environment & Dataset",
        f"- Timestamp (UTC): `{env.get('timestamp_utc', '')}`",
        f"- Hardware / Device: `{env.get('device_name', 'unknown')}` (CUDA={env.get('cuda_available')}, Torch `{env.get('torch_version')}`)",
        f"- Dataset: `{ds.get('name')}` v`{ds.get('version')}` ({ds.get('license')}), seed=`{ds.get('seed')}`",
        f"- Dev Split: `{ds.get('dev_papers')}` papers / `{ds.get('dev_questions')}` questions",
        f"- Held-out Test Split: `{ds.get('test_papers')}` papers / `{ds.get('test_questions')}` questions (`{ds.get('test_answerable')}` answerable, `{ds.get('test_unanswerable')}` unanswerable)",
        f"- Note: {ds.get('evaluation_note')}",
        "",
    ]

    chunking_study = report.get("chunking_study") or []
    if chunking_study:
        lines.extend(
            [
                "## Chunking Study (QASPER Dev, Paper-Scoped, BGE-M3 Dense)",
                "",
                "| Strategy | Chunks | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | Unmatched Ev | Index (s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in chunking_study:
            m = row["metrics"]
            cov = row["evidence_coverage"]
            idx = row["index_stats"]
            lines.append(
                f"| `{row['chunking_name']}` | {idx['num_chunks']} | {m.get('recall@5', 0):.4f} | "
                f"{m.get('precision@5', 0):.4f} | {m.get('mrr@5', 0):.4f} | "
                f"{m.get('ndcg@5', 0):.4f} | {cov['unmatched_gold_evidence_in_top_k']} | "
                f"{idx['indexing_duration_s']:.2f} |"
            )
        lines.append("")

    ablation = report.get("ablation_results") or {}
    if ablation:
        lines.extend(
            [
                "## Retrieval Ablation (QASPER Held-Out Test — Paper-Scoped Primary)",
                "",
                "| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Warm P50 (ms) | Warm P95 (ms) | Rerank Mean (ms) | Peak VRAM (MB) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, row in ablation.items():
            m = row["paper_scoped_metrics"]
            lat = row["paper_scoped_latency"]
            lines.append(
                f"| `{name}` | {m.get('recall@5', 0):.4f} | {m.get('precision@5', 0):.4f} | "
                f"{m.get('hit_rate@5', 0):.4f} | {m.get('mrr@5', 0):.4f} | {m.get('ndcg@5', 0):.4f} | "
                f"{lat['warmed_total_latency']['p50_ms']:.2f} | {lat['warmed_total_latency']['p95_ms']:.2f} | "
                f"{lat['rerank_latency']['mean_ms']:.2f} | {row['peak_vram_mb']:.1f} |"
            )
        lines.extend(
            [
                "",
                "## Retrieval Ablation (QASPER Held-Out Test — Corpus-Wide Secondary Slice)",
                "",
                "| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, row in ablation.items():
            cm = row["corpus_wide_metrics"]
            lines.append(
                f"| `{name}` | {cm.get('recall@5', 0):.4f} | {cm.get('precision@5', 0):.4f} | "
                f"{cm.get('hit_rate@5', 0):.4f} | {cm.get('mrr@5', 0):.4f} | {cm.get('ndcg@5', 0):.4f} |"
            )
        lines.append("")

    qa_results = report.get("stage2_qa_results") or {}
    if qa_results:
        lines.extend(
            [
                "## Stage 2 End-to-End QA & Citation Evaluation",
                "",
                "| Config | Token F1 | ROUGE-L | Cit ID Valid | Abstain Acc | Unans F1 | Failed Reqs | Gen P50 (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, qa in qa_results.items():
            am = qa["abstention_metrics"]
            gl = qa["generation_latency"]
            lines.append(
                f"| `{name}` | {qa['answerable_token_f1']:.4f} | {qa['answerable_rouge_l']:.4f} | "
                f"{qa['citation_id_validity_rate']:.4f} | {am['abstention_accuracy']:.4f} | "
                f"{am['unanswerable_f1']:.4f} | {qa['failed_requests']} | {gl['p50_ms']:.1f} |"
            )
        lines.append("")

    return "\n".join(lines)
