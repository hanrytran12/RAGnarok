from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.evaluation.matching import chunk_matches_evidence
from app.evaluation.metrics import compute_latency_summary, compute_retrieval_metrics
from app.evaluation.qasper import load_qasper_split, qasper_paper_to_parsed_document
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.vector_store import VectorStoreRepository, collection_name_for
from app.retrieval.embeddings import SentenceTransformerEmbeddingProvider
from app.retrieval.query_translation import QueryTranslator
from app.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from app.retrieval.retrievers import (
    DenseRetriever,
    HybridRRFRetriever,
    SparseBM25Retriever,
)
from app.services.llm_provider import create_llm_provider

logger = get_logger(__name__)


def _aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}


async def _translate_all(
    items: list[dict[str, Any]], *, request_delay: float = 4.2
) -> dict[str, str]:
    settings = get_settings().model_copy(update={"llm_max_retries": 5})
    translator = QueryTranslator(create_llm_provider(settings))
    translated: dict[str, str] = {}
    for idx, item in enumerate(items):
        if idx > 0 and request_delay > 0:
            await asyncio.sleep(request_delay)
        res = await translator.translate_if_needed(item["question_vi"])
        if res.translated_query:
            translated[item["question_id"]] = res.translated_query
    return translated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-lingual Vietnamese questions against English QASPER papers."
    )
    parser.add_argument("--vi-dataset", type=Path, default=Path("data/eval/qasper_vi_en.json"))
    parser.add_argument("--test-split", type=Path, default=Path("data/qasper/splits/test.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/benchmarks"))
    parser.add_argument("--with-translation", action="store_true")
    parser.add_argument("--request-delay", type=float, default=4.2)
    args = parser.parse_args()

    settings = get_settings()
    settings.apply_cache_env()
    configure_logging(settings.log_level)

    vi_payload = json.loads(args.vi_dataset.read_text(encoding="utf-8"))
    vi_items: list[dict[str, Any]] = vi_payload["questions"]
    test_split = load_qasper_split(args.test_split)

    needed_pids = sorted({item["paper_id"] for item in vi_items})
    chunker = StructureAwareTokenChunker(chunk_tokens=512, overlap_tokens=64)
    chunks = []
    for pid in needed_pids:
        parsed = qasper_paper_to_parsed_document(test_split.papers[pid], paper_id=pid)
        chunks.extend(chunker.chunk(parsed))

    translated_map: dict[str, str] = {}
    if args.with_translation:
        if settings.llm_provider == "openai_compatible" and not settings.resolve_api_key():
            raise RuntimeError("--with-translation requires OPENAI_API_KEY or GEMINI_API_KEY")
        translated_map = asyncio.run(
            _translate_all(vi_items, request_delay=args.request_delay)
        )

    work_dir = Path("data/benchmark_indexes/crosslingual_vi_en")
    bstore = BM25IndexRepository(work_dir / "bm25", collection_name="vi_en_bm25")
    bstore.add_chunks(chunks)
    sparse = SparseBM25Retriever(bstore)

    def _eval_retriever(name: str, retriever, reranker, *, use_translated_sparse: bool = False):
        import time

        rows = []
        latencies = []
        for item in vi_items:
            q_vi = item["question_vi"]
            q_sparse = translated_map.get(item["question_id"], q_vi) if use_translated_sparse else q_vi
            t0 = time.perf_counter()
            if hasattr(retriever, "retrieve_with_queries") and use_translated_sparse:
                cands = retriever.retrieve_with_queries(
                    dense_query=q_vi,
                    sparse_query=q_sparse,
                    k=20 if not isinstance(reranker, NoOpReranker) else 5,
                    document_id=item["paper_id"],
                )
            else:
                cands = retriever.retrieve(
                    q_vi,
                    k=20 if not isinstance(reranker, NoOpReranker) else 5,
                    document_id=item["paper_id"],
                )
            final_cands, _ = reranker.rerank(q_vi, cands, top_k=5)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            ranked_matches = [
                chunk_matches_evidence(c.chunk.text, item["annotated_evidence"])
                for c in final_cands
            ]
            rows.append(
                compute_retrieval_metrics(
                    ranked_matches,
                    total_relevant=len(item["annotated_evidence"]),
                    ks=(1, 3, 5),
                )
            )
        return {
            "name": name,
            "metrics": _aggregate(rows),
            "latency": compute_latency_summary(latencies),
        }

    results = []
    noop = NoOpReranker()

    # 1. MiniLM Dense Baseline
    minilm = SentenceTransformerEmbeddingProvider(
        "all-MiniLM-L6-v2", device=settings.embedding_device, use_fp16=False, settings=settings
    )
    v_mini = VectorStoreRepository(
        work_dir / "chroma_minilm",
        collection_name=collection_name_for("all-MiniLM-L6-v2", 384, "vi_en"),
        expected_dim=384,
        embedding_model="all-MiniLM-L6-v2",
    )
    v_mini.add_chunks(chunks, minilm.embed_documents([c.text for c in chunks]))
    results.append(_eval_retriever("VI_A_minilm_dense", DenseRetriever(minilm, v_mini), noop))
    minilm.unload()

    # 2. BM25 Raw Vietnamese (control demonstrating lexical mismatch across languages)
    results.append(_eval_retriever("VI_C_bm25_raw_vi", sparse, noop))

    # 3. BGE-M3 Dense & Hybrid
    bgem3 = SentenceTransformerEmbeddingProvider(
        "BAAI/bge-m3",
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        use_fp16=settings.embedding_use_fp16,
        settings=settings,
    )
    v_bge = VectorStoreRepository(
        work_dir / "chroma_bgem3",
        collection_name=collection_name_for("BAAI/bge-m3", 1024, "vi_en"),
        expected_dim=1024,
        embedding_model="BAAI/bge-m3",
    )
    v_bge.add_chunks(chunks, bgem3.embed_documents([c.text for c in chunks]))
    dense_bge = DenseRetriever(bgem3, v_bge)
    hybrid_bge = HybridRRFRetriever(dense_bge, sparse, mode="hybrid", rrf_k=60)

    results.append(_eval_retriever("VI_B_bgem3_dense", dense_bge, noop))
    results.append(_eval_retriever("VI_D_bgem3_hybrid_raw_bm25", hybrid_bge, noop))
    if translated_map:
        results.append(
            _eval_retriever(
                "VI_D_translated_bm25_hybrid",
                hybrid_bge,
                noop,
                use_translated_sparse=True,
            )
        )

    # Pre-fetch candidates for reranking so we unload embedder before loading reranker (4 GB VRAM)
    rerank_inputs = [
        (
            item,
            hybrid_bge.retrieve_with_queries(
                dense_query=item["question_vi"],
                sparse_query=translated_map.get(item["question_id"], item["question_vi"]),
                k=20,
                document_id=item["paper_id"],
            )
            if translated_map
            else hybrid_bge.retrieve(item["question_vi"], 20, document_id=item["paper_id"]),
        )
        for item in vi_items
    ]
    bgem3.unload()

    reranker = CrossEncoderReranker(
        "BAAI/bge-reranker-v2-m3",
        device=settings.reranker_device,
        batch_size=settings.reranker_batch_size,
        max_length=settings.reranker_max_length,
        use_fp16=settings.reranker_use_fp16,
        settings=settings,
    )
    import time

    rr_rows = []
    rr_lats = []
    try:
        for item, cands in rerank_inputs:
            t0 = time.perf_counter()
            ranked, _ = reranker.rerank(item["question_vi"], cands, top_k=5)
            rr_lats.append((time.perf_counter() - t0) * 1000.0)
            matches = [
                chunk_matches_evidence(c.chunk.text, item["annotated_evidence"]) for c in ranked
            ]
            rr_rows.append(
                compute_retrieval_metrics(
                    matches, total_relevant=len(item["annotated_evidence"]), ks=(1, 3, 5)
                )
            )
    finally:
        reranker.unload()

    results.append(
        {
            "name": "VI_E_bgem3_hybrid_rerank",
            "metrics": _aggregate(rr_rows),
            "latency": compute_latency_summary(rr_lats),
        }
    )

    report = {
        "dataset": {
            "path": str(args.vi_dataset),
            "total_questions": len(vi_items),
            "papers": len(needed_pids),
            "translation_enabled_for_bm25": bool(translated_map),
            "verification_note": vi_payload["verification_note"],
        },
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "crosslingual_vi_en.json"
    out_md = args.output_dir / "crosslingual_vi_en.md"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Cross-Lingual (Vietnamese Query -> English Paper) Benchmark",
        "",
        f"- Questions: `{len(vi_items)}` across `{len(needed_pids)}` QASPER held-out papers",
        f"- Translation Status: `{vi_items[0]['verification_status']}`",
        f"- Translated BM25 Enabled: `{bool(translated_map)}`",
        "",
        "| Config | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | P50 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        m = row["metrics"]
        md.append(
            f"| `{row['name']}` | {m.get('recall@5', 0):.4f} | {m.get('precision@5', 0):.4f} | "
            f"{m.get('hit_rate@5', 0):.4f} | {m.get('mrr@5', 0):.4f} | "
            f"{m.get('ndcg@5', 0):.4f} | {row['latency']['p50_ms']:.2f} |"
        )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Saved cross-lingual benchmark to %s and %s", out_json, out_md)


if __name__ == "__main__":
    main()
