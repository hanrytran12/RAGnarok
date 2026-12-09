from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.models import ChatTurn
from app.evaluation.matching import chunk_matches_evidence
from app.evaluation.metrics import compute_latency_summary, compute_retrieval_metrics
from app.evaluation.qasper import load_qasper_split, qasper_paper_to_parsed_document
from app.generation.query_rewriter import QueryRewriter
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.vector_store import VectorStoreRepository, collection_name_for
from app.retrieval.embeddings import SentenceTransformerEmbeddingProvider
from app.retrieval.retrievers import (
    DenseRetriever,
    HybridRRFRetriever,
    SparseBM25Retriever,
)
from app.services.llm_provider import create_llm_provider

logger = get_logger(__name__)


async def _rewrite_queries(
    items: list[dict[str, Any]],
    *,
    request_delay: float = 4.2,
) -> list[dict[str, Any]]:
    settings = get_settings().model_copy(update={"llm_max_retries": 5})
    rewriter = QueryRewriter(create_llm_provider(settings))
    out = []
    for idx, item in enumerate(items):
        if idx > 0 and request_delay > 0:
            await asyncio.sleep(request_delay)
        history = [ChatTurn(**h) for h in item.get("chat_history", [])]
        res = await rewriter.rewrite(item["ambiguous_query"], chat_history=history or None)
        out.append({**item, "rewrite_result": res.model_dump()})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate single-call LLM query rewriting delta vs latency/token cost."
    )
    parser.add_argument("--test-split", type=Path, default=Path("data/qasper/splits/test.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/benchmarks"))
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--request-delay", type=float, default=4.2)
    args = parser.parse_args()

    settings = get_settings()
    settings.apply_cache_env()
    configure_logging(settings.log_level)

    if settings.llm_provider == "openai_compatible" and not settings.resolve_api_key():
        raise RuntimeError(
            "run_query_rewrite_benchmark.py requires OPENAI_API_KEY or GEMINI_API_KEY in .env"
        )

    test_split = load_qasper_split(args.test_split)
    answerable = [q for q in test_split.questions if not q.unanswerable][: args.limit]

    # Create a conversational/ambiguous slice by pairing paper title as prior context turn
    items = [
        {
            "question_id": q.question_id,
            "paper_id": q.paper_id,
            "paper_title": q.paper_title,
            "original_question": q.question,
            "chat_history": (
                [{"role": "user", "content": f"I am reading the paper '{q.paper_title}'."}]
                if q.paper_title
                else []
            ),
            "ambiguous_query": q.question,
            "annotated_evidence": q.annotated_evidence,
        }
        for q in answerable
    ]

    rewritten_items = asyncio.run(
        _rewrite_queries(items, request_delay=args.request_delay)
    )

    needed_pids = sorted({it["paper_id"] for it in items})
    chunker = StructureAwareTokenChunker(chunk_tokens=512, overlap_tokens=64)
    chunks = []
    for pid in needed_pids:
        parsed = qasper_paper_to_parsed_document(test_split.papers[pid], paper_id=pid)
        chunks.extend(chunker.chunk(parsed))

    embedder = SentenceTransformerEmbeddingProvider(
        "BAAI/bge-m3",
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        use_fp16=settings.embedding_use_fp16,
        settings=settings,
    )
    work_dir = Path("data/benchmark_indexes/query_rewrite")
    vstore = VectorStoreRepository(
        work_dir / "chroma",
        collection_name=collection_name_for("BAAI/bge-m3", 1024, "qrewrite"),
        expected_dim=1024,
        embedding_model="BAAI/bge-m3",
    )
    vstore.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    bstore = BM25IndexRepository(work_dir / "bm25", collection_name="qrewrite")
    bstore.add_chunks(chunks)
    retriever = HybridRRFRetriever(
        DenseRetriever(embedder, vstore), SparseBM25Retriever(bstore), mode="hybrid", rrf_k=60
    )

    def _score_query_field(use_rewritten: bool):
        rows = []
        for it in rewritten_items:
            q_text = (
                it["rewrite_result"]["rewritten_query"]
                if use_rewritten
                else it["ambiguous_query"]
            )
            cands = retriever.retrieve(q_text, k=5, document_id=it["paper_id"])
            matches = [
                chunk_matches_evidence(c.chunk.text, it["annotated_evidence"]) for c in cands
            ]
            rows.append(
                compute_retrieval_metrics(
                    matches, total_relevant=len(it["annotated_evidence"]), ks=(1, 3, 5)
                )
            )
        keys = rows[0].keys()
        return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}

    try:
        baseline_metrics = _score_query_field(use_rewritten=False)
        rewrite_metrics = _score_query_field(use_rewritten=True)
    finally:
        embedder.unload()

    rewrite_latencies = [it["rewrite_result"]["latency_ms"] for it in rewritten_items]
    total_prompt_tok = sum(it["rewrite_result"].get("prompt_tokens") or 0 for it in rewritten_items)
    total_comp_tok = sum(
        it["rewrite_result"].get("completion_tokens") or 0 for it in rewritten_items
    )

    report = {
        "num_queries": len(rewritten_items),
        "baseline_no_rewrite": baseline_metrics,
        "with_query_rewrite": rewrite_metrics,
        "rewrite_latency": compute_latency_summary(rewrite_latencies),
        "token_cost": {
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_comp_tok,
        },
        "examples": rewritten_items[:5],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "query_rewrite_delta.json"
    out_md = args.output_dir / "query_rewrite_delta.md"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Query Rewriting Delta Evaluation (F11)",
        "",
        f"- Sampled Queries: `{len(rewritten_items)}`",
        f"- Mean Rewrite Latency: `{report['rewrite_latency']['mean_ms']:.1f}` ms (P50=`{report['rewrite_latency']['p50_ms']:.1f}` ms)",
        f"- Token Cost: prompt=`{total_prompt_tok}`, completion=`{total_comp_tok}`",
        "",
        "| Mode | Recall@5 | MRR@5 | nDCG@5 |",
        "|---|---:|---:|---:|",
        f"| Baseline (No Rewrite) | {baseline_metrics.get('recall@5', 0):.4f} | {baseline_metrics.get('mrr@5', 0):.4f} | {baseline_metrics.get('ndcg@5', 0):.4f} |",
        f"| Single-Call Query Rewrite | {rewrite_metrics.get('recall@5', 0):.4f} | {rewrite_metrics.get('mrr@5', 0):.4f} | {rewrite_metrics.get('ndcg@5', 0):.4f} |",
    ]
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Saved query rewrite evaluation to %s and %s", out_json, out_md)


if __name__ == "__main__":
    main()
