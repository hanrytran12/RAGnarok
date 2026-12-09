from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.models import DocumentChunk, RetrievedChunk
from app.evaluation.metrics import compute_latency_summary
from app.evaluation.qasper import QasperDatasetSplit, QasperQuestion, load_qasper_split
from app.evaluation.runner import _evaluate_candidates_against_qasper
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.vector_store import VectorStoreRepository, collection_name_for
from app.retrieval.embeddings import SentenceTransformerEmbeddingProvider
from app.retrieval.query_translation import QueryTranslator
from app.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from app.retrieval.retrievers import DenseRetriever, HybridRRFRetriever, SparseBM25Retriever
from app.services.llm_provider import create_llm_provider

logger = get_logger(__name__)


def _to_vi_questions(vi_items: list[dict[str, Any]]) -> list[QasperQuestion]:
    return [
        QasperQuestion(
            question_id=row["question_id"],
            paper_id=row["paper_id"],
            paper_title=row.get("paper_title", ""),
            question=row["question_vi"],
            reference_answers=row.get("reference_answers", []),
            annotated_evidence=row.get("annotated_evidence", []),
            unanswerable=False,
        )
        for row in vi_items
    ]


async def _translate_all_cached(
    vi_items: list[dict[str, Any]],
    *,
    request_delay: float,
    cache_path: Path,
) -> list[dict[str, Any]]:
    cached_by_qid: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for rec in raw.get("translation_records", []):
            if rec.get("translated_query"):
                cached_by_qid[rec["question_id"]] = rec

    if all(item["question_id"] in cached_by_qid for item in vi_items):
        logger.info("Reusing all %d cached translations from %s", len(vi_items), cache_path)
        return [cached_by_qid[item["question_id"]] for item in vi_items]

    settings = get_settings().model_copy(update={"llm_max_retries": 5})
    translator = QueryTranslator(create_llm_provider(settings))
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(vi_items):
        qid = item["question_id"]
        if qid in cached_by_qid:
            records.append(cached_by_qid[qid])
            continue
        res = await translator.translate_if_needed(item["question_vi"])
        rec = {
            "question_id": qid,
            "paper_id": item["paper_id"],
            "question_vi": item["question_vi"],
            "question_en_reference": item.get("question_en", ""),
            "translated_query": res.translated_query,
            "latency_ms": round(res.latency_ms, 2),
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
        }
        records.append(rec)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {"generated_at": datetime.now(UTC).isoformat(), "translation_records": records},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        if idx < len(vi_items) - 1 and request_delay > 0:
            await asyncio.sleep(request_delay)
    return records


def _eval_config(
    *,
    name: str,
    retriever: Any,
    reranker: Any,
    vi_questions: list[QasperQuestion],
    trans_map: dict[str, str | None],
    use_translated_sparse: bool,
    use_translated_rerank: bool,
    candidate_k: int,
    final_top_k: int,
    paper_scoped: bool,
    test_split: QasperDatasetSplit,
    paper_map: dict[str, str],
    indexed_chunks_by_paper: dict[str, list[DocumentChunk]],
) -> dict[str, Any]:
    cands_by_qid: dict[str, list[RetrievedChunk]] = {}
    ret_lats: list[float] = []
    rr_lats: list[float] = []
    tot_lats: list[float] = []

    for q in vi_questions:
        doc_filter = q.paper_id if paper_scoped else None
        trans_q = trans_map.get(q.question_id)
        sparse_q = trans_q if (use_translated_sparse and trans_q) else q.question

        t0 = time.perf_counter()
        if hasattr(retriever, "retrieve_with_queries"):
            cands = retriever.retrieve_with_queries(
                dense_query=q.question,
                sparse_query=sparse_q,
                k=candidate_k,
                document_id=doc_filter,
            )
        else:
            cands = retriever.retrieve(q.question, candidate_k, document_id=doc_filter)
        ret_ms = (time.perf_counter() - t0) * 1000.0

        rr_q = trans_q if (use_translated_rerank and trans_q) else q.question
        if not isinstance(reranker, NoOpReranker):
            final_cands, rr_ms = reranker.rerank(rr_q, cands, top_k=final_top_k)
        else:
            t1 = time.perf_counter()
            final_cands = list(cands[:final_top_k])
            rr_ms = (time.perf_counter() - t1) * 1000.0

        cands_by_qid[q.question_id] = final_cands
        ret_lats.append(ret_ms)
        rr_lats.append(rr_ms)
        tot_lats.append(ret_ms + rr_ms)

    metrics, coverage = _evaluate_candidates_against_qasper(
        vi_questions,
        cands_by_qid,
        ks=(1, 3, 5),
        split=test_split,
        paper_id_map=paper_map,
        indexed_chunks_by_paper=indexed_chunks_by_paper,
    )
    coverage.pop("fuzzy_audit_samples", None)
    return {
        "name": name,
        "scope": "paper_scoped" if paper_scoped else "corpus_wide",
        "metrics": metrics,
        "coverage": coverage,
        "retrieval_latency_ms": compute_latency_summary(ret_lats),
        "rerank_latency_ms": compute_latency_summary(rr_lats),
        "total_latency_ms": compute_latency_summary(tot_lats),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run V2 Cross-Lingual (VI->EN) benchmark with R02 document-aware matching."
    )
    parser.add_argument("--vi-dataset", type=Path, default=Path("data/eval/qasper_vi_en.json"))
    parser.add_argument("--test-split", type=Path, default=Path("data/qasper/splits/test.json"))
    parser.add_argument(
        "--translations-cache",
        type=Path,
        default=Path("reports/validation/vi_en_v2_translations_cache.json"),
    )
    parser.add_argument("--request-delay", type=float, default=4.5)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("reports/benchmarks/crosslingual_vi_en_v2.json"),
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("reports/benchmarks/crosslingual_vi_en_v2.md"),
    )
    args = parser.parse_args()

    settings = get_settings()
    settings.apply_cache_env()
    configure_logging(settings.log_level)

    vi_payload = json.loads(args.vi_dataset.read_text(encoding="utf-8"))
    vi_items: list[dict[str, Any]] = vi_payload["questions"]
    test_split = load_qasper_split(args.test_split)
    vi_questions = _to_vi_questions(vi_items)

    translation_records = asyncio.run(
        _translate_all_cached(
            vi_items,
            request_delay=args.request_delay,
            cache_path=args.translations_cache,
        )
    )
    trans_map = {r["question_id"]: r["translated_query"] for r in translation_records}

    # Index all 34 papers of test_split for realistic corpus-wide distractor filtering under R02
    chunker = StructureAwareTokenChunker(chunk_tokens=512, overlap_tokens=64)
    all_chunks: list[DocumentChunk] = []
    chunks_by_paper: dict[str, list[DocumentChunk]] = {}
    from app.evaluation.qasper import qasper_paper_to_parsed_document

    for pid in test_split.paper_ids:
        parsed = qasper_paper_to_parsed_document(test_split.papers[pid], paper_id=pid)
        ch = chunker.chunk(parsed)
        chunks_by_paper[pid] = ch
        all_chunks.extend(ch)

    paper_map = {p: p for p in test_split.paper_ids}
    work_dir = Path(".cache") / f"crosslingual_v2_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    bstore = BM25IndexRepository(work_dir / "bm25", collection_name="vi_en_v2_bm25")
    bstore.add_chunks(all_chunks)
    noop = NoOpReranker()

    paper_scoped_results: list[dict[str, Any]] = []
    corpus_wide_results: list[dict[str, Any]] = []

    # 1. MiniLM Dense baseline
    minilm = SentenceTransformerEmbeddingProvider(
        "all-MiniLM-L6-v2", device=settings.embedding_device, use_fp16=False, settings=settings
    )
    v_mini = VectorStoreRepository(
        work_dir / "chroma_minilm",
        collection_name=collection_name_for("all-MiniLM-L6-v2", 384, "vi_en_v2"),
        expected_dim=384,
        embedding_model="all-MiniLM-L6-v2",
    )
    for start in range(0, len(all_chunks), 500):
        batch = all_chunks[start : start + 500]
        v_mini.add_chunks(batch, minilm.embed_documents([c.text for c in batch]))
    mini_ret = DenseRetriever(minilm, v_mini)
    for scoped, sink in ((True, paper_scoped_results), (False, corpus_wide_results)):
        sink.append(
            _eval_config(
                name="VI_A_minilm_dense",
                retriever=mini_ret,
                reranker=noop,
                vi_questions=vi_questions,
                trans_map=trans_map,
                use_translated_sparse=False,
                use_translated_rerank=False,
                candidate_k=5,
                final_top_k=5,
                paper_scoped=scoped,
                test_split=test_split,
                paper_map=paper_map,
                indexed_chunks_by_paper=chunks_by_paper,
            )
        )
    minilm.unload()

    # 2. BGE-M3 + Sparse + Rerank pre-cached candidate lists to stay well inside 4 GB VRAM
    bgem3 = SentenceTransformerEmbeddingProvider(
        "BAAI/bge-m3",
        device=settings.embedding_device,
        batch_size=8,
        use_fp16=True,
        settings=settings,
    )
    v_bge = VectorStoreRepository(
        work_dir / "chroma_bgem3",
        collection_name=collection_name_for("BAAI/bge-m3", 1024, "vi_en_v2"),
        expected_dim=1024,
        embedding_model="BAAI/bge-m3",
    )
    for start in range(0, len(all_chunks), 500):
        batch = all_chunks[start : start + 500]
        v_bge.add_chunks(batch, bgem3.embed_documents([c.text for c in batch]))

    dense_bge = DenseRetriever(bgem3, v_bge)
    sparse = SparseBM25Retriever(bstore)
    hybrid_bge = HybridRRFRetriever(
        dense_bge, sparse, mode="hybrid", rrf_k=60, dense_top_k=20, sparse_top_k=20
    )

    for scoped, sink in ((True, paper_scoped_results), (False, corpus_wide_results)):
        for name, ret, tr_s in [
            ("VI_B_bgem3_dense", dense_bge, False),
            ("VI_D1_bgem3_hybrid_raw_vi", hybrid_bge, False),
            ("VI_D2_bgem3_hybrid_translated_bm25", hybrid_bge, True),
        ]:
            sink.append(
                _eval_config(
                    name=name,
                    retriever=ret,
                    reranker=noop,
                    vi_questions=vi_questions,
                    trans_map=trans_map,
                    use_translated_sparse=tr_s,
                    use_translated_rerank=False,
                    candidate_k=5,
                    final_top_k=5,
                    paper_scoped=scoped,
                    test_split=test_split,
                    paper_map=paper_map,
                    indexed_chunks_by_paper=chunks_by_paper,
                )
            )

    # Pre-fetch top-20 hybrid candidates before unloading BGE-M3 and loading reranker
    cached_cands: dict[tuple[bool, bool, str], tuple[list[RetrievedChunk], float]] = {}
    for scoped in (True, False):
        for tr_s in (False, True):
            for q in vi_questions:
                doc_filter = q.paper_id if scoped else None
                t0 = time.perf_counter()
                if tr_s and trans_map.get(q.question_id):
                    cands = hybrid_bge.retrieve_with_queries(
                        dense_query=q.question,
                        sparse_query=trans_map[q.question_id] or q.question,
                        k=20,
                        document_id=doc_filter,
                    )
                else:
                    cands = hybrid_bge.retrieve(q.question, 20, document_id=doc_filter)
                ret_ms = (time.perf_counter() - t0) * 1000.0
                cached_cands[(scoped, tr_s, q.question_id)] = (cands, ret_ms)

    bgem3.unload()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reranker = CrossEncoderReranker(
        "BAAI/bge-reranker-v2-m3",
        device=settings.reranker_device,
        batch_size=8,
        max_length=settings.reranker_max_length,
        use_fp16=True,
        settings=settings,
    )
    try:
        for scoped, sink in ((True, paper_scoped_results), (False, corpus_wide_results)):
            for name, tr_s, tr_rr in [
                ("VI_E1_hybrid_rerank_raw_vi", False, False),
                ("VI_E2_hybrid_rerank_translated_en", True, True),
            ]:
                cands_by_qid: dict[str, list[RetrievedChunk]] = {}
                ret_lats: list[float] = []
                rr_lats: list[float] = []
                tot_lats: list[float] = []
                for q in vi_questions:
                    cands, ret_ms = cached_cands[(scoped, tr_s, q.question_id)]
                    rr_q = (trans_map.get(q.question_id) or q.question) if tr_rr else q.question
                    ranked, rr_ms = reranker.rerank(rr_q, cands, top_k=5)
                    cands_by_qid[q.question_id] = ranked
                    ret_lats.append(ret_ms)
                    rr_lats.append(rr_ms)
                    tot_lats.append(ret_ms + rr_ms)
                m, cov = _evaluate_candidates_against_qasper(
                    vi_questions,
                    cands_by_qid,
                    ks=(1, 3, 5),
                    split=test_split,
                    paper_id_map=paper_map,
                    indexed_chunks_by_paper=chunks_by_paper,
                )
                cov.pop("fuzzy_audit_samples", None)
                sink.append(
                    {
                        "name": name,
                        "scope": "paper_scoped" if scoped else "corpus_wide",
                        "metrics": m,
                        "coverage": cov,
                        "retrieval_latency_ms": compute_latency_summary(ret_lats),
                        "rerank_latency_ms": compute_latency_summary(rr_lats),
                        "total_latency_ms": compute_latency_summary(tot_lats),
                    }
                )
    finally:
        reranker.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    trans_lats = [r["latency_ms"] for r in translation_records]
    total_tokens = sum(int(r.get("total_tokens") or 0) for r in translation_records)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "path": str(args.vi_dataset),
            "source_split": str(args.test_split),
            "total_questions": len(vi_questions),
            "corpus_papers_indexed": len(test_split.paper_ids),
            "verification_status": "ai_authored_pending_human_review",
            "f10_feature_status": "PARTIAL",
            "verification_note": vi_payload.get("verification_note", ""),
        },
        "translation_summary": {
            "translated_count": sum(1 for r in translation_records if r.get("translated_query")),
            "latency_ms": compute_latency_summary(trans_lats),
            "total_tokens": total_tokens,
        },
        "paper_scoped_results": paper_scoped_results,
        "corpus_wide_results": corpus_wide_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Cross-Lingual (Vietnamese Query -> English Paper) V2 Benchmark",
        "",
        f"- **Questions:** `{len(vi_questions)}` (`data/eval/qasper_vi_en.json`, `verification_status=ai_authored_pending_human_review`, F10=`PARTIAL`)",
        f"- **Corpus Indexed:** `{len(test_split.paper_ids)}` QASPER `test.json` papers (`structure_512` chunks, R02 document-aware matching)",
        f"- **Translation Calls:** `{report['translation_summary']['translated_count']}/{len(vi_questions)}` (`total_tokens={total_tokens}`)",
        "",
        "## Paper-Scoped Cross-Lingual Retrieval",
        "",
        "| Config | Recall@1 | Recall@3 | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Mean Ret+RR Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in paper_scoped_results:
        m = row["metrics"]
        md.append(
            f"| `{row['name']}` | {m.get('recall@1', 0):.4f} | {m.get('recall@3', 0):.4f} | "
            f"{m.get('recall@5', 0):.4f} | {m.get('novel_precision@5', 0):.4f} | {m.get('mrr@5', 0):.4f} | "
            f"{m.get('ndcg@5', 0):.4f} | {row['total_latency_ms']['mean_ms']:.1f} |"
        )
    md.extend(
        [
            "",
            "## Corpus-Wide Cross-Lingual Retrieval (All 34 Papers Indexed)",
            "",
            "| Config | Recall@1 | Recall@3 | Recall@5 | Novel Prec@5 | MRR@5 | nDCG@5 | Wrong-Paper Filtered | Mean Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in corpus_wide_results:
        m = row["metrics"]
        cov = row["coverage"]
        md.append(
            f"| `{row['name']}` | {m.get('recall@1', 0):.4f} | {m.get('recall@3', 0):.4f} | "
            f"{m.get('recall@5', 0):.4f} | {m.get('novel_precision@5', 0):.4f} | {m.get('mrr@5', 0):.4f} | "
            f"{m.get('ndcg@5', 0):.4f} | {cov.get('wrong_paper_candidates_filtered', 0)} | "
            f"{row['total_latency_ms']['mean_ms']:.1f} |"
        )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved cross-lingual V2 benchmark -> {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
