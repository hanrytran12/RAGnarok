from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.models import DocumentChunk, RetrievedChunk
from app.evaluation.metrics import compute_latency_summary
from app.evaluation.qasper import QasperDatasetSplit, QasperQuestion, load_qasper_split
from app.evaluation.runner import (
    AblationExperimentConfig,
    BenchmarkRunner,
    ChunkingSpec,
    _build_retriever,
    _chunk_split,
    _evaluate_candidates_against_qasper,
)
from app.retrieval.query_translation import QueryTranslator
from app.retrieval.reranker import NoOpReranker
from app.services.llm_provider import create_llm_provider

logger = get_logger(__name__)
_TECH_TERM_RE = re.compile(r"\b[A-Z]{2,}[0-9A-Za-z-]*\b")


def _build_question_objs(vi_payload: dict[str, Any]) -> list[QasperQuestion]:
    questions: list[QasperQuestion] = []
    for row in vi_payload["questions"]:
        questions.append(
            QasperQuestion(
                question_id=row["question_id"],
                paper_id=row["paper_id"],
                paper_title=row.get("paper_title", ""),
                question=row["question_vi"],
                reference_answers=row.get("reference_answers", []),
                annotated_evidence=row.get("annotated_evidence", []),
                unanswerable=False,
            )
        )
    return questions


async def _translate_vi_queries(
    vi_rows: list[dict[str, Any]],
    *,
    request_delay: float,
    cache_path: Path,
) -> list[dict[str, Any]]:
    cached_by_qid: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        for rec in raw_cache.get("translation_records", []):
            if rec.get("translated_query"):
                cached_by_qid[rec["question_id"]] = rec

    if all(row["question_id"] in cached_by_qid for row in vi_rows):
        logger.info("Reusing all %d cached VI->EN dev translations from %s", len(vi_rows), cache_path)
        return [cached_by_qid[row["question_id"]] for row in vi_rows]

    settings = get_settings().model_copy(update={"llm_max_retries": 5})
    llm = create_llm_provider(settings)
    translator = QueryTranslator(llm)
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(vi_rows):
        qid = row["question_id"]
        if qid in cached_by_qid:
            records.append(cached_by_qid[qid])
            continue
        res = await translator.translate_if_needed(row["question_vi"])
        src_terms = set(_TECH_TERM_RE.findall(row.get("question_en", "")))
        trans_text = res.translated_query or ""
        preserved_terms = [t for t in sorted(src_terms) if t in trans_text]
        missing_terms = [t for t in sorted(src_terms) if t not in trans_text]
        rec = {
            "question_id": qid,
            "paper_id": row["paper_id"],
            "question_en_reference": row.get("question_en", ""),
            "question_vi": row["question_vi"],
            "translated_query": res.translated_query,
            "latency_ms": round(res.latency_ms, 2),
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "preserved_tech_terms": preserved_terms,
            "missing_tech_terms": missing_terms,
        }
        records.append(rec)
        # Persist progressively after each API call so quota is never wasted
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(UTC).isoformat(),
                    "translation_records": records,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        if idx < len(vi_rows) - 1 and request_delay > 0:
            await asyncio.sleep(request_delay)
    return records


def _eval_strategy(
    *,
    name: str,
    retriever: Any,
    reranker: Any,
    vi_questions: list[QasperQuestion],
    trans_by_qid: dict[str, str | None],
    use_translated_sparse: bool,
    use_translated_rerank: bool,
    candidate_k: int,
    final_top_k: int,
    paper_scoped: bool,
    dev_split: QasperDatasetSplit,
    paper_map: dict[str, str],
    indexed_chunks_by_paper: dict[str, list[DocumentChunk]],
) -> dict[str, Any]:
    eval_ks = tuple(k for k in (1, 3, 5) if k <= final_top_k) or (final_top_k,)
    cands_by_qid: dict[str, list[RetrievedChunk]] = {}
    retrieval_lats: list[float] = []
    rerank_lats: list[float] = []
    total_lats: list[float] = []

    for q in vi_questions:
        doc_filter = q.paper_id if paper_scoped else None
        trans_q = trans_by_qid.get(q.question_id)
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

        rr_query = trans_q if (use_translated_rerank and trans_q) else q.question
        if not isinstance(reranker, NoOpReranker):
            final_cands, rr_ms = reranker.rerank(rr_query, cands, top_k=final_top_k)
        else:
            t1 = time.perf_counter()
            final_cands = list(cands[:final_top_k])
            rr_ms = (time.perf_counter() - t1) * 1000.0

        cands_by_qid[q.question_id] = final_cands
        retrieval_lats.append(ret_ms)
        rerank_lats.append(rr_ms)
        total_lats.append(ret_ms + rr_ms)

    summary, coverage_stats = _evaluate_candidates_against_qasper(
        vi_questions,
        cands_by_qid,
        ks=eval_ks,
        split=dev_split,
        paper_id_map=paper_map,
        indexed_chunks_by_paper=indexed_chunks_by_paper,
    )
    return {
        "strategy": name,
        "scope": "paper_scoped" if paper_scoped else "corpus_wide",
        "metrics": summary,
        "coverage": {k: v for k, v in coverage_stats.items() if k != "fuzzy_audit_samples"},
        "retrieval_latency_ms": compute_latency_summary(retrieval_lats),
        "rerank_latency_ms": compute_latency_summary(rerank_lats),
        "retrieval_plus_rerank_latency_ms": compute_latency_summary(total_lats),
    }


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# R08 Vietnamese-to-English Development Profile Evaluation",
        "",
        f"- **Dataset:** `{report['dataset']}` ({report['total_questions']} dev questions, ZERO overlap with inspected `test.json` and held-out `fresh_test.json`)",
        f"- **Corpus Indexed:** `{report['corpus_split']}` ({report['corpus_papers']} papers, `structure_aware` 512 tokens)",
        f"- **Translation Calls Executed:** {report['translation_summary']['translated_count']}/{report['total_questions']}",
        f"- **Mean Translation Latency:** {report['translation_summary']['latency_ms']['mean_ms']:.1f} ms | **Total Tokens:** {report['translation_summary']['total_tokens']}",
        "",
        "## Corpus-Wide Dev Retrieval Comparison (Harder Multi-Paper Setting)",
        "",
        "| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Mean Ret+RR Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["corpus_wide_results"]:
        m = row["metrics"]
        lat = row["retrieval_plus_rerank_latency_ms"]["mean_ms"]
        lines.append(
            f"| `{row['strategy']}` | {m.get('recall@1', 0.0):.4f} | {m.get('recall@3', 0.0):.4f} | "
            f"{m.get('recall@5', 0.0):.4f} | {m.get('mrr@5', 0.0):.4f} | {m.get('ndcg@5', 0.0):.4f} | {lat:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Paper-Scoped Dev Retrieval Comparison",
            "",
            "| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Mean Ret+RR Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["paper_scoped_results"]:
        m = row["metrics"]
        lat = row["retrieval_plus_rerank_latency_ms"]["mean_ms"]
        lines.append(
            f"| `{row['strategy']}` | {m.get('recall@1', 0.0):.4f} | {m.get('recall@3', 0.0):.4f} | "
            f"{m.get('recall@5', 0.0):.4f} | {m.get('mrr@5', 0.0):.4f} | {m.get('ndcg@5', 0.0):.4f} | {lat:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Translation Trace & Technical Terminology Check",
            "",
            f"- Missing English uppercase acronyms in translated queries: {report['translation_summary']['total_missing_tech_terms']}",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate all 5 R08 Vietnamese-to-English retrieval strategies on QASPER dev subset."
    )
    parser.add_argument("--vi-dev", type=Path, default=Path("data/eval/qasper_vi_en_dev.json"))
    parser.add_argument("--dev-split", type=Path, default=Path("data/qasper/splits/dev.json"))
    parser.add_argument(
        "--translations-cache",
        type=Path,
        default=Path("reports/validation/vi_dev_translations_cache.json"),
    )
    parser.add_argument("--request-delay", type=float, default=4.5)
    parser.add_argument("--final-top-k", type=int, default=5)
    parser.add_argument("--out-json", type=Path, default=Path("reports/validation/vi_dev_profile_eval.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/validation/vi_dev_profile_eval.md"))
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)

    vi_payload = json.loads(args.vi_dev.read_text(encoding="utf-8"))
    dev_split: QasperDatasetSplit = load_qasper_split(args.dev_split)
    vi_questions = _build_question_objs(vi_payload)

    # Verify strict isolation vs test/fresh splits
    vi_pids = {q.paper_id for q in vi_questions}
    for sp_path in (Path("data/qasper/splits/test.json"), Path("data/qasper/splits/fresh_test.json")):
        if sp_path.exists():
            sp = load_qasper_split(sp_path)
            overlap = vi_pids & set(sp.paper_ids)
            if overlap:
                raise RuntimeError(f"Paper overlap detected between dev VI eval and {sp_path}: {overlap}")

    translation_records = asyncio.run(
        _translate_vi_queries(
            vi_payload["questions"],
            request_delay=args.request_delay,
            cache_path=args.translations_cache,
        )
    )
    trans_by_qid = {r["question_id"]: r["translated_query"] for r in translation_records}

    chunking_spec = ChunkingSpec(
        name="structure_512",
        strategy="structure_aware",
        chunk_tokens=settings.structure_chunk_tokens,
        overlap_tokens=settings.structure_chunk_overlap_tokens,
    )
    dev_chunks, dev_chunks_by_paper = _chunk_split(dev_split, chunking_spec)
    paper_map = {p: p for p in dev_split.paper_ids}

    runner = BenchmarkRunner(work_dir=".cache/vi_dev_indexes", settings=settings)
    embedder = runner._embedding_factory(
        "BAAI/bge-m3",
        device=settings.embedding_device,
        batch_size=8,
        use_fp16=True,
    )
    vstore, bstore, _ = runner._build_indexes(
        split_label="vi_dev",
        chunks=dev_chunks,
        chunking_name="structure_512_BAAI_bge-m3",
        embedder=embedder,
        build_dense=True,
        build_sparse=True,
    )

    reranker = runner._reranker_factory(
        "BAAI/bge-reranker-v2-m3",
        device=settings.reranker_device,
        batch_size=8,
        max_length=settings.reranker_max_length,
        use_fp16=True,
    )
    noop_reranker = NoOpReranker()

    dense_cfg = AblationExperimentConfig(name="vi_dense", retrieval_mode="dense", embedding_model="BAAI/bge-m3")
    hybrid_cfg = AblationExperimentConfig(
        name="vi_hybrid",
        retrieval_mode="hybrid",
        embedding_model="BAAI/bge-m3",
        rrf_k=settings.rrf_k,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
    )
    dense_ret = _build_retriever(dense_cfg, embedder, vstore, bstore)
    hybrid_ret = _build_retriever(hybrid_cfg, embedder, vstore, bstore)

    strategies = [
        ("1_bgem3_dense_raw_vi", dense_ret, noop_reranker, False, False, args.final_top_k),
        ("2_bgem3_hybrid_rrf_raw_vi", hybrid_ret, noop_reranker, False, False, args.final_top_k),
        ("3_bgem3_hybrid_translated_bm25", hybrid_ret, noop_reranker, True, False, args.final_top_k),
        ("4_bgem3_hybrid_rerank_raw_vi", hybrid_ret, reranker, False, False, max(args.final_top_k, 20)),
        ("5_bgem3_hybrid_rerank_translated_en", hybrid_ret, reranker, True, True, max(args.final_top_k, 20)),
    ]

    corpus_wide_results: list[dict[str, Any]] = []
    paper_scoped_results: list[dict[str, Any]] = []
    try:
        for s_name, ret, rr, tr_sparse, tr_rerank, ck in strategies:
            corpus_wide_results.append(
                _eval_strategy(
                    name=s_name,
                    retriever=ret,
                    reranker=rr,
                    vi_questions=vi_questions,
                    trans_by_qid=trans_by_qid,
                    use_translated_sparse=tr_sparse,
                    use_translated_rerank=tr_rerank,
                    candidate_k=ck,
                    final_top_k=args.final_top_k,
                    paper_scoped=False,
                    dev_split=dev_split,
                    paper_map=paper_map,
                    indexed_chunks_by_paper=dev_chunks_by_paper,
                )
            )
            paper_scoped_results.append(
                _eval_strategy(
                    name=s_name,
                    retriever=ret,
                    reranker=rr,
                    vi_questions=vi_questions,
                    trans_by_qid=trans_by_qid,
                    use_translated_sparse=tr_sparse,
                    use_translated_rerank=tr_rerank,
                    candidate_k=ck,
                    final_top_k=args.final_top_k,
                    paper_scoped=True,
                    dev_split=dev_split,
                    paper_map=paper_map,
                    indexed_chunks_by_paper=dev_chunks_by_paper,
                )
            )
    finally:
        reranker.unload()
        embedder.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    trans_lats = [r["latency_ms"] for r in translation_records]
    total_tokens = sum(int(r.get("total_tokens") or 0) for r in translation_records)
    total_missing_terms = sum(len(r.get("missing_tech_terms", [])) for r in translation_records)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": str(args.vi_dev),
        "total_questions": len(vi_questions),
        "corpus_split": str(args.dev_split),
        "corpus_papers": dev_split.total_papers,
        "translation_summary": {
            "translated_count": sum(1 for r in translation_records if r["translated_query"]),
            "latency_ms": compute_latency_summary(trans_lats),
            "total_tokens": total_tokens,
            "total_missing_tech_terms": total_missing_terms,
        },
        "translation_records": translation_records,
        "corpus_wide_results": corpus_wide_results,
        "paper_scoped_results": paper_scoped_results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_md(report), encoding="utf-8")
    print(f"Saved R08 VI dev eval to {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
