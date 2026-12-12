from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import torch

from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import get_settings
from app.core.index_fingerprint import compute_index_fingerprint
from app.core.logging import configure_logging, get_logger
from app.generation.context_builder import ContextBuilder, compute_available_evidence_budget
from app.parsers.docling_parser import DoclingParser
from app.parsers.pypdf_parser import PyPDFParser
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.vector_store import VectorStoreRepository, collection_name_for
from app.retrieval.embeddings import SentenceTransformerEmbeddingProvider
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.retrievers import (
    DenseRetriever,
    HybridRRFRetriever,
    SparseBM25Retriever,
)

logger = get_logger(__name__)

SAMPLE_PAPERS = [
    {
        "paper_id": "2005.11401",
        "filename": "lewis2020_rag.pdf",
        "url": "https://arxiv.org/pdf/2005.11401.pdf",
        "question": "How does RAG combine parametric and non-parametric memory for knowledge-intensive NLP tasks?",
    },
    {
        "paper_id": "1706.03762",
        "filename": "vaswani2017_attention.pdf",
        "url": "https://arxiv.org/pdf/1706.03762.pdf",
        "question": "How does scaled dot-product attention compute attention weights and why is it scaled by sqrt(d_k)?",
    },
]


def _ensure_pdf(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return
    logger.info("Downloading PDF %s -> %s", url, dest)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in resp.iter_bytes(chunk_size=65536):
                handle.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run V2 End-to-End Scientific PDF Benchmark (0 LLM calls, fingerprint + budget checked)."
    )
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/sample_pdfs"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/benchmarks/pdf_e2e_v2.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/benchmarks/pdf_e2e_v2.md"))
    args = parser.parse_args()

    settings = get_settings()
    settings.apply_cache_env()
    configure_logging(settings.log_level)

    pypdf_parser = PyPDFParser()
    docling_parser = DoclingParser(enable_ocr=settings.docling_enable_ocr, fallback_to_pypdf=True)
    chunker = StructureAwareTokenChunker(
        chunk_tokens=settings.structure_chunk_tokens,
        overlap_tokens=settings.structure_chunk_overlap_tokens,
    )
    embedder = SentenceTransformerEmbeddingProvider(
        settings.embedding_model_name,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        use_fp16=settings.embedding_use_fp16,
        settings=settings,
    )

    fp_manifest = compute_index_fingerprint(settings, embedding_dim=embedder.dimension)
    col_name = collection_name_for(
        settings.embedding_model_name,
        embedder.dimension,
        settings.chunking_strategy,
        config_fingerprint=fp_manifest.fingerprint,
    )
    work_root = Path(".cache") / f"pdf_e2e_v2_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)

    vstore = VectorStoreRepository(
        work_root / "chroma",
        collection_name=col_name,
        expected_dim=embedder.dimension,
        embedding_model=settings.embedding_model_name,
    )
    bstore = BM25IndexRepository(work_root / "bm25", collection_name=col_name)

    paper_reports: list[dict[str, Any]] = []
    doc_ids_by_file: dict[str, str] = {}

    for paper in SAMPLE_PAPERS:
        pdf_path = args.pdf_dir / paper["filename"]
        _ensure_pdf(paper["url"], pdf_path)
        content_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

        t0 = time.perf_counter()
        parsed_pypdf = pypdf_parser.parse(pdf_path, paper["filename"], content_hash)
        pypdf_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        t1 = time.perf_counter()
        parsed_docling = docling_parser.parse(pdf_path, paper["filename"], content_hash)
        docling_ms = round((time.perf_counter() - t1) * 1000.0, 1)

        chunks = chunker.chunk(parsed_docling)
        vectors = embedder.embed_documents([c.text for c in chunks])
        vstore.add_chunks(chunks, vectors)
        bstore.add_chunks(chunks)
        doc_ids_by_file[paper["filename"]] = parsed_docling.document_id

        paper_reports.append(
            {
                "paper_id": paper["paper_id"],
                "filename": paper["filename"],
                "content_sha256": content_hash,
                "document_id": parsed_docling.document_id,
                "pypdf": {
                    "parser_type": parsed_pypdf.parser_type,
                    "blocks": len(parsed_pypdf.blocks),
                    "sections": len(parsed_pypdf.sections),
                    "parse_ms": pypdf_ms,
                    "warnings": parsed_pypdf.warnings,
                },
                "docling": {
                    "parser_type": parsed_docling.parser_type,
                    "title": parsed_docling.title,
                    "blocks": len(parsed_docling.blocks),
                    "sections": len(parsed_docling.sections),
                    "tables": sum(1 for b in parsed_docling.blocks if b.block_type == "table"),
                    "captions": sum(
                        1 for b in parsed_docling.blocks if b.block_type == "figure_caption"
                    ),
                    "chunks_created": len(chunks),
                    "parse_ms": docling_ms,
                    "warnings": parsed_docling.warnings,
                },
            }
        )

    dense = DenseRetriever(embedder, vstore)
    sparse = SparseBM25Retriever(bstore)
    hybrid = HybridRRFRetriever(
        dense,
        sparse,
        mode="hybrid",
        rrf_k=settings.rrf_k,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
    )

    raw_queries: list[tuple[dict[str, str], list[Any], float]] = []
    for paper in SAMPLE_PAPERS:
        doc_id = doc_ids_by_file[paper["filename"]]
        tq0 = time.perf_counter()
        cands = hybrid.retrieve(paper["question"], 20, document_id=doc_id)
        ret_ms = (time.perf_counter() - tq0) * 1000.0
        raw_queries.append((paper, cands, ret_ms))

    embedder.unload()

    reranker = CrossEncoderReranker(
        settings.reranker_model_name,
        device=settings.reranker_device,
        batch_size=settings.reranker_batch_size,
        max_length=settings.reranker_max_length,
        use_fp16=settings.reranker_use_fp16,
        settings=settings,
    )
    ctx_builder = ContextBuilder()
    e2e_queries: list[dict[str, Any]] = []

    try:
        for paper, cands, ret_ms in raw_queries:
            reranked, rerank_ms = reranker.rerank(
                paper["question"], cands, top_k=settings.final_top_k
            )
            ev_budget = compute_available_evidence_budget(
                max_context_tokens=settings.max_context_tokens,
                max_model_input_tokens=settings.max_model_input_tokens,
                system_prompt="Scientific QA grounded prompt placeholder",
                user_query=paper["question"],
                chat_history=None,
            )
            _ctx_text, cit_map = ctx_builder.build(reranked, max_context_tokens=ev_budget)
            e2e_queries.append(
                {
                    "paper_id": paper["paper_id"],
                    "question": paper["question"],
                    "retrieval_ms": round(ret_ms, 2),
                    "rerank_ms": round(rerank_ms, 2),
                    "evidence_budget_tokens": ev_budget,
                    "top_score": round(float(reranked[0].final_score), 6) if reranked else 0.0,
                    "top_citations": [
                        {
                            "citation_id": cid,
                            "chunk_id": cit.chunk_id,
                            "section_path": cit.section_path,
                            "page_start": cit.page_start,
                            "page_end": cit.page_end,
                            "preview": cit.evidence_text[:180],
                        }
                        for cid, cit in cit_map.items()
                    ],
                }
            )
    finally:
        reranker.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "index_collection": col_name,
        "index_fingerprint": fp_manifest.fingerprint,
        "fingerprint_components": fp_manifest.model_dump(mode="json"),
        "papers": paper_reports,
        "e2e_retrieval_checks": e2e_queries,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# End-to-End Real Scientific PDF Benchmark (V2)",
        "",
        f"- **Index Fingerprint:** `{fp_manifest.fingerprint}`",
        f"- **Collection:** `{col_name}`",
        "",
        "| Paper | PyPDF Blocks | PyPDF (ms) | Docling Blocks | Sections | Tables | Captions | Chunks | Docling (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in paper_reports:
        py = p["pypdf"]
        dc = p["docling"]
        md.append(
            f"| `{p['filename']}` | {py['blocks']} | {py['parse_ms']} | {dc['blocks']} | "
            f"{dc['sections']} | {dc['tables']} | {dc['captions']} | {dc['chunks_created']} | {dc['parse_ms']} |"
        )
    md.extend(
        [
            "",
            "## Scoped Hybrid + Cross-Encoder Retrieval Checks",
            "",
            "| Paper | Ret (ms) | Rerank (ms) | Top Score | Citations Built |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for eq in e2e_queries:
        md.append(
            f"| `{eq['paper_id']}` | {eq['retrieval_ms']} | {eq['rerank_ms']} | {eq['top_score']} | {len(eq['top_citations'])} |"
        )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved PDF E2E V2 report -> {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
