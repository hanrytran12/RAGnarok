from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.generation.context_builder import ContextBuilder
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

# Real open-access scientific papers from arXiv with test questions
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


def _download_pdf(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return
    logger.info("Downloading sample research PDF %s -> %s", url, dest)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in resp.iter_bytes(chunk_size=65536):
                handle.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end real PDF ingestion & retrieval evaluation (PyPDF vs Docling)."
    )
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/sample_pdfs"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/benchmarks"))
    args = parser.parse_args()

    settings = get_settings()
    settings.apply_cache_env()
    configure_logging(settings.log_level)

    pypdf_parser = PyPDFParser()
    docling_parser = DoclingParser(enable_ocr=False, fallback_to_pypdf=True)
    chunker = StructureAwareTokenChunker(chunk_tokens=512, overlap_tokens=64)
    embedder = SentenceTransformerEmbeddingProvider(
        "BAAI/bge-m3",
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        use_fp16=settings.embedding_use_fp16,
        settings=settings,
    )

    col_name = collection_name_for("BAAI/bge-m3", embedder.dimension, "pdf_e2e_512")
    work_root = args.pdf_dir / "index_e2e"
    vstore = VectorStoreRepository(
        work_root / "chroma",
        collection_name=col_name,
        expected_dim=embedder.dimension,
        embedding_model="BAAI/bge-m3",
    )
    bstore = BM25IndexRepository(work_root / "bm25", collection_name=col_name)

    paper_reports: list[dict[str, Any]] = []
    doc_ids_by_file: dict[str, str] = {}

    for paper in SAMPLE_PAPERS:
        pdf_path = args.pdf_dir / paper["filename"]
        _download_pdf(paper["url"], pdf_path)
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
    hybrid = HybridRRFRetriever(dense, sparse, mode="hybrid", rrf_k=60)

    # Retrieve hybrid candidates before unloading embedder and loading reranker
    raw_queries: list[tuple[dict[str, str], list[Any]]] = []
    for paper in SAMPLE_PAPERS:
        doc_id = doc_ids_by_file[paper["filename"]]
        cands = hybrid.retrieve(paper["question"], 15, document_id=doc_id)
        raw_queries.append((paper, cands))

    embedder.unload()

    reranker = CrossEncoderReranker(
        "BAAI/bge-reranker-v2-m3",
        device=settings.reranker_device,
        batch_size=settings.reranker_batch_size,
        max_length=settings.reranker_max_length,
        use_fp16=settings.reranker_use_fp16,
        settings=settings,
    )
    ctx_builder = ContextBuilder()
    e2e_queries: list[dict[str, Any]] = []

    try:
        for paper, cands in raw_queries:
            reranked, rerank_ms = reranker.rerank(paper["question"], cands, top_k=5)
            _, cit_map = ctx_builder.build(reranked, max_context_tokens=2000)
            e2e_queries.append(
                {
                    "paper_id": paper["paper_id"],
                    "question": paper["question"],
                    "rerank_ms": round(rerank_ms, 2),
                    "top_citations": [
                        {
                            "citation_id": cid,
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

    summary = {"papers": paper_reports, "e2e_retrieval_checks": e2e_queries}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "pdf_e2e_report.json"
    out_md = args.output_dir / "pdf_e2e_report.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# End-to-End Real Scientific PDF Benchmark",
        "",
        "| Paper | PyPDF Blocks | PyPDF (ms) | Docling Parser | Docling Blocks | Sections | Tables | Chunks | Docling (ms) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for p in paper_reports:
        py = p["pypdf"]
        dc = p["docling"]
        md_lines.append(
            f"| `{p['filename']}` | {py['blocks']} | {py['parse_ms']} | `{dc['parser_type']}` | "
            f"{dc['blocks']} | {dc['sections']} | {dc['tables']} | {dc['chunks_created']} | {dc['parse_ms']} |"
        )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Saved PDF E2E report to %s and %s", out_json, out_md)


if __name__ == "__main__":
    main()
