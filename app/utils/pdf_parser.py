from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.domain.models import DocumentChunk, ParsedDocument
from app.parsers.pypdf_parser import PyPDFParser


def parse_pdf_to_parsed_document(file_path: str | Path) -> ParsedDocument:
    """Parse a PDF using the baseline PyPDFParser."""
    path = Path(file_path)
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return PyPDFParser().parse(
        file_path=path,
        source_filename=path.name,
        content_hash=content_hash,
    )


def parse_pdf_to_chunks(file_path: str | Path) -> list[DocumentChunk]:
    """Backward-compatible helper parsing a PDF into baseline recursive chunks."""
    parsed = parse_pdf_to_parsed_document(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks: list[DocumentChunk] = []
    idx = 0
    for block in parsed.blocks:
        for piece in splitter.split_text(block.text):
            cleaned = piece.strip()
            if not cleaned:
                continue
            cid = hashlib.sha256(
                f"{parsed.document_id}:recursive:{idx}:{cleaned}".encode()
            ).hexdigest()[:24]
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    document_id=parsed.document_id,
                    document_title=parsed.title,
                    text=cleaned,
                    section_path=block.section_path,
                    page_start=block.location.page_start,
                    page_end=block.location.page_end,
                    block_type=block.block_type,
                    token_count=len(cleaned.split()),
                    source_filename=parsed.source_filename,
                    parser_type=parsed.parser_type,
                    chunk_index=idx,
                )
            )
            idx += 1
    return chunks
