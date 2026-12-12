from __future__ import annotations

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking.base import make_chunk_id
from app.domain.models import DocumentChunk, ParsedDocument


class RecursiveCharacterChunker:
    """Baseline character-based recursive text chunker preserving document provenance."""

    strategy_name: str = "recursive"

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " "],
        )
        self._encoding = tiktoken.get_encoding(encoding_name)

    def _count_tokens(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))

    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        chunk_idx = 0

        for block in document.blocks:
            if not block.text.strip():
                continue
            for piece in self._splitter.split_text(block.text):
                cleaned = piece.strip()
                if not cleaned:
                    continue
                chunks.append(
                    DocumentChunk(
                        chunk_id=make_chunk_id(
                            document.document_id, self.strategy_name, chunk_idx, cleaned
                        ),
                        document_id=document.document_id,
                        document_title=document.title,
                        text=cleaned,
                        section_path=list(block.section_path),
                        source_block_ids=[block.block_id],
                        page_start=block.location.page_start,
                        page_end=block.location.page_end,
                        block_type=block.block_type,
                        token_count=self._count_tokens(cleaned),
                        source_filename=document.source_filename,
                        parser_type=document.parser_type,
                        chunk_index=chunk_idx,
                    )
                )
                chunk_idx += 1

        return chunks
