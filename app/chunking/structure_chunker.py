from __future__ import annotations

import tiktoken

from app.chunking.base import make_chunk_id
from app.domain.models import DocumentBlock, DocumentChunk, ParsedDocument


def _merge_page_span(blocks: list[DocumentBlock]) -> tuple[int | None, int | None]:
    starts = [b.location.page_start for b in blocks if b.location.page_start is not None]
    ends = [b.location.page_end for b in blocks if b.location.page_end is not None]
    if not starts and not ends:
        return None, None
    all_pages = starts + ends
    return min(all_pages), max(all_pages)


class StructureAwareTokenChunker:
    """Section-respecting, token-budgeted chunker preserving academic hierarchy."""

    strategy_name: str = "structure_aware"

    def __init__(
        self,
        chunk_tokens: int = 512,
        overlap_tokens: int = 64,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = min(max(0, overlap_tokens), chunk_tokens - 1)
        self._encoding = tiktoken.get_encoding(encoding_name)

    def _encode(self, text: str) -> list[int]:
        return self._encoding.encode(text, disallowed_special=())

    def _split_oversized_text(self, text: str) -> list[str]:
        tokens = self._encode(text)
        if len(tokens) <= self.chunk_tokens:
            return [text.strip()] if text.strip() else []

        stride = max(1, self.chunk_tokens - self.overlap_tokens)
        slices: list[str] = []
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_tokens, len(tokens))
            window_text = self._encoding.decode(tokens[start:end]).strip()
            if window_text:
                # Guard against BPE boundary re-encoding drift
                re_encoded = self._encode(window_text)
                if len(re_encoded) > self.chunk_tokens:
                    window_text = self._encoding.decode(
                        re_encoded[: self.chunk_tokens]
                    ).strip()
                if window_text:
                    slices.append(window_text)
            if end >= len(tokens):
                break
            start += stride
        return slices

    def _emit_chunk(
        self,
        *,
        chunks: list[DocumentChunk],
        document: ParsedDocument,
        text: str,
        section_path: list[str],
        source_block_ids: list[str],
        page_start: int | None,
        page_end: int | None,
        block_type: str,
    ) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        idx = len(chunks)
        token_count = len(self._encode(cleaned))
        chunks.append(
            DocumentChunk(
                chunk_id=make_chunk_id(
                    document.document_id, self.strategy_name, idx, cleaned
                ),
                document_id=document.document_id,
                document_title=document.title,
                text=cleaned,
                section_path=list(section_path),
                source_block_ids=list(source_block_ids),
                page_start=page_start,
                page_end=page_end,
                block_type=block_type,
                token_count=token_count,
                source_filename=document.source_filename,
                parser_type=document.parser_type,
                chunk_index=idx,
            )
        )

    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        buffer_blocks: list[DocumentBlock] = []
        buffer_section: tuple[str, ...] | None = None

        def flush_buffer() -> None:
            nonlocal buffer_blocks, buffer_section
            if not buffer_blocks:
                return
            combined_text = "\n\n".join(b.text.strip() for b in buffer_blocks if b.text.strip())
            page_start, page_end = _merge_page_span(buffer_blocks)
            types = {b.block_type for b in buffer_blocks}
            dominant_type = buffer_blocks[0].block_type if len(types) == 1 else "paragraph"
            block_ids = [b.block_id for b in buffer_blocks]
            self._emit_chunk(
                chunks=chunks,
                document=document,
                text=combined_text,
                section_path=list(buffer_section or []),
                source_block_ids=block_ids,
                page_start=page_start,
                page_end=page_end,
                block_type=dominant_type,
            )
            buffer_blocks = []
            buffer_section = None

        for block in document.blocks:
            text = block.text.strip()
            if not text:
                continue
            sec_key = tuple(block.section_path)

            # Never mix unrelated sections or merge special blocks (tables/captions/formulas)
            if buffer_blocks and (
                sec_key != buffer_section
                or block.block_type in {"table", "figure_caption", "formula"}
            ):
                flush_buffer()

            # Oversized or special structured blocks are emitted/split directly within their own boundary
            block_tokens = len(self._encode(text))
            if (
                block.block_type in {"table", "figure_caption", "formula"}
                or block_tokens > self.chunk_tokens
            ):
                flush_buffer()
                for part in self._split_oversized_text(text):
                    self._emit_chunk(
                        chunks=chunks,
                        document=document,
                        text=part,
                        section_path=list(sec_key),
                        source_block_ids=[block.block_id],
                        page_start=block.location.page_start,
                        page_end=block.location.page_end,
                        block_type=block.block_type,
                    )
                continue

            if not buffer_blocks:
                buffer_blocks = [block]
                buffer_section = sec_key
                continue

            candidate_text = "\n\n".join(b.text.strip() for b in buffer_blocks) + "\n\n" + text
            if len(self._encode(candidate_text)) <= self.chunk_tokens:
                buffer_blocks.append(block)
            else:
                flush_buffer()
                buffer_blocks = [block]
                buffer_section = sec_key

        flush_buffer()
        return chunks
