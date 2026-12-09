from __future__ import annotations

from app.chunking.base import BaseChunker
from app.chunking.recursive_chunker import RecursiveCharacterChunker
from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import Settings, get_settings


def create_chunker(settings: Settings | None = None) -> BaseChunker:
    """Instantiate the configured chunking strategy."""
    cfg = settings or get_settings()
    if cfg.chunking_strategy == "recursive":
        return RecursiveCharacterChunker(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
    return StructureAwareTokenChunker(
        chunk_tokens=cfg.structure_chunk_tokens,
        overlap_tokens=cfg.structure_chunk_overlap_tokens,
    )
