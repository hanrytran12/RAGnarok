from __future__ import annotations

import hashlib
from typing import Protocol

from app.domain.models import DocumentChunk, ParsedDocument


def make_chunk_id(document_id: str, strategy: str, chunk_index: int, text: str) -> str:
    """Return a deterministic 24-hex-char SHA-256 identifier for a chunk."""
    payload = f"{document_id}:{strategy}:{chunk_index}:{text}".encode()
    return hashlib.sha256(payload).hexdigest()[:24]


class BaseChunker(Protocol):
    """Protocol for configurable document chunking strategies."""

    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]: ...
