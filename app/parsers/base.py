from __future__ import annotations

from pathlib import Path
from typing import Protocol

from app.domain.models import ParsedDocument


class BasePDFParser(Protocol):
    """Protocol implemented by all scientific PDF parsers."""

    def parse(
        self, file_path: Path, source_filename: str, content_hash: str
    ) -> ParsedDocument: ...
