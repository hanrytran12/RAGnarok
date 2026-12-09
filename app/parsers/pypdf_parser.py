from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.exceptions import DocumentParsingError
from app.domain.models import (
    DocumentBlock,
    DocumentMetadata,
    ParsedDocument,
    SourceLocation,
)


class PyPDFParser:
    """Baseline/fallback PDF parser preserving 1-based page numbers without inventing sections."""

    parser_type: str = "pypdf"

    def parse(
        self, file_path: Path, source_filename: str, content_hash: str
    ) -> ParsedDocument:
        try:
            reader = PdfReader(str(file_path))

            title: str | None = None
            if reader.metadata and getattr(reader.metadata, "title", None):
                candidate = str(reader.metadata.title).strip()
                if candidate:
                    title = candidate

            blocks: list[DocumentBlock] = []
            warnings: list[str] = []
            empty_pages = 0

            for page_idx, page in enumerate(reader.pages, start=1):
                raw_text = (page.extract_text() or "").strip()
                if not raw_text:
                    empty_pages += 1
                    continue
                blocks.append(
                    DocumentBlock(
                        block_id=f"{content_hash[:12]}_p{page_idx}",
                        block_type="page_text",
                        text=raw_text,
                        section_path=[],
                        location=SourceLocation(page_start=page_idx, page_end=page_idx),
                        order_index=len(blocks),
                    )
                )
        except (PyPdfError, OSError, ValueError) as exc:
            raise DocumentParsingError(
                f"Failed to parse PDF '{source_filename}': {exc}",
                details={"filename": source_filename},
            ) from exc

        if empty_pages > 0:
            warnings.append(
                f"PyPDFParser extracted empty text on {empty_pages}/{len(reader.pages)} pages."
            )

        return ParsedDocument(
            document_id=f"doc_{content_hash[:16]}",
            content_hash=content_hash,
            source_filename=source_filename,
            title=title,
            abstract=None,
            sections=[],
            blocks=blocks,
            parser_type=self.parser_type,
            warnings=warnings,
            metadata=DocumentMetadata(extra={"num_pages": len(reader.pages)}),
        )
