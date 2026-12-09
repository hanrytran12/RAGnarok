from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.exceptions import DocumentParsingError
from app.core.logging import get_logger
from app.domain.models import (
    DocumentBlock,
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
    SourceLocation,
)
from app.parsers.pypdf_parser import PyPDFParser

logger = get_logger(__name__)


def _extract_location(item: Any) -> SourceLocation:
    prov = getattr(item, "prov", None) or []
    pages = [
        int(p.page_no)
        for p in prov
        if getattr(p, "page_no", None) is not None
    ]
    if not pages:
        return SourceLocation(page_start=None, page_end=None)
    return SourceLocation(page_start=min(pages), page_end=max(pages))


def _extract_label(item: Any) -> str:
    label_obj = getattr(item, "label", None)
    if label_obj is None:
        return "text"
    val = getattr(label_obj, "value", None)
    return str(val if val is not None else label_obj).lower()


def _extract_table_markdown(item: Any, doc: Any) -> str:
    export_fn = getattr(item, "export_to_markdown", None)
    if callable(export_fn):
        try:
            text = export_fn(doc=doc)
        except TypeError:
            text = export_fn()
        if text:
            return str(text).strip()
    return str(getattr(item, "text", "") or "").strip()


class DoclingParser:
    """Scientific PDF parser built on Docling with reading order, tables, and PyPDF fallback."""

    parser_type: str = "docling"

    def __init__(
        self,
        *,
        converter: Any = None,
        enable_ocr: bool = False,
        fallback_to_pypdf: bool = True,
        fallback_parser: PyPDFParser | None = None,
    ) -> None:
        self._converter = converter
        self.enable_ocr = enable_ocr
        self.fallback_to_pypdf = fallback_to_pypdf
        self.fallback_parser = fallback_parser or PyPDFParser()

    def _get_converter(self) -> Any:
        if self._converter is not None:
            return self._converter

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pipeline_options = PdfPipelineOptions(do_ocr=self.enable_ocr)
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        return self._converter

    def parse(
        self, file_path: Path, source_filename: str, content_hash: str
    ) -> ParsedDocument:
        try:
            converter = self._get_converter()
            result = converter.convert(str(file_path))
            doc = getattr(result, "document", result)
            return self._normalize_docling_document(
                doc=doc,
                source_filename=source_filename,
                content_hash=content_hash,
            )
        except Exception as exc:
            if not self.fallback_to_pypdf:
                raise DocumentParsingError(
                    f"Docling failed to parse '{source_filename}': {exc}"
                ) from exc
            logger.warning(
                "Docling parsing failed for %s (%s: %s); falling back to PyPDFParser",
                source_filename,
                type(exc).__name__,
                exc,
            )
            fallback_doc = self.fallback_parser.parse(
                file_path, source_filename, content_hash
            )
            fallback_doc.parser_type = "pypdf_fallback"
            fallback_doc.warnings.insert(
                0,
                f"Docling parsing failed ({type(exc).__name__}: {exc}); fell back to PyPDFParser.",
            )
            for block in fallback_doc.blocks:
                # Section hierarchy remains empty on fallback
                block.section_path = []
            return fallback_doc

    def _normalize_docling_document(
        self,
        *,
        doc: Any,
        source_filename: str,
        content_hash: str,
    ) -> ParsedDocument:
        doc_id = f"doc_{content_hash[:16]}"
        title: str | None = None
        abstract: str | None = None
        blocks: list[DocumentBlock] = []
        sections_by_path: dict[tuple[str, ...], DocumentSection] = {}
        ordered_sections: list[DocumentSection] = []
        section_stack: list[tuple[int, str]] = []
        in_abstract = False

        for item, level in doc.iterate_items():
            label = _extract_label(item)
            location = _extract_location(item)

            if label == "table":
                text = _extract_table_markdown(item, doc)
            else:
                text = str(getattr(item, "text", "") or "").strip()

            if not text:
                continue

            if label == "title" and title is None:
                title = text
                continue

            if label in {"section_header", "heading", "title"}:
                lvl = int(level) if isinstance(level, int) and level > 0 else 1
                while section_stack and section_stack[-1][0] >= lvl:
                    section_stack.pop()
                section_stack.append((lvl, text))
                path = [h for _, h in section_stack]
                in_abstract = text.strip().lower() == "abstract"
                path_key = tuple(path)
                if path_key not in sections_by_path:
                    sec = DocumentSection(
                        section_id=f"{doc_id}_sec_{len(ordered_sections)}",
                        title=text,
                        level=lvl,
                        path=path,
                        blocks=[],
                    )
                    sections_by_path[path_key] = sec
                    ordered_sections.append(sec)
                continue

            if label == "table":
                block_type = "table"
            elif label in {"caption", "figure_caption"}:
                block_type = "figure_caption"
            elif label == "formula":
                block_type = "formula"
            elif label == "abstract" or in_abstract:
                block_type = "abstract"
                abstract = text if abstract is None else f"{abstract}\n{text}"
            else:
                block_type = "paragraph"

            current_path = [h for _, h in section_stack]
            block = DocumentBlock(
                block_id=f"{content_hash[:12]}_b{len(blocks)}",
                block_type=block_type,
                text=text,
                section_path=current_path,
                location=location,
                order_index=len(blocks),
            )
            blocks.append(block)
            if current_path:
                sec = sections_by_path.get(tuple(current_path))
                if sec is not None:
                    sec.blocks.append(block)

        warnings: list[str] = []
        if not blocks:
            warnings.append("Docling extracted zero content blocks from PDF.")

        return ParsedDocument(
            document_id=doc_id,
            content_hash=content_hash,
            source_filename=source_filename,
            title=title,
            abstract=abstract,
            sections=ordered_sections,
            blocks=blocks,
            parser_type=self.parser_type,
            warnings=warnings,
            metadata=DocumentMetadata(),
        )
