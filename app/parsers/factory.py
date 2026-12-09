from __future__ import annotations

from app.core.config import Settings, get_settings
from app.parsers.base import BasePDFParser
from app.parsers.docling_parser import DoclingParser
from app.parsers.pypdf_parser import PyPDFParser


def create_pdf_parser(settings: Settings | None = None) -> BasePDFParser:
    """Instantiate the configured scientific PDF parser."""
    cfg = settings or get_settings()
    if cfg.parser_backend == "pypdf":
        return PyPDFParser()
    return DoclingParser(
        enable_ocr=cfg.docling_enable_ocr,
        fallback_to_pypdf=cfg.parser_fallback_to_pypdf,
    )
