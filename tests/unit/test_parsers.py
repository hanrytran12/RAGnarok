from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import DocumentParsingError
from app.parsers.docling_parser import DoclingParser
from app.parsers.factory import create_pdf_parser
from app.parsers.pypdf_parser import PyPDFParser


def _write_minimal_two_page_pdf(path: Path, page1_text: str, page2_text: str) -> Path:
    """Build a minimal valid two-page PDF containing searchable Helvetica text streams."""

    def _esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    s1 = f"BT /F1 12 Tf 72 720 Td ({_esc(page1_text)}) Tj ET".encode("latin-1")
    s2 = f"BT /F1 12 Tf 72 720 Td ({_esc(page2_text)}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 7 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        (
            b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 7 0 R >> >> /Contents 6 0 R >>\nendobj\n"
        ),
        b"5 0 obj\n<< /Length "
        + str(len(s1)).encode("ascii")
        + b" >>\nstream\n"
        + s1
        + b"\nendstream\nendobj\n",
        b"6 0 obj\n<< /Length "
        + str(len(s2)).encode("ascii")
        + b" >>\nstream\n"
        + s2
        + b"\nendstream\nendobj\n",
        b"7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(buf))
    return path


def test_pypdf_parser_preserves_page_numbers_without_fabricating_sections(tmp_path: Path):
    pdf_path = _write_minimal_two_page_pdf(
        tmp_path / "paper.pdf",
        "Scientific Retrieval Abstract on Page One",
        "Experimental Evaluation Results on Page Two",
    )
    parser = PyPDFParser()
    parsed = parser.parse(pdf_path, source_filename="paper.pdf", content_hash="abc123def456")

    assert parsed.parser_type == "pypdf"
    assert parsed.source_filename == "paper.pdf"
    assert len(parsed.blocks) == 2
    assert parsed.blocks[0].location.page_start == 1
    assert parsed.blocks[0].location.page_end == 1
    assert parsed.blocks[1].location.page_start == 2
    assert parsed.blocks[1].location.page_end == 2
    assert "Page One" in parsed.blocks[0].text
    assert "Page Two" in parsed.blocks[1].text
    # PyPDF cannot infer section structure reliably -> never fabricates section names
    assert all(block.section_path == [] for block in parsed.blocks)
    assert parsed.sections == []


def test_docling_parser_maps_headings_tables_captions_and_pages(tmp_path: Path):
    pdf_path = tmp_path / "fake.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF")

    class _FakeLabel:
        def __init__(self, value: str) -> None:
            self.value = value

    class _FakeTable:
        def __init__(self) -> None:
            self.label = _FakeLabel("table")
            self.prov = [SimpleNamespace(page_no=2)]

        def export_to_markdown(self, doc=None) -> str:
            return "| Model | F1 |\n|---|---|\n| BGE-M3 | 84.2 |"

    fake_items = [
        (SimpleNamespace(label=_FakeLabel("title"), text="Hybrid Scientific RAG", prov=[SimpleNamespace(page_no=1)]), 0),
        (SimpleNamespace(label=_FakeLabel("section_header"), text="1 Introduction", prov=[SimpleNamespace(page_no=1)]), 1),
        (SimpleNamespace(label=_FakeLabel("text"), text="Dense retrieval struggles on rare terms.", prov=[SimpleNamespace(page_no=1)]), 2),
        (SimpleNamespace(label=_FakeLabel("section_header"), text="2.1 Ablation Setup", prov=[SimpleNamespace(page_no=2)]), 2),
        (_FakeTable(), 2),
        (SimpleNamespace(label=_FakeLabel("caption"), text="Table 1: F1 comparison.", prov=[SimpleNamespace(page_no=2)]), 2),
        (SimpleNamespace(label=_FakeLabel("formula"), text="RRF(d) = sum(1 / (k + r))", prov=[SimpleNamespace(page_no=2)]), 2),
    ]

    class _FakeDoc:
        def iterate_items(self):
            return fake_items

    class _FakeConverter:
        def convert(self, path: str):
            return SimpleNamespace(document=_FakeDoc())

    parser = DoclingParser(converter=_FakeConverter(), fallback_to_pypdf=True)
    parsed = parser.parse(pdf_path, source_filename="hybrid.pdf", content_hash="hash99887766")

    assert parsed.parser_type == "docling"
    assert parsed.title == "Hybrid Scientific RAG"
    block_types = [b.block_type for b in parsed.blocks]
    assert "table" in block_types
    assert "figure_caption" in block_types
    assert "formula" in block_types

    table_block = next(b for b in parsed.blocks if b.block_type == "table")
    assert table_block.location.page_start == 2
    assert "BGE-M3" in table_block.text
    assert table_block.section_path == ["1 Introduction", "2.1 Ablation Setup"]


def test_docling_parser_falls_back_to_pypdf_with_warning_on_error(tmp_path: Path):
    pdf_path = _write_minimal_two_page_pdf(
        tmp_path / "fallback.pdf",
        "Fallback page one content",
        "Fallback page two content",
    )

    class _BrokenConverter:
        def convert(self, path: str):
            raise RuntimeError("Docling layout model unavailable")

    parser = DoclingParser(converter=_BrokenConverter(), fallback_to_pypdf=True)
    parsed = parser.parse(pdf_path, source_filename="fallback.pdf", content_hash="ff001122")

    assert parsed.parser_type == "pypdf_fallback"
    assert len(parsed.warnings) >= 1
    assert "Docling" in parsed.warnings[0]
    assert len(parsed.blocks) == 2
    assert "Fallback page one" in parsed.blocks[0].text


def test_parser_factory_selects_configured_backend():
    pypdf_settings = Settings(_env_file=None, parser_backend="pypdf")
    assert isinstance(create_pdf_parser(pypdf_settings), PyPDFParser)

    docling_settings = Settings(_env_file=None, parser_backend="docling")
    assert isinstance(create_pdf_parser(docling_settings), DoclingParser)


def test_pypdf_parser_raises_document_parsing_error_on_corrupt_bytes(tmp_path: Path):
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nbroken_stream_no_xref_at_all")

    with pytest.raises(DocumentParsingError):
        PyPDFParser().parse(corrupt_pdf, source_filename="corrupt.pdf", content_hash="deadbeef")
