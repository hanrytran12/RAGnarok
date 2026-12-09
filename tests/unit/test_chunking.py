from __future__ import annotations

from app.chunking.factory import create_chunker
from app.chunking.recursive_chunker import RecursiveCharacterChunker
from app.chunking.structure_chunker import StructureAwareTokenChunker
from app.core.config import Settings
from app.domain.models import (
    DocumentBlock,
    ParsedDocument,
    SourceLocation,
)


def _sample_parsed_document() -> ParsedDocument:
    intro_para = " ".join(f"intro_word_{i}" for i in range(90))
    method_para = " ".join(f"method_word_{i}" for i in range(280))
    return ParsedDocument(
        document_id="doc_test123",
        content_hash="hash_test123",
        source_filename="paper.pdf",
        title="Structured Scientific Retrieval",
        parser_type="docling",
        blocks=[
            DocumentBlock(
                block_id="b0",
                block_type="abstract",
                text="We study structure-aware chunking for scientific QA.",
                section_path=["Abstract"],
                location=SourceLocation(page_start=1, page_end=1),
                order_index=0,
            ),
            DocumentBlock(
                block_id="b1",
                block_type="paragraph",
                text=intro_para,
                section_path=["1 Introduction"],
                location=SourceLocation(page_start=1, page_end=2),
                order_index=1,
            ),
            DocumentBlock(
                block_id="b2",
                block_type="paragraph",
                text=method_para,
                section_path=["2 Methodology", "2.1 Hybrid Retrieval"],
                location=SourceLocation(page_start=2, page_end=4),
                order_index=2,
            ),
            DocumentBlock(
                block_id="b3",
                block_type="table",
                text="| Config | Recall@5 |\n|---|---|\n| Hybrid | 0.85 |",
                section_path=["3 Experiments"],
                location=SourceLocation(page_start=4, page_end=4),
                order_index=3,
            ),
        ],
    )


def test_recursive_chunker_respects_size_and_overlap():
    doc = _sample_parsed_document()
    chunker = RecursiveCharacterChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 4
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.document_id == "doc_test123" for c in chunks)
    assert all(c.source_filename == "paper.pdf" for c in chunks)
    assert all(c.parser_type == "docling" for c in chunks)
    assert all(c.token_count > 0 for c in chunks)


def test_structure_chunker_does_not_mix_unrelated_sections():
    doc = _sample_parsed_document()
    chunker = StructureAwareTokenChunker(chunk_tokens=512, overlap_tokens=64)
    chunks = chunker.chunk(doc)

    # Every chunk must belong cleanly to a single section_path
    for chunk in chunks:
        if chunk.section_path == ["Abstract"]:
            assert "intro_word_0" not in chunk.text
        if chunk.section_path == ["1 Introduction"]:
            assert "method_word_0" not in chunk.text
        if chunk.section_path == ["3 Experiments"]:
            assert chunk.block_type == "table"
            assert "method_word_0" not in chunk.text


def test_structure_chunker_splits_oversized_section_within_token_limit_and_overlap():
    doc = _sample_parsed_document()
    chunker = StructureAwareTokenChunker(chunk_tokens=256, overlap_tokens=32)
    chunks = chunker.chunk(doc)

    method_chunks = [
        c for c in chunks if c.section_path == ["2 Methodology", "2.1 Hybrid Retrieval"]
    ]
    assert len(method_chunks) >= 3
    assert all(c.token_count <= 256 for c in method_chunks)
    assert all(c.page_start == 2 and c.page_end == 4 for c in method_chunks)

    # Consecutive chunks from oversized section should share overlapping tokens
    first_tail = method_chunks[0].text.split()[-15:]
    assert any(tok in method_chunks[1].text for tok in first_tail)


def test_chunk_ids_are_deterministic_and_preserve_all_metadata_fields():
    doc = _sample_parsed_document()
    chunker = StructureAwareTokenChunker(chunk_tokens=256, overlap_tokens=32)

    c1 = chunker.chunk(doc)
    c2 = chunker.chunk(doc)

    assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
    assert len({c.chunk_id for c in c1}) == len(c1)

    sample = c1[0]
    required_attrs = (
        "document_id",
        "chunk_id",
        "document_title",
        "section_path",
        "page_start",
        "page_end",
        "block_type",
        "token_count",
        "source_filename",
        "parser_type",
    )
    for attr in required_attrs:
        assert hasattr(sample, attr)


def test_chunker_factory_selects_configured_strategy():
    s_rec = Settings(_env_file=None, chunking_strategy="recursive", chunk_size=500, chunk_overlap=50)
    assert isinstance(create_chunker(s_rec), RecursiveCharacterChunker)

    s_struct = Settings(
        _env_file=None,
        chunking_strategy="structure_aware",
        structure_chunk_tokens=256,
        structure_chunk_overlap_tokens=32,
    )
    struct = create_chunker(s_struct)
    assert isinstance(struct, StructureAwareTokenChunker)
    assert struct.chunk_tokens == 256
