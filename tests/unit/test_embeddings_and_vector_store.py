from __future__ import annotations

from pathlib import Path

import pytest

from app.core.exceptions import EmbeddingMismatchError
from app.domain.models import DocumentChunk
from app.repositories.vector_store import VectorStoreRepository, collection_name_for


def _make_chunk(
    chunk_id: str,
    document_id: str,
    text: str,
    *,
    section_path: list[str] | None = None,
    page_start: int | None = 1,
    page_end: int | None = 1,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_title=f"Title for {document_id}",
        text=text,
        section_path=section_path or [],
        page_start=page_start,
        page_end=page_end,
        block_type="paragraph",
        token_count=len(text.split()),
        source_filename=f"{document_id}.pdf",
        parser_type="docling",
        chunk_index=0,
    )


def test_collection_name_isolates_minilm_and_bgem3():
    c_minilm = collection_name_for("all-MiniLM-L6-v2", 384, "recursive")
    c_bgem3 = collection_name_for("BAAI/bge-m3", 1024, "structure_aware")
    c_bgem3_rec = collection_name_for("BAAI/bge-m3", 1024, "recursive")

    assert c_minilm != c_bgem3
    assert c_bgem3 != c_bgem3_rec
    for name in (c_minilm, c_bgem3, c_bgem3_rec):
        assert 3 <= len(name) <= 63


def test_vector_store_converts_cosine_distance_to_similarity_and_roundtrips_metadata(
    tmp_path: Path,
):
    repo = VectorStoreRepository(
        persist_directory=tmp_path / "chroma",
        collection_name="test_cosine_4d",
        expected_dim=4,
        embedding_model="stub-4d",
    )
    chunks = [
        _make_chunk(
            "c_exact",
            "doc_1",
            "Exact match chunk",
            section_path=["1 Intro", "1.1 Scope"],
            page_start=2,
            page_end=3,
        ),
        _make_chunk(
            "c_ortho",
            "doc_1",
            "Orthogonal chunk",
            section_path=[],
            page_start=None,
            page_end=None,
        ),
    ]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    repo.add_chunks(chunks, embeddings=embeddings)

    results = repo.search([1.0, 0.0, 0.0, 0.0], k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c_exact"
    assert results[0].dense_rank == 1
    assert results[0].dense_score is not None
    assert results[0].dense_score > results[1].dense_score
    assert results[0].dense_score == pytest.approx(1.0, abs=1e-4)
    assert results[1].dense_score == pytest.approx(0.0, abs=1e-4)

    # Verify list & nullable metadata round-trip cleanly
    assert results[0].chunk.section_path == ["1 Intro", "1.1 Scope"]
    assert results[0].chunk.page_start == 2
    assert results[0].chunk.page_end == 3
    assert results[1].chunk.section_path == []
    assert results[1].chunk.page_start is None
    assert results[1].chunk.page_end is None


def test_vector_store_rejects_mismatched_embedding_dimension(tmp_path: Path):
    chroma_dir = tmp_path / "chroma"
    repo_4d = VectorStoreRepository(
        persist_directory=chroma_dir,
        collection_name="shared_name",
        expected_dim=4,
        embedding_model="model-a",
    )
    chunk = _make_chunk("c1", "doc_1", "Hello world")
    repo_4d.add_chunks([chunk], embeddings=[[1.0, 0.0, 0.0, 0.0]])

    # Writing wrong embedding dim to existing repo fails
    with pytest.raises(EmbeddingMismatchError):
        repo_4d.add_chunks([chunk], embeddings=[[1.0, 0.0, 0.0]])

    # Re-opening same collection with incompatible expected_dim fails immediately
    with pytest.raises(EmbeddingMismatchError):
        VectorStoreRepository(
            persist_directory=chroma_dir,
            collection_name="shared_name",
            expected_dim=8,
            embedding_model="model-b",
        )


def test_vector_store_document_scoped_filter(tmp_path: Path):
    repo = VectorStoreRepository(
        persist_directory=tmp_path / "chroma",
        collection_name="scoped_test",
        expected_dim=4,
        embedding_model="stub-4d",
    )
    chunks = [
        _make_chunk("c_d1", "doc_A", "Doc A text"),
        _make_chunk("c_d2", "doc_B", "Doc B text"),
    ]
    repo.add_chunks(
        chunks,
        embeddings=[[0.9, 0.1, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    )

    scoped = repo.search([1.0, 0.0, 0.0, 0.0], k=5, document_id="doc_A")
    assert len(scoped) == 1
    assert scoped[0].chunk.document_id == "doc_A"
    assert scoped[0].chunk.chunk_id == "c_d1"
