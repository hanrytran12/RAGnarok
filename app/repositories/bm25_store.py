from __future__ import annotations

import json
import math
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.domain.models import DocumentChunk, RetrievedChunk
from app.retrieval.tokenizer import scientific_tokenize


class _NonNegativeBM25Okapi(BM25Okapi):
    """BM25Okapi with Lucene non-negative IDF floor so 1-2 chunk scoped searches work."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        idf_sum = 0.0
        for word, freq in nd.items():
            # Lucene BM25 IDF: always > 0 even when N=1, df=1
            idf = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            self.idf[word] = idf
            idf_sum += idf
        self.average_idf = idf_sum / len(self.idf) if self.idf else 0.0


class BM25IndexRepository:
    """Persisted JSON BM25 sparse repository sharing exact chunks with ChromaDB."""

    def __init__(
        self,
        persist_directory: str | Path,
        *,
        collection_name: str = "rag_default",
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.index_path = self.persist_directory / f"{collection_name}.json"

        self._chunks: dict[str, DocumentChunk] = {}
        self._chunk_order: list[str] = []
        self._tokenized_by_id: dict[str, list[str]] = {}
        self._global_bm25: _NonNegativeBM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        for item in raw.get("chunks", []):
            chunk = DocumentChunk.model_validate(item)
            self._chunks[chunk.chunk_id] = chunk
            self._chunk_order.append(chunk.chunk_id)
            self._tokenized_by_id[chunk.chunk_id] = scientific_tokenize(chunk.text)
        self._rebuild_global_index()

    def _save(self) -> None:
        payload = {
            "collection_name": self.collection_name,
            "chunks": [
                self._chunks[cid].model_dump() for cid in self._chunk_order
            ],
        }
        tmp_path = self.index_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        tmp_path.replace(self.index_path)

    def _rebuild_global_index(self) -> None:
        if not self._chunk_order:
            self._global_bm25 = None
            return
        corpus = [self._tokenized_by_id[cid] for cid in self._chunk_order]
        # Guard against empty token lists
        if not any(corpus):
            self._global_bm25 = None
            return
        self._global_bm25 = _NonNegativeBM25Okapi(corpus)

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        for chunk in chunks:
            if chunk.chunk_id not in self._chunks:
                self._chunk_order.append(chunk.chunk_id)
            self._chunks[chunk.chunk_id] = chunk
            self._tokenized_by_id[chunk.chunk_id] = scientific_tokenize(chunk.text)
        self._rebuild_global_index()
        self._save()

    def delete_document(self, document_id: str) -> None:
        removed = [
            cid for cid, c in self._chunks.items() if c.document_id == document_id
        ]
        if not removed:
            return
        removed_set = set(removed)
        for cid in removed:
            self._chunks.pop(cid, None)
            self._tokenized_by_id.pop(cid, None)
        self._chunk_order = [cid for cid in self._chunk_order if cid not in removed_set]
        self._rebuild_global_index()
        self._save()

    def count(self) -> int:
        return len(self._chunk_order)

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        if k <= 0 or not self._chunk_order:
            return []
        query_tokens = scientific_tokenize(query)
        if not query_tokens:
            return []

        if document_id is None:
            if self._global_bm25 is None:
                return []
            target_ids = self._chunk_order
            scores = self._global_bm25.get_scores(query_tokens)
        else:
            target_ids = [
                cid
                for cid in self._chunk_order
                if self._chunks[cid].document_id == document_id
            ]
            if not target_ids:
                return []
            scoped_corpus = [self._tokenized_by_id[cid] for cid in target_ids]
            if not any(scoped_corpus):
                return []
            scoped_bm25 = _NonNegativeBM25Okapi(scoped_corpus)
            scores = scoped_bm25.get_scores(query_tokens)

        scored_pairs = [
            (cid, float(score))
            for cid, score in zip(target_ids, scores, strict=True)
            if float(score) > 0.0
        ]
        scored_pairs.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedChunk] = []
        for rank_idx, (cid, score) in enumerate(scored_pairs[:k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[cid],
                    sparse_score=score,
                    sparse_rank=rank_idx,
                    final_score=score,
                    final_rank=rank_idx,
                )
            )
        return results
