from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from app.domain.models import DocumentChunk, RetrievedChunk
from app.retrieval.reranker import CrossEncoderReranker, NoOpReranker


def _cand(cid: str, text: str, rrf_rank: int, rrf_score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=cid,
            document_id="doc_1",
            text=text,
            chunk_index=rrf_rank,
        ),
        rrf_rank=rrf_rank,
        rrf_score=rrf_score,
        final_rank=rrf_rank,
        final_score=rrf_score,
    )


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self,
        pairs,
        *,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ):
        self.calls.append(
            {
                "pairs": list(pairs),
                "padding": padding,
                "truncation": truncation,
                "max_length": max_length,
            }
        )
        batch_n = len(pairs)
        return {
            "input_ids": torch.ones((batch_n, 6), dtype=torch.long),
            "attention_mask": torch.ones((batch_n, 6), dtype=torch.long),
        }


class _RecordingCrossEncoderModel:
    def __init__(self, scores_in_order: list[float]) -> None:
        self._scores = list(scores_in_order)
        self._offset = 0
        self.eval_called = False
        self.device_target = None
        self.grad_enabled_during_call: list[bool] = []
        self.received_attention_masks: list[tuple[int, ...]] = []

    def eval(self):
        self.eval_called = True
        return self

    def to(self, target):
        self.device_target = target
        return self

    def __call__(self, **inputs):
        self.grad_enabled_during_call.append(torch.is_grad_enabled())
        assert "attention_mask" in inputs
        self.received_attention_masks.append(tuple(inputs["attention_mask"].shape))
        bsz = inputs["input_ids"].shape[0]
        slice_scores = self._scores[self._offset : self._offset + bsz]
        self._offset += bsz
        # Return shape (bsz, 1) logits
        return SimpleNamespace(logits=torch.tensor(slice_scores, dtype=torch.float32).unsqueeze(-1))


def test_reranker_reorders_candidates_by_score_and_preserves_rrf_rank():
    tokenizer = _RecordingTokenizer()
    # Logits: c1=-2.0 (low), c2=3.0 (highest), c3=0.5 (middle)
    model = _RecordingCrossEncoderModel([-2.0, 3.0, 0.5])
    reranker = CrossEncoderReranker(
        model_name="fake-reranker",
        device="cpu",
        batch_size=2,
        max_length=256,
        use_fp16=False,
        tokenizer=tokenizer,
        model=model,
    )

    candidates = [
        _cand("c1", "Unrelated text", rrf_rank=1, rrf_score=0.032),
        _cand("c2", "Exact answer passage", rrf_rank=2, rrf_score=0.030),
        _cand("c3", "Partial context", rrf_rank=3, rrf_score=0.028),
    ]
    reranked, latency_ms = reranker.rerank("What is the exact answer?", candidates, top_k=2)

    assert latency_ms >= 0.0
    assert [r.chunk.chunk_id for r in reranked] == ["c2", "c3"]
    assert reranked[0].final_rank == 1
    assert reranked[1].final_rank == 2
    assert reranked[0].rrf_rank == 2
    assert reranked[0].rrf_score == pytest.approx(0.030)
    assert reranked[0].rerank_score is not None
    assert reranked[0].rerank_score > reranked[1].rerank_score
    assert reranked[0].final_score == pytest.approx(reranked[0].rerank_score)


def test_reranker_batches_pairs_with_attention_mask_and_no_grad():
    tokenizer = _RecordingTokenizer()
    model = _RecordingCrossEncoderModel([0.1, 1.5, -0.5, 2.2, 0.3])
    reranker = CrossEncoderReranker(
        model_name="fake-reranker",
        device="cpu",
        batch_size=2,
        max_length=128,
        use_fp16=False,
        tokenizer=tokenizer,
        model=model,
    )

    cands = [_cand(f"c{i}", f"Passage {i}", rrf_rank=i + 1, rrf_score=0.01) for i in range(5)]
    reranked, _ = reranker.rerank("Test query", cands, top_k=5)

    assert len(reranked) == 5
    # 5 items with batch_size=2 -> 3 batches: sizes 2, 2, 1
    assert [len(c["pairs"]) for c in tokenizer.calls] == [2, 2, 1]
    assert all(c["max_length"] == 128 for c in tokenizer.calls)
    assert model.eval_called is True
    assert model.grad_enabled_during_call == [False, False, False]
    assert model.received_attention_masks == [(2, 6), (2, 6), (1, 6)]


def test_reranker_bypass_leaves_pipeline_intact():
    cands = [
        _cand("c1", "First", rrf_rank=1, rrf_score=0.032),
        _cand("c2", "Second", rrf_rank=2, rrf_score=0.030),
        _cand("c3", "Third", rrf_rank=3, rrf_score=0.025),
    ]
    bypass = NoOpReranker()
    out, latency_ms = bypass.rerank("q", cands, top_k=2)
    assert latency_ms == 0.0
    assert [r.chunk.chunk_id for r in out] == ["c1", "c2"]
    assert out[0].rerank_score is None
    assert out[0].rrf_rank == 1


def test_reranker_handles_empty_candidates():
    reranker = CrossEncoderReranker(
        model_name="fake",
        device="cpu",
        tokenizer=_RecordingTokenizer(),
        model=_RecordingCrossEncoderModel([]),
    )
    out, latency_ms = reranker.rerank("query", [], top_k=5)
    assert out == []
    assert latency_ms == 0.0


def test_reranker_ensure_loaded_initializes_once_under_concurrency(monkeypatch):
    import transformers

    load_calls = 0
    call_lock = threading.Lock()
    barrier = threading.Barrier(4)

    class _SlowTok:
        @staticmethod
        def from_pretrained(name):
            time.sleep(0.05)
            return _RecordingTokenizer()

    class _SlowModel:
        @staticmethod
        def from_pretrained(name, **kwargs):
            nonlocal load_calls
            time.sleep(0.05)
            with call_lock:
                load_calls += 1
            return _RecordingCrossEncoderModel([])

    monkeypatch.setattr(transformers, "AutoTokenizer", _SlowTok)
    monkeypatch.setattr(transformers, "AutoModelForSequenceClassification", _SlowModel)

    reranker = CrossEncoderReranker(model_name="fake-concurrent", device="cpu", use_fp16=False)

    def _worker():
        barrier.wait()
        return reranker.ensure_loaded()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [fut.result() for fut in [pool.submit(_worker) for _ in range(4)]]

    assert load_calls == 1
    assert all(res[1] is results[0][1] for res in results)
