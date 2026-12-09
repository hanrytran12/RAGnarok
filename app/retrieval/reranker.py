from __future__ import annotations

import gc
import threading
import time
from typing import Any, Protocol

import torch

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.domain.models import RetrievedChunk

logger = get_logger(__name__)


class BaseReranker(Protocol):
    """Protocol for second-stage reranking components."""

    load_time_ms: float

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> tuple[list[RetrievedChunk], float]: ...

    def unload(self) -> None: ...


class NoOpReranker:
    """Bypass reranker preserving first-stage retrieval scores and ordering."""

    load_time_ms: float = 0.0

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> tuple[list[RetrievedChunk], float]:
        if not candidates or top_k <= 0:
            return [], 0.0
        sliced = [
            item.model_copy(update={"final_rank": idx})
            for idx, item in enumerate(candidates[:top_k], start=1)
        ]
        return sliced, 0.0

    def unload(self) -> None:
        return None


class CrossEncoderReranker:
    """Multilingual PyTorch cross-encoder reranker (BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
        use_fp16: bool = True,
        tokenizer: Any = None,
        model: Any = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        cfg.apply_cache_env()

        self.model_name = model_name or cfg.reranker_model_name
        self.device = cfg.resolve_device(device)  # type: ignore[arg-type]
        self.batch_size = max(1, batch_size)
        self.max_length = max(32, max_length)
        self.use_fp16 = use_fp16 and self.device == "cuda"
        self.load_time_ms: float = 0.0
        self._load_lock = threading.Lock()
        self._tokenizer = tokenizer
        self._model = model

        if self._model is not None:
            self._model.eval()
            self._model.to(self.device)

    def ensure_loaded(self) -> tuple[Any, Any]:
        """Lazily load tokenizer and sequence classification model in eval mode."""
        if self._tokenizer is not None and self._model is not None:
            return self._tokenizer, self._model

        with self._load_lock:
            if self._tokenizer is not None and self._model is not None:
                return self._tokenizer, self._model

            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            t0 = time.perf_counter()
            logger.info(
                "Loading cross-encoder reranker %s (device=%s, fp16=%s, max_length=%d)",
                self.model_name,
                self.device,
                self.use_fp16,
                self.max_length,
            )
            loaded_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            load_kwargs: dict[str, Any] = {}
            if self.use_fp16:
                load_kwargs["dtype"] = torch.float16
            try:
                loaded_model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, **load_kwargs
                )
            except TypeError:
                if self.use_fp16:
                    loaded_model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_name, torch_dtype=torch.float16
                    )
                else:
                    loaded_model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_name
                    )
            loaded_model.eval()
            loaded_model.to(self.device)
            self.load_time_ms = (time.perf_counter() - t0) * 1000.0
            self._tokenizer = loaded_tokenizer
            self._model = loaded_model
            return self._tokenizer, self._model

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> tuple[list[RetrievedChunk], float]:
        """Score (query, candidate) pairs with no gradients and return sorted top-k."""
        if not candidates or top_k <= 0:
            return [], 0.0

        tokenizer, model = self.ensure_loaded()
        model.eval()

        t0 = time.perf_counter()
        scores: list[float] = []

        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            pairs = [(query, cand.chunk.text) for cand in batch]
            encoded = tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            model_inputs = {
                key: tensor.to(self.device)
                for key, tensor in encoded.items()
                if hasattr(tensor, "to")
            }
            with torch.inference_mode():
                outputs = model(**model_inputs)
                logits = outputs.logits
                if logits.ndim == 2 and logits.shape[-1] > 1:
                    logits = logits[:, 1]
                else:
                    logits = logits.view(-1)
                probs = torch.sigmoid(logits.float()).detach().cpu().tolist()
                scores.extend(float(p) for p in probs)

        reranked: list[RetrievedChunk] = []
        for cand, score in zip(candidates, scores, strict=True):
            reranked.append(
                cand.model_copy(
                    update={
                        "rerank_score": score,
                        "final_score": score,
                    }
                )
            )

        reranked.sort(
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -1.0),
                -(item.rrf_score if item.rrf_score is not None else -1.0),
                item.chunk.chunk_id,
            )
        )
        sliced = [
            item.model_copy(update={"final_rank": idx})
            for idx, item in enumerate(reranked[:top_k], start=1)
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return sliced, latency_ms

    def unload(self) -> None:
        """Release model/tokenizer weights and clear CUDA cache."""
        with self._load_lock:
            if self._model is not None:
                del self._model
                self._model = None
            if self._tokenizer is not None:
                del self._tokenizer
                self._tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
