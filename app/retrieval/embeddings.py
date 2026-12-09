from __future__ import annotations

import gc
import threading
import time
from typing import Any, Protocol

import torch

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_KNOWN_EMBEDDING_DIMS: dict[str, int] = {
    "all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "BAAI/bge-m3": 1024,
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-base": 768,
    "intfloat/multilingual-e5-large": 1024,
}


class EmbeddingProvider(Protocol):
    """Protocol for dense document and query embedding providers."""

    model_name: str
    device: str
    load_time_ms: float

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def unload(self) -> None: ...


class SentenceTransformerEmbeddingProvider:
    """Configurable SentenceTransformer embedder supporting fp16 CUDA execution and unload."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str = "auto",
        batch_size: int = 8,
        use_fp16: bool = True,
        normalize_embeddings: bool = True,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        cfg.apply_cache_env()

        self.model_name = model_name or cfg.embedding_model_name
        self.device = cfg.resolve_device(device)  # type: ignore[arg-type]
        self.batch_size = batch_size
        self.use_fp16 = use_fp16 and self.device == "cuda"
        self.normalize_embeddings = normalize_embeddings
        self.load_time_ms: float = 0.0
        self._load_lock = threading.Lock()
        self._model: Any = None
        self._dimension: int | None = _KNOWN_EMBEDDING_DIMS.get(self.model_name)

        is_e5 = "multilingual-e5" in self.model_name.lower()
        self._query_prefix = "query: " if is_e5 else ""
        self._doc_prefix = "passage: " if is_e5 else ""

    def ensure_loaded(self) -> Any:
        """Lazily initialize the SentenceTransformer model on the configured device."""
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model

            from sentence_transformers import SentenceTransformer

            t0 = time.perf_counter()
            model_kwargs: dict[str, Any] = {}
            if self.use_fp16:
                model_kwargs["dtype"] = torch.float16

            logger.info(
                "Loading embedding model %s (device=%s, fp16=%s, batch_size=%d)",
                self.model_name,
                self.device,
                self.use_fp16,
                self.batch_size,
            )
            try:
                loaded_model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    model_kwargs=model_kwargs or None,
                )
            except TypeError:
                # Older transformers/backends may expect torch_dtype instead of dtype
                fallback_kwargs = {"torch_dtype": torch.float16} if self.use_fp16 else None
                loaded_model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    model_kwargs=fallback_kwargs,
                )

            self.load_time_ms = (time.perf_counter() - t0) * 1000.0
            dim_fn = getattr(loaded_model, "get_embedding_dimension", None) or getattr(
                loaded_model, "get_sentence_embedding_dimension", None
            )
            dim = dim_fn() if callable(dim_fn) else None
            if dim is not None:
                self._dimension = int(dim)
            self._model = loaded_model
            return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension
        self.ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self.ensure_loaded()
        prepared = [f"{self._doc_prefix}{t}" for t in texts] if self._doc_prefix else texts
        with torch.inference_mode():
            vectors = model.encode(
                prepared,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        model = self.ensure_loaded()
        prepared = f"{self._query_prefix}{text}" if self._query_prefix else text
        with torch.inference_mode():
            vector = model.encode(
                prepared,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vector.tolist()

    def unload(self) -> None:
        """Release model weights and clear CUDA cache."""
        with self._load_lock:
            if self._model is not None:
                del self._model
                self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
