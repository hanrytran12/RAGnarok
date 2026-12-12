from __future__ import annotations

from app.core.config import Settings, get_settings
from app.retrieval.embeddings import SentenceTransformerEmbeddingProvider


class EmbeddingService:
    """Application-level embedding service delegating to SentenceTransformerEmbeddingProvider."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.provider = SentenceTransformerEmbeddingProvider(
            model_name=model_name or cfg.embedding_model_name,
            device=cfg.embedding_device,
            batch_size=cfg.embedding_batch_size,
            use_fp16=cfg.embedding_use_fp16,
            settings=cfg,
        )

    @property
    def model_name(self) -> str:
        return self.provider.model_name

    @property
    def dimension(self) -> int:
        return self.provider.dimension

    @property
    def load_time_ms(self) -> float:
        return self.provider.load_time_ms

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.provider.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.provider.embed_query(text)

    def unload(self) -> None:
        self.provider.unload()
