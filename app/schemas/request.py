from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain.models import ChatTurn


class ChatRequest(BaseModel):
    """Request payload for scientific paper question answering."""

    message: str = Field(..., min_length=1)
    document_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    language: str | None = None
    enable_rerank: bool | None = None
    enable_query_rewrite: bool | None = None
    chat_history: list[ChatTurn] | None = None
