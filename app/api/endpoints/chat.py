from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.dependencies import get_chat_service
from app.schemas.request import ChatRequest
from app.schemas.response import ChatResponse
from app.services.chat_service import ChatService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    result = await service.chat(
        request.message,
        document_id=request.document_id,
        top_k=request.top_k,
        language=request.language,
        retrieval_profile=request.retrieval_profile,
        enable_rerank=request.enable_rerank,
        enable_query_rewrite=request.enable_query_rewrite,
        chat_history=request.chat_history,
    )
    return ChatResponse(**result)
