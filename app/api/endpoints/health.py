from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.dependencies import get_active_collection_name, get_document_registry
from app.core.index_fingerprint import compute_index_fingerprint
from app.repositories.document_registry import DocumentRegistry
from app.schemas.response import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[DocumentRegistry, Depends(get_document_registry)],
) -> HealthResponse:
    fp = compute_index_fingerprint(settings)
    return HealthResponse(
        status="ok",
        app_version=settings.app_version,
        parser_backend=settings.parser_backend,
        chunking_strategy=settings.chunking_strategy,
        embedding_model_name=settings.embedding_model_name,
        retrieval_mode=settings.retrieval_mode,
        reranker_enabled=settings.reranker_enabled,
        reranker_model_name=settings.reranker_model_name,
        llm_provider=settings.llm_provider,
        device=settings.resolve_device(settings.embedding_device),
        indexed_documents=registry.count_documents(),
        collection_name=get_active_collection_name(settings),
        index_fingerprint=fp.fingerprint,
        retrieval_profile=settings.retrieval_profile,
    )
