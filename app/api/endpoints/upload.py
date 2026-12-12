from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.core.dependencies import get_document_service
from app.schemas.response import UploadResponse
from app.services.document_service import DocumentService

router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    service: Annotated[DocumentService, Depends(get_document_service)],
    force_reindex: Annotated[bool, Query()] = False,
) -> UploadResponse:
    result = await service.process_and_index(file, force_reindex=force_reindex)
    return UploadResponse(**result.model_dump())
