from fastapi.param_functions import Depends
from fastapi import APIRouter, UploadFile, File
from app.services.document_service import DocumentService
from app.core.dependencies import get_document_service

router = APIRouter()

@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    service: DocumentService = Depends(get_document_service)
):
    num_chunks = await service.process_and_index(file)
    return {
        "message": "Upload successful",
        "filename": file.filename,
        "num_chunks": num_chunks
    }
    