import os
import shutil
from fastapi import UploadFile
from app.utils.pdf_parser import parse_pdf_to_chunks
from app.repositories.vector_store import VectorStoreRepository
from app.services.embedding_service import EmbeddingService
from app.core.config import TEMP_DIR

class DocumentService:
    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStoreRepository):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
   
    async def process_and_index(self, file: UploadFile) -> int:
        os.makedirs(TEMP_DIR, exist_ok=True)

        tmp_path = os.path.join(TEMP_DIR, file.filename)
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            chunks = parse_pdf_to_chunks(tmp_path)
            self.vector_store.add_document(chunks)
            return len(chunks)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)