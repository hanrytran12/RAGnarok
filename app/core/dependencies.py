from app.core.config import CHROMA_PERSIST_DIR
from app.repositories.vector_store import VectorStoreRepository
from app.services.embedding_service import EmbeddingService
from app.services.document_service import DocumentService

_embedding_service = None
_vector_store = None
_document_service = None

def get_embedding_service():
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service

def get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreRepository(persist_directory=CHROMA_PERSIST_DIR, embedding_function=get_embedding_service().model)
    return _vector_store

def get_document_service():
    global _document_service
    if _document_service is None:
        _document_service = DocumentService(embedding_service=get_embedding_service(), vector_store=get_vector_store())
    return _document_service