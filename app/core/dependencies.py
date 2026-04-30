from app.core.config import CHROMA_PERSIST_DIR
from app.repositories.vector_store import VectorStoreRepository
from app.services.embedding_service import EmbeddingService
from app.services.document_service import DocumentService
from app.services.chat_service import ChatService
from app.services.intent_service import IntentService
from app.services.llm_provider import LLMProvider

_embedding_service = None
_vector_store = None
_document_service = None
_chat_service = None
_intent_service = None
_llm_provider = None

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

def get_intent_service():
    global _intent_service
    if _intent_service is None:
        _intent_service = IntentService()
    return _intent_service

def get_llm_provider():
    global _llm_provider
    if _llm_provider is None:
        _llm_provider = LLMProvider()
    return _llm_provider

def get_chat_service():
    global _chat_service
    if _chat_service is None:
        _chat_service = ChatService(embedding_service=get_embedding_service(), vector_store=get_vector_store(), llm_provider=get_llm_provider(), intent_service=get_intent_service())
    return _chat_service