from __future__ import annotations

from typing import TYPE_CHECKING

from app.core.config import get_settings
from app.repositories.document_registry import DocumentRegistry

if TYPE_CHECKING:
    from app.repositories.vector_store import VectorStoreRepository
    from app.services.chat_service import ChatService
    from app.services.document_service import DocumentService
    from app.services.embedding_service import EmbeddingService
    from app.services.intent_service import IntentService
    from app.services.llm_provider import LLMProvider

_document_registry: DocumentRegistry | None = None
_embedding_service: EmbeddingService | None = None
_vector_store: VectorStoreRepository | None = None
_document_service: DocumentService | None = None
_chat_service: ChatService | None = None
_intent_service: IntentService | None = None
_llm_provider: LLMProvider | None = None


def get_document_registry() -> DocumentRegistry:
    global _document_registry
    if _document_registry is None:
        settings = get_settings()
        _document_registry = DocumentRegistry(settings.registry_db_path)
    return _document_registry


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        from app.services.embedding_service import EmbeddingService

        _embedding_service = EmbeddingService()
    return _embedding_service


def get_vector_store() -> VectorStoreRepository:
    global _vector_store
    if _vector_store is None:
        from app.repositories.vector_store import VectorStoreRepository

        settings = get_settings()
        _vector_store = VectorStoreRepository(
            persist_directory=settings.chroma_persist_dir,
            embedding_function=get_embedding_service().model,
        )
    return _vector_store


def get_document_service() -> DocumentService:
    global _document_service
    if _document_service is None:
        from app.services.document_service import DocumentService

        settings = get_settings()
        _document_service = DocumentService(
            embedding_service=get_embedding_service(),
            vector_store=get_vector_store(),
            registry=get_document_registry(),
            settings=settings,
        )
    return _document_service


def get_intent_service() -> IntentService:
    global _intent_service
    if _intent_service is None:
        from app.services.intent_service import IntentService

        _intent_service = IntentService()
    return _intent_service


def get_llm_provider() -> LLMProvider:
    global _llm_provider
    if _llm_provider is None:
        from app.services.llm_provider import LLMProvider

        _llm_provider = LLMProvider()
    return _llm_provider


def get_chat_service() -> ChatService:
    global _chat_service
    if _chat_service is None:
        from app.services.chat_service import ChatService

        _chat_service = ChatService(
            embedding_service=get_embedding_service(),
            vector_store=get_vector_store(),
            llm_provider=get_llm_provider(),
            intent_service=get_intent_service(),
        )
    return _chat_service
