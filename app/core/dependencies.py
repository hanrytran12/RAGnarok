from __future__ import annotations

from app.chunking.factory import create_chunker
from app.core.config import Settings, get_settings
from app.core.index_fingerprint import compute_index_fingerprint
from app.generation.abstention import AbstentionPolicy
from app.generation.abstention_profiles import AbstentionProfileRegistry
from app.generation.citation_validator import CitationValidator
from app.generation.context_builder import ContextBuilder
from app.generation.query_rewriter import QueryRewriter
from app.parsers.factory import create_pdf_parser
from app.repositories.bm25_store import BM25IndexRepository
from app.repositories.document_registry import DocumentRegistry
from app.repositories.vector_store import VectorStoreRepository, collection_name_for
from app.retrieval.query_translation import QueryTranslator
from app.retrieval.reranker import BaseReranker, CrossEncoderReranker, NoOpReranker
from app.retrieval.retrievers import (
    DenseRetriever,
    HybridRRFRetriever,
    SparseBM25Retriever,
)
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.intent_service import IntentService
from app.services.llm_provider import BaseLLMProvider, create_llm_provider

_document_registry: DocumentRegistry | None = None
_embedding_service: EmbeddingService | None = None
_vector_store: VectorStoreRepository | None = None
_bm25_store: BM25IndexRepository | None = None
_document_service: DocumentService | None = None
_reranker: BaseReranker | None = None
_chat_service: ChatService | None = None
_intent_service: IntentService | None = None
_llm_provider: BaseLLMProvider | None = None


def reset_dependencies() -> None:
    """Clear cached singleton instances (useful in tests or config reloads)."""
    global _document_registry, _embedding_service, _vector_store, _bm25_store
    global _document_service, _reranker, _chat_service, _intent_service, _llm_provider
    _document_registry = None
    _embedding_service = None
    _vector_store = None
    _bm25_store = None
    _document_service = None
    _reranker = None
    _chat_service = None
    _intent_service = None
    _llm_provider = None


def get_active_collection_name(settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    emb = get_embedding_service()
    fp = compute_index_fingerprint(cfg, embedding_dim=emb.dimension)
    return collection_name_for(
        cfg.embedding_model_name,
        emb.dimension,
        cfg.chunking_strategy,
        config_fingerprint=fp.short_hash,
    )


def get_document_registry() -> DocumentRegistry:
    global _document_registry
    if _document_registry is None:
        settings = get_settings()
        _document_registry = DocumentRegistry(settings.registry_db_path)
    return _document_registry


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        settings = get_settings()
        _embedding_service = EmbeddingService(settings=settings)
    return _embedding_service


def get_vector_store() -> VectorStoreRepository:
    global _vector_store
    if _vector_store is None:
        settings = get_settings()
        emb = get_embedding_service()
        col_name = get_active_collection_name(settings)
        _vector_store = VectorStoreRepository(
            persist_directory=settings.chroma_persist_dir,
            collection_name=col_name,
            expected_dim=emb.dimension,
            embedding_model=settings.embedding_model_name,
        )
    return _vector_store


def get_bm25_store() -> BM25IndexRepository:
    global _bm25_store
    if _bm25_store is None:
        settings = get_settings()
        col_name = get_active_collection_name(settings)
        _bm25_store = BM25IndexRepository(
            persist_directory=settings.bm25_persist_dir,
            collection_name=col_name,
        )
    return _bm25_store


def get_document_service() -> DocumentService:
    global _document_service
    if _document_service is None:
        settings = get_settings()
        emb = get_embedding_service()
        fp = compute_index_fingerprint(settings, embedding_dim=emb.dimension)
        _document_service = DocumentService(
            embedding_service=emb,
            vector_store=get_vector_store(),
            bm25_store=get_bm25_store(),
            registry=get_document_registry(),
            parser=create_pdf_parser(settings),
            chunker=create_chunker(settings),
            settings=settings,
            collection_name=get_active_collection_name(settings),
            index_fingerprint=fp.fingerprint,
            fingerprint_manifest=fp,
        )
    return _document_service


def get_intent_service() -> IntentService:
    global _intent_service
    if _intent_service is None:
        _intent_service = IntentService()
    return _intent_service


def get_reranker() -> BaseReranker:
    global _reranker
    if _reranker is None:
        settings = get_settings()
        if settings.reranker_enabled:
            _reranker = CrossEncoderReranker(
                model_name=settings.reranker_model_name,
                device=settings.reranker_device,
                batch_size=settings.reranker_batch_size,
                max_length=settings.reranker_max_length,
                use_fp16=settings.reranker_use_fp16,
                settings=settings,
            )
        else:
            _reranker = NoOpReranker()
    return _reranker


def get_llm_provider() -> BaseLLMProvider:
    global _llm_provider
    if _llm_provider is None:
        _llm_provider = create_llm_provider(get_settings())
    return _llm_provider


def get_chat_service() -> ChatService:
    global _chat_service
    if _chat_service is None:
        settings = get_settings()
        dense = DenseRetriever(
            embedding_provider=get_embedding_service().provider,
            vector_store=get_vector_store(),
        )
        sparse = SparseBM25Retriever(bm25_store=get_bm25_store())
        retriever = HybridRRFRetriever(
            dense_retriever=dense,
            sparse_retriever=sparse,
            mode=settings.retrieval_mode,
            rrf_k=settings.rrf_k,
            dense_top_k=settings.dense_top_k,
            sparse_top_k=settings.sparse_top_k,
            dense_weight=settings.rrf_dense_weight,
            sparse_weight=settings.rrf_sparse_weight,
        )
        llm_provider = get_llm_provider()
        _chat_service = ChatService(
            retriever=retriever,
            llm_provider=llm_provider,
            intent_service=get_intent_service(),
            reranker=get_reranker(),
            context_builder=ContextBuilder(),
            citation_validator=CitationValidator(),
            abstention_policy=(
                AbstentionPolicy(min_evidence_score=settings.min_evidence_score)
                if settings.min_evidence_score is not None
                else None
            ),
            profile_registry=AbstentionProfileRegistry.from_json_file(
                settings.abstention_profiles_path
            ),
            query_translator=QueryTranslator(llm_provider),
            query_rewriter=QueryRewriter(llm_provider),
            settings=settings,
        )
    return _chat_service
