from __future__ import annotations

from typing import TYPE_CHECKING

from app.services.intent_service import IntentService

if TYPE_CHECKING:
    from app.repositories.vector_store import VectorStoreRepository
    from app.services.embedding_service import EmbeddingService
    from app.services.llm_provider import LLMProvider

class ChatService:
    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStoreRepository, llm_provider: LLMProvider, intent_service: IntentService):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.llm_provider = llm_provider
        self.intent_service = intent_service

    async def chat(self, message: str, k: int = 3, thresold: float = 1.0) -> dict:
        query_embedding = self.embedding_service.embed_query(message)

        results = self.vector_store.search_similar(query_embedding, k=k)

        relevant_chunks = []
        for doc, distance in results:
            if distance < thresold:
                relevant_chunks.append(doc.page_content)

        if relevant_chunks:
            context = "\n\n".join(relevant_chunks)
            system_prompt = ("Bạn là trợ lý AI thông minh. Chỉ trả lời dựa trên ngữ cảnh được cung cấp. "
                "Nếu không có đủ thông tin trong ngữ cảnh, hãy nói 'Tôi không tìm thấy trong tài liệu.'")
            user_prompt = f"Ngữ cảnh:\n{context}\n\nCâu hỏi: {message}\n\nTrả lời:"
            answer = await self.llm_provider.generate(system_prompt, user_prompt)
            return {
                "answer": answer,
                "sources": relevant_chunks,
                "type": "rag"
            }
        else:
            answer = await self.intent_service.handle(message)
            return {
                "answer": answer,
                "sources": [],
                "type": "intent"
            }
        
            


        
                
    