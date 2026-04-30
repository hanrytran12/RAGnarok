from langchain_community.embeddings import SentenceTransformerEmbeddings
from app.core.config import EMBEDDING_MODEL_NAME

class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    def embed_documents(self, texts: list[str]):
        return self.model.embed_documents(texts)

    def embed_query(self, text: str):
        return self.model.embed_query(text)