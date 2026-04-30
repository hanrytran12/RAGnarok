from langchain_community.vectorstores import Chroma

class VectorStoreRepository:
    def __init__(self, persist_directory: str, embedding_function):
        self.store = Chroma(persist_directory=persist_directory, embedding_function=embedding_function)
    
    def add_document(self, chunks):
        self.store.add_documents(chunks)
        self.store.persist()

    def search_similar(self, query_embedding, k=3):
        return self.store.similarity_search_by_vector_with_relevance_scores(embedding=query_embedding, k=k)
        

        