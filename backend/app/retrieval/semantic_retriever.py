from typing import List, Tuple
from backend.app.retrieval.embeddings import EmbeddingService
from backend.app.retrieval.vector_store import FaissVectorStore


class SemanticRetriever:
    def __init__(self, embedding_service: EmbeddingService, vector_store: FaissVectorStore):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        query_vec = self.embedding_service.encode([query])[0]
        return self.vector_store.search(query_vec, top_k=top_k)
