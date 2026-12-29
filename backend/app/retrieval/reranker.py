from typing import List
from backend.app.retrieval.hybrid_retriever import RetrievedChunk


class SimpleReranker:
    @staticmethod
    def rerank(hits: List[RetrievedChunk], query: str) -> List[RetrievedChunk]:
        q_terms = set(query.lower().split())
        if not q_terms:
            return hits
        scored = []
        for hit in hits:
            overlap = sum(1 for t in q_terms if t in hit.chunk_text.lower())
            boosted = hit.hybrid_score + 0.02 * overlap
            hit.hybrid_score = round(boosted, 4)
            scored.append(hit)
        scored.sort(key=lambda x: x.hybrid_score, reverse=True)
        for i, h in enumerate(scored, start=1):
            h.rank = i
        return scored
