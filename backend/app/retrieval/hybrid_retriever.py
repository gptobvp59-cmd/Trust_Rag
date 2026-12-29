import time
from dataclasses import dataclass
from typing import Dict, List, Tuple
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.semantic_retriever import SemanticRetriever


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_text: str
    semantic_score: float
    bm25_score: float
    hybrid_score: float
    rank: int
    fusion_method: str
    chunk_index: int = 0


class HybridRetriever:
    def __init__(self, semantic: SemanticRetriever, bm25: BM25Retriever):
        self.semantic = semantic
        self.bm25 = bm25
        self._metadata: Dict[str, Dict] = {}
        self.last_latency_ms: float = 0.0

    def set_metadata(self, metadata_by_chunk_id: Dict[str, Dict]) -> None:
        self._metadata = metadata_by_chunk_id

    @property
    def embedding_mode(self) -> str:
        return getattr(self.semantic.embedding_service, "last_mode", "HASH_FALLBACK")

    @property
    def vector_dim(self) -> int:
        return getattr(self.semantic.vector_store, "vector_dim", 0)

    def search_detailed(
        self,
        query: str,
        semantic_top_k: int = 5,
        bm25_top_k: int = 5,
        final_top_k: int = 5,
        fusion_method: str = "rrf",
        semantic_weight: float = 0.6,
        bm25_weight: float = 0.4,
        retrieval_mode: str = "hybrid",
    ) -> Tuple[List[RetrievedChunk], List[RetrievedChunk], List[RetrievedChunk]]:
        t0 = time.perf_counter()
        if not self._metadata:
            self.last_latency_ms = 0.0
            return [], [], []

        mode = (retrieval_mode or "hybrid").lower()
        use_semantic = mode in ("hybrid", "semantic")
        use_bm25 = mode in ("hybrid", "bm25")

        sem_hits = self.semantic.search(query, top_k=max(semantic_top_k, len(self._metadata))) if use_semantic else []
        bm25_hits = self.bm25.search(query, top_k=max(bm25_top_k, len(self._metadata))) if use_bm25 else []

        sem_scores = {cid: score for cid, score in sem_hits}
        sem_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(sem_hits)}
        bm_scores = {cid: score for cid, score in bm25_hits}
        bm_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_hits)}

        max_bm = max([s for _, s in bm25_hits] + [1e-9])

        def _make_chunk(cid: str, rank: int, h_score: float, method_label: str) -> RetrievedChunk:
            meta = self._metadata[cid]
            return RetrievedChunk(
                chunk_id=cid,
                document_id=meta["document_id"],
                filename=meta["filename"],
                page_number=meta["page_number"],
                chunk_text=meta["chunk_text"],
                semantic_score=round(sem_scores.get(cid, 0.0), 4),
                bm25_score=round(bm_scores.get(cid, 0.0), 4),
                hybrid_score=round(h_score, 4),
                rank=rank,
                fusion_method=method_label,
                chunk_index=meta.get("chunk_index", 0),
            )

        semantic_list = [
            _make_chunk(cid, idx + 1, score, "semantic")
            for idx, (cid, score) in enumerate(sem_hits[:semantic_top_k])
            if cid in self._metadata
        ]
        bm25_list = [
            _make_chunk(cid, idx + 1, score, "bm25")
            for idx, (cid, score) in enumerate(bm25_hits[:bm25_top_k])
            if cid in self._metadata
        ]

        if mode == "semantic":
            final = [
                _make_chunk(cid, idx + 1, score, "semantic")
                for idx, (cid, score) in enumerate(sem_hits[:final_top_k])
                if cid in self._metadata
            ]
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return semantic_list, [], final

        if mode == "bm25":
            final = [
                _make_chunk(cid, idx + 1, score / max_bm if max_bm > 0 else 0.0, "bm25")
                for idx, (cid, score) in enumerate(bm25_hits[:final_top_k])
                if cid in self._metadata
            ]
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return [], bm25_list, final

        candidate_ids = list(
            dict.fromkeys([c for c, _ in sem_hits[:semantic_top_k]] + [c for c, _ in bm25_hits[:bm25_top_k]])
        )

        rrf_k = 60
        combined: List[RetrievedChunk] = []
        seen_cids = set()
        for cid in candidate_ids:
            if cid in seen_cids or cid not in self._metadata:
                continue
            seen_cids.add(cid)
            s_score = sem_scores.get(cid, 0.0)
            b_score = bm_scores.get(cid, 0.0)
            if fusion_method == "weighted":
                weight_sum = max(1e-9, semantic_weight + bm25_weight)
                h_score = (semantic_weight * s_score + bm25_weight * (b_score / max_bm)) / weight_sum
            else:
                s_rank = sem_ranks.get(cid, len(self._metadata) + 1)
                b_rank = bm_ranks.get(cid, len(self._metadata) + 1)
                h_score = 1.0 / (rrf_k + s_rank) + 1.0 / (rrf_k + b_rank)
            combined.append(_make_chunk(cid, 0, h_score, fusion_method))

        combined.sort(key=lambda x: x.hybrid_score, reverse=True)
        final = combined[:final_top_k]
        for idx, item in enumerate(final, start=1):
            item.rank = idx
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return semantic_list, bm25_list, final

    def search(
        self,
        query: str,
        semantic_top_k: int = 5,
        bm25_top_k: int = 5,
        final_top_k: int = 5,
        fusion_method: str = "rrf",
        semantic_weight: float = 0.6,
        bm25_weight: float = 0.4,
        retrieval_mode: str = "hybrid",
    ) -> List[RetrievedChunk]:
        _, _, final = self.search_detailed(
            query,
            semantic_top_k=semantic_top_k,
            bm25_top_k=bm25_top_k,
            final_top_k=final_top_k,
            fusion_method=fusion_method,
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
            retrieval_mode=retrieval_mode,
        )
        return final

