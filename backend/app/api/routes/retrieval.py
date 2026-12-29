from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from backend.app.api.serializers import serialize_hit, serialize_query_analysis
from backend.app.core.query_processor import QueryProcessor
from backend.app.database.database import get_db
from backend.app.dependencies import build_hybrid_retriever, get_or_create_model_config

router = APIRouter(prefix="/api/retrieval", tags=["Retrieval"])


class SearchPayload(BaseModel):
    query: str = Field(..., min_length=2)
    semanticTopK: Optional[int] = None
    bm25TopK: Optional[int] = None
    finalTopK: Optional[int] = None
    fusionMethod: Optional[str] = None
    semantic_top_k: Optional[int] = None
    bm25_top_k: Optional[int] = None
    final_top_k: Optional[int] = None
    fusion_method: Optional[str] = None


@router.post("/search")
def hybrid_search(payload: SearchPayload, db: Session = Depends(get_db)):
    cfg = get_or_create_model_config(db)
    try:
        q_info = QueryProcessor().process(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sem_k = payload.semanticTopK or payload.semantic_top_k or cfg.semantic_top_k
    bm_k = payload.bm25TopK or payload.bm25_top_k or cfg.bm25_top_k
    fin_k = payload.finalTopK or payload.final_top_k or cfg.final_top_k
    fusion = payload.fusionMethod or payload.fusion_method or cfg.fusion_method

    retriever = build_hybrid_retriever(db)
    sem_hits, bm25_hits, hybrid_hits = retriever.search_detailed(
        q_info.normalized_query,
        semantic_top_k=sem_k,
        bm25_top_k=bm_k,
        final_top_k=fin_k,
        fusion_method=fusion,
        semantic_weight=cfg.semantic_weight,
        bm25_weight=cfg.bm25_weight,
    )

    serialized_hybrid = [serialize_hit(h) for h in hybrid_hits]
    return {
        "analysis": serialize_query_analysis(q_info),
        "query": q_info.normalized_query,
        "semanticResults": [serialize_hit(h) for h in sem_hits],
        "bm25Results": [serialize_hit(h) for h in bm25_hits],
        "hybridResults": serialized_hybrid,
        "embeddingProvider": cfg.embedding_model,
        "embeddingModel": cfg.embedding_model,
        "embeddingMode": retriever.embedding_mode,
        "vectorDim": retriever.vector_dim,
        "retrievalLatencyMs": retriever.last_latency_ms,
        "query_analysis": q_info.__dict__,
        "results": [h.__dict__ for h in hybrid_hits],
    }

