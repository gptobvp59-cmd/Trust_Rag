from typing import List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000)
    provider: Optional[str] = None
    model: Optional[str] = None
    adaptive_enabled: bool = True


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    semantic_top_k: int = 5
    bm25_top_k: int = 5
    final_top_k: int = 5
    fusion_method: str = "rrf"


class QueryAnalysisSchema(BaseModel):
    original_query: str
    normalized_query: str
    keywords: List[str]
    requires_multi_doc: bool
    expanded_queries: List[str]
    route: str
