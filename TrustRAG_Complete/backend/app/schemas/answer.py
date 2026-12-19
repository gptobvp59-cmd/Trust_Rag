from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class CitationOut(BaseModel):
    filename: str
    page_number: int
    chunk_id: str
    score: float


class AnswerResponse(BaseModel):
    answer_id: str
    query: str
    initial_answer: str
    final_answer: str
    status: str
    confidence: float
    provider: str
    model: str
    latency_ms: int
    iterations_count: int
    retrieval_attempts: int
    citations: List[CitationOut] = []
    verification_report: Optional[Dict[str, Any]] = None
    correction_history: List[Dict[str, Any]] = []
