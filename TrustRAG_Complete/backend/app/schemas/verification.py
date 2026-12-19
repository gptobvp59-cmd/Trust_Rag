from typing import List, Optional
from pydantic import BaseModel


class ClaimVerificationOut(BaseModel):
    claim_index: int
    claim_text: str
    label: str
    confidence: float
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    source_document: Optional[str] = None
    source_page: Optional[int] = None


class VerificationRequest(BaseModel):
    answer_text: str
    query: str = ""


class VerificationReportOut(BaseModel):
    verifier_model: str
    total_claims: int
    supported_count: int
    contradicted_count: int
    unsupported_count: int
    uncertain_count: int
    support_rate: float
    overall_faithfulness: float
    overall_status: str
    claims: List[ClaimVerificationOut]
