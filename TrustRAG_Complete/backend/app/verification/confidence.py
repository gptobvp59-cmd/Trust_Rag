from typing import List
from backend.app.verification.evidence_matcher import ClaimVerificationResult


def compute_answer_confidence(claims: List[ClaimVerificationResult]) -> float:
    if not claims:
        return 0.0
    support_rate = sum(1 for c in claims if c.label == "SUPPORTED") / len(claims)
    avg_entailment = sum(c.entailment_score for c in claims) / len(claims)
    return round(0.65 * avg_entailment + 0.35 * support_rate, 4)
