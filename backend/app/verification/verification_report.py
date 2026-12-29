from dataclasses import dataclass
from typing import List
from backend.app.retrieval.hybrid_retriever import RetrievedChunk
from backend.app.verification.claim_extractor import ClaimExtractor
from backend.app.verification.confidence import compute_answer_confidence
from backend.app.verification.evidence_matcher import ClaimVerificationResult, EvidenceMatcher


@dataclass
class VerificationReportData:
    verifier_model: str
    verification_mode: str
    total_claims: int
    supported_count: int
    contradicted_count: int
    unsupported_count: int
    uncertain_count: int
    conflict_count: int
    support_rate: float
    overall_faithfulness: float
    overall_status: str
    claims: List[ClaimVerificationResult]


class VerificationPipeline:
    def __init__(self, matcher: EvidenceMatcher, min_support_ratio: float = 0.70):
        self.matcher = matcher
        self.min_support_ratio = min_support_ratio

    def verify(self, answer_text: str, evidence_chunks: List[RetrievedChunk]) -> VerificationReportData:
        raw_claims = ClaimExtractor.extract(answer_text)
        mode = getattr(self.matcher.verifier, "last_mode", "HEURISTIC_FALLBACK")
        if not raw_claims:
            return VerificationReportData(
                verifier_model=self.matcher.verifier.model_name,
                verification_mode=mode,
                total_claims=0,
                supported_count=0,
                contradicted_count=0,
                unsupported_count=0,
                uncertain_count=0,
                conflict_count=0,
                support_rate=0.0,
                overall_faithfulness=0.0,
                overall_status="INSUFFICIENT_EVIDENCE",
                claims=[],
            )

        results = [
            self.matcher.match(idx, claim_text, evidence_chunks)
            for idx, claim_text in enumerate(raw_claims)
        ]
        # Refresh mode after score() calls triggered lazy model loading
        mode = getattr(self.matcher.verifier, "last_mode", mode)
        total = len(results)
        supported = sum(1 for r in results if r.label == "SUPPORTED")
        contradicted = sum(1 for r in results if r.label == "CONTRADICTED")
        unsupported = sum(1 for r in results if r.label == "UNSUPPORTED")
        uncertain = sum(1 for r in results if r.label == "UNCERTAIN")
        conflicts = sum(1 for r in results if getattr(r, "has_conflict", False))
        support_rate = round(supported / total, 4)
        faithfulness = compute_answer_confidence(results)

        if support_rate >= self.min_support_ratio and contradicted == 0 and conflicts == 0:
            status = "VERIFIED"
        elif not evidence_chunks or (supported == 0 and contradicted == 0):
            status = "INSUFFICIENT_EVIDENCE"
        else:
            status = "NEEDS_CORRECTION"

        return VerificationReportData(
            verifier_model=self.matcher.verifier.model_name,
            verification_mode=mode,
            total_claims=total,
            supported_count=supported,
            contradicted_count=contradicted,
            unsupported_count=unsupported,
            uncertain_count=uncertain,
            conflict_count=conflicts,
            support_rate=support_rate,
            overall_faithfulness=faithfulness,
            overall_status=status,
            claims=results,
        )

