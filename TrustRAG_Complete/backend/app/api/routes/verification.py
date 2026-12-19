from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.api.serializers import serialize_hit, serialize_report
from backend.app.database.database import get_db
from backend.app.dependencies import build_hybrid_retriever, get_nli_verifier, get_or_create_model_config
from backend.app.verification.evidence_matcher import EvidenceMatcher
from backend.app.verification.verification_report import VerificationPipeline

router = APIRouter(prefix="/api/verification", tags=["Verification"])


class VerifyPayload(BaseModel):
    answerText: Optional[str] = None
    answer_text: Optional[str] = None
    query: str = ""
    supportThreshold: Optional[float] = None
    contradictionThreshold: Optional[float] = None


@router.post("/verify")
def verify_answer(payload: VerifyPayload, db: Session = Depends(get_db)):
    text = (payload.answerText or payload.answer_text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="answerText is required.")
    cfg = get_or_create_model_config(db)
    retriever = build_hybrid_retriever(db)
    evidence = retriever.search(payload.query or text[:200], final_top_k=cfg.final_top_k)
    matcher = EvidenceMatcher(
        get_nli_verifier(cfg.verifier_model),
        support_threshold=payload.supportThreshold or cfg.support_threshold,
        contradiction_threshold=payload.contradictionThreshold or cfg.contradiction_threshold,
    )
    report = VerificationPipeline(matcher, min_support_ratio=cfg.min_claim_support_ratio).verify(
        text, evidence
    )
    serialized = serialize_report(report)
    return {
        "report": serialized,
        "evidence": [serialize_hit(e) for e in evidence],
        "verifier_model": report.verifier_model,
        "verification_mode": report.verification_mode,
        "total_claims": report.total_claims,
        "supported_count": report.supported_count,
        "contradicted_count": report.contradicted_count,
        "unsupported_count": report.unsupported_count,
        "uncertain_count": report.uncertain_count,
        "conflict_count": report.conflict_count,
        "support_rate": report.support_rate,
        "overall_faithfulness": report.overall_faithfulness,
        "overall_status": report.overall_status,
        "claims": [c.__dict__ for c in report.claims],
    }

