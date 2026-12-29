from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.app.api.routes.queries import QueryPayload, persist_pipeline_result
from backend.app.database.database import get_db
from backend.app.database.models import (
    Claim,
    CorrectionIteration,
    GeneratedAnswer,
    RetrievalResult,
    VerificationReport,
)
from backend.app.dependencies import build_controller

router = APIRouter(prefix="/api/correction", tags=["Correction"])


@router.post("/run")
def run_correction(payload: QueryPayload, db: Session = Depends(get_db)):
    try:
        controller = build_controller(db, provider_name=payload.provider)
        result = controller.run(payload.query, model=payload.model, adaptive=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return persist_pipeline_result(db, result, model_arg=payload.model)


@router.get("/{run_id}")
def get_correction_run(run_id: str, db: Session = Depends(get_db)):
    ans = db.query(GeneratedAnswer).filter(GeneratedAnswer.id == run_id).first()
    if not ans:
        raise HTTPException(status_code=404, detail="Correction run not found.")
    claims = (
        db.query(Claim).filter(Claim.answer_id == run_id).order_by(Claim.claim_index.asc()).all()
    )
    iterations = (
        db.query(CorrectionIteration)
        .filter(CorrectionIteration.answer_id == run_id)
        .order_by(CorrectionIteration.iteration_number.asc(), CorrectionIteration.created_at.asc())
        .all()
    )
    retrieval_results = (
        db.query(RetrievalResult)
        .filter(RetrievalResult.answer_id == run_id)
        .order_by(RetrievalResult.rank_position.asc())
        .all()
    )
    report = db.query(VerificationReport).filter(VerificationReport.answer_id == run_id).first()

    return {
        "answer": {
            "id": ans.id,
            "query_text": ans.query_text,
            "normalized_query": ans.normalized_query,
            "initial_answer": ans.initial_answer,
            "final_answer": ans.final_answer,
            "status": ans.status,
            "confidence": ans.confidence,
            "provider": ans.provider,
            "model": ans.model,
            "generation_mode": getattr(ans, "generation_mode", "LLM"),
            "latency_ms": ans.latency_ms,
            "iterations_count": ans.iterations_count,
            "retrieval_attempts": ans.retrieval_attempts,
            "citations_json": ans.citations_json,
            "initial_report_json": getattr(ans, "initial_report_json", "{}"),
            "created_at": ans.created_at.isoformat() if ans.created_at else "",
        },
        "claims": [
            {
                "id": c.id,
                "claim_index": c.claim_index,
                "claim_text": c.claim_text,
                "verification_label": c.verification_label,
                "confidence": c.confidence,
                "entailment_score": c.entailment_score,
                "contradiction_score": c.contradiction_score,
                "neutral_score": c.neutral_score,
                "source_document": c.source_document,
                "source_page": c.source_page,
                "supporting_evidence": c.supporting_evidence,
                "contradicting_evidence": c.contradicting_evidence,
                "has_conflict": bool(getattr(c, "has_conflict", False)),
                "classification_reason": getattr(c, "classification_reason", ""),
            }
            for c in claims
        ],
        "iterations": [
            {
                "id": it.id,
                "iteration_number": it.iteration_number,
                "decision": it.decision,
                "reason": it.reason,
                "rewritten_query": it.rewritten_query,
                "additional_chunks_count": it.additional_chunks_count,
                "candidate_answer": it.candidate_answer,
                "support_rate_before": it.support_rate_before,
                "support_rate_after": it.support_rate_after,
                "verification_summary_json": it.verification_summary_json,
            }
            for it in iterations
        ],
        "retrievalResults": [
            {
                "id": r.id,
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "filename": r.filename,
                "page_number": r.page_number,
                "semantic_score": r.semantic_score,
                "bm25_score": r.bm25_score,
                "hybrid_score": r.hybrid_score,
                "rank_position": r.rank_position,
                "fusion_method": r.fusion_method,
            }
            for r in retrieval_results
        ],
        "report": (
            {
                "id": report.id,
                "answer_id": report.answer_id,
                "verifier_model": report.verifier_model,
                "verification_mode": getattr(report, "verification_mode", "HEURISTIC_FALLBACK"),
                "total_claims": report.total_claims,
                "supported_count": report.supported_count,
                "contradicted_count": report.contradicted_count,
                "unsupported_count": report.unsupported_count,
                "uncertain_count": report.uncertain_count,
                "overall_faithfulness": report.overall_faithfulness,
                "overall_status": report.overall_status,
                "report_json": report.report_json,
            }
            if report
            else None
        ),
    }

