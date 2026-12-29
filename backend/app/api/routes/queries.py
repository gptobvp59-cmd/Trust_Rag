import json
import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from backend.app.api.serializers import serialize_hit, serialize_query_analysis, serialize_report
from backend.app.database.database import get_db
from backend.app.database.models import (
    Claim,
    CorrectionIteration,
    GeneratedAnswer,
    RetrievalResult,
    VerificationReport,
)
from backend.app.dependencies import build_controller

router = APIRouter(prefix="/api/query", tags=["Query"])


class QueryPayload(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000)
    conversationContext: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    adaptiveEnabled: Optional[bool] = None
    adaptive_enabled: Optional[bool] = None
    useHighThinking: bool = False
    useSearchGrounding: bool = False


def persist_pipeline_result(db: Session, result, model_arg: Optional[str] = None) -> dict:
    answer_id = str(uuid.uuid4())
    citations = [
        {
            "filename": e.filename,
            "pageNumber": e.page_number,
            "chunkId": e.chunk_id,
            "score": e.hybrid_score,
        }
        for e in result.evidence[:6]
    ]
    report_dict = serialize_report(result.verification_report)
    initial_report_dict = (
        serialize_report(result.initial_verification_report)
        if result.initial_verification_report is not None
        else report_dict
    )
    q_analysis_dict = serialize_query_analysis(result.query_analysis) if result.query_analysis else {}
    gen_mode = getattr(result, "generation_mode", "LLM")

    db.add(
        GeneratedAnswer(
            id=answer_id,
            query_text=result.query,
            normalized_query=result.normalized_query,
            initial_answer=result.initial_answer,
            final_answer=result.final_answer,
            status=result.status,
            confidence=result.confidence,
            provider=result.provider or "configured",
            model=result.model or model_arg or "configured",
            generation_mode=gen_mode,
            latency_ms=result.latency_ms,
            iterations_count=len(result.correction_history),
            retrieval_attempts=result.retrieval_attempts,
            citations_json=json.dumps(citations),
            query_analysis_json=json.dumps(q_analysis_dict),
            initial_report_json=json.dumps(initial_report_dict),
        )
    )

    for e in result.evidence:
        db.add(
            RetrievalResult(
                id=str(uuid.uuid4()),
                answer_id=answer_id,
                query_text=result.normalized_query,
                chunk_id=e.chunk_id,
                document_id=e.document_id,
                filename=e.filename,
                page_number=e.page_number,
                semantic_score=e.semantic_score,
                bm25_score=e.bm25_score,
                hybrid_score=e.hybrid_score,
                rank_position=e.rank,
                fusion_method=e.fusion_method,
            )
        )

    for c in result.verification_report.claims:
        db.add(
            Claim(
                id=str(uuid.uuid4()),
                answer_id=answer_id,
                claim_index=c.claim_index,
                claim_text=c.claim_text,
                verification_label=c.label,
                confidence=c.confidence,
                entailment_score=c.entailment_score,
                contradiction_score=c.contradiction_score,
                neutral_score=c.neutral_score,
                source_document=c.source_document,
                source_page=c.source_page,
                supporting_evidence=c.supporting_evidence,
                contradicting_evidence=c.contradicting_evidence,
                has_conflict=getattr(c, "has_conflict", False),
                classification_reason=getattr(c, "classification_reason", ""),
            )
        )

    db.add(
        VerificationReport(
            id=str(uuid.uuid4()),
            answer_id=answer_id,
            verifier_model=result.verification_report.verifier_model,
            verification_mode=getattr(result.verification_report, "verification_mode", "HEURISTIC_FALLBACK"),
            total_claims=result.verification_report.total_claims,
            supported_count=result.verification_report.supported_count,
            contradicted_count=result.verification_report.contradicted_count,
            unsupported_count=result.verification_report.unsupported_count,
            uncertain_count=result.verification_report.uncertain_count,
            overall_faithfulness=result.verification_report.overall_faithfulness,
            overall_status=result.verification_report.overall_status,
            report_json=json.dumps(report_dict),
        )
    )

    for step in result.correction_history:
        db.add(
            CorrectionIteration(
                id=str(uuid.uuid4()),
                answer_id=answer_id,
                iteration_number=step.iteration_number,
                decision=step.decision,
                reason=step.reason,
                rewritten_query=step.rewritten_query,
                additional_chunks_count=step.additional_chunks_count,
                candidate_answer=step.candidate_answer,
                support_rate_before=step.support_rate_before,
                support_rate_after=step.support_rate_after,
                verification_summary_json=json.dumps(
                    {
                        "totalClaims": step.report.total_claims,
                        "supportedCount": step.report.supported_count,
                        "unsupportedCount": step.report.unsupported_count,
                        "contradictedCount": step.report.contradicted_count,
                        "conflictCount": getattr(step.report, "conflict_count", 0),
                        "supportRate": step.report.support_rate,
                    }
                ),
            )
        )

    db.commit()
    return {
        "answerId": answer_id,
        "answer_id": answer_id,
        "query": result.query,
        "queryAnalysis": q_analysis_dict,
        "initialAnswer": result.initial_answer,
        "initial_answer": result.initial_answer,
        "finalAnswer": result.final_answer,
        "final_answer": result.final_answer,
        "status": result.status,
        "confidence": result.confidence,
        "provider": result.provider,
        "model": result.model or model_arg or "configured",
        "generationMode": gen_mode,
        "verificationMode": getattr(result.verification_report, "verification_mode", "HEURISTIC_FALLBACK"),
        "latencyMs": result.latency_ms,
        "latency_ms": result.latency_ms,
        "iterationsCount": len(result.correction_history),
        "retrievalAttempts": result.retrieval_attempts,
        "retrieval_attempts": result.retrieval_attempts,
        "evidence": [serialize_hit(e) for e in result.evidence],
        "semanticResults": [serialize_hit(e) for e in result.semantic_results],
        "bm25Results": [serialize_hit(e) for e in result.bm25_results],
        "initialVerificationReport": initial_report_dict,
        "verificationReport": report_dict,
        "correctionHistory": [
            {
                "iterationNumber": s.iteration_number,
                "decision": s.decision,
                "reason": s.reason,
                "rewrittenQuery": s.rewritten_query,
                "additionalChunksCount": s.additional_chunks_count,
                "candidateAnswer": s.candidate_answer,
                "supportRateBefore": s.support_rate_before,
                "supportRateAfter": s.support_rate_after,
                "verificationReport": serialize_report(s.report),
            }
            for s in result.correction_history
        ],
        "groundingLinks": [],
        "citations": citations,
    }


@router.post("")
def execute_query(payload: QueryPayload, db: Session = Depends(get_db)):
    adaptive = (
        payload.adaptiveEnabled
        if payload.adaptiveEnabled is not None
        else (payload.adaptive_enabled if payload.adaptive_enabled is not None else True)
    )
    try:
        controller = build_controller(db, provider_name=payload.provider)
        result = controller.run(
            payload.query,
            model=payload.model,
            adaptive=adaptive,
            context=payload.conversationContext,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return persist_pipeline_result(db, result, model_arg=payload.model)
