from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session
from backend.app.api.routes.evaluation import list_datasets
from backend.app.api.serializers import serialize_experiment, serialize_metric
from backend.app.database.database import get_db
from backend.app.database.models import (
    Claim,
    CorrectionIteration,
    Document,
    DocumentChunk,
    EvaluationExperiment,
    EvaluationMetric,
    GeneratedAnswer,
)
from backend.app.dependencies import get_or_create_model_config

router = APIRouter(prefix="/api", tags=["Dashboard"])


@router.get("/dashboard")
def get_dashboard(db: Session = Depends(get_db)):
    cfg = get_or_create_model_config(db)
    docs_count = db.query(func.count(Document.id)).scalar() or 0
    chunks_count = db.query(func.count(DocumentChunk.id)).scalar() or 0
    answers_count = db.query(func.count(GeneratedAnswer.id)).scalar() or 0
    verified_claims = db.query(func.count(Claim.id)).filter(Claim.verification_label == "SUPPORTED").scalar() or 0
    contradicted_claims = db.query(func.count(Claim.id)).filter(Claim.verification_label == "CONTRADICTED").scalar() or 0
    pure_unsupported_claims = db.query(func.count(Claim.id)).filter(Claim.verification_label == "UNSUPPORTED").scalar() or 0
    unsupported_claims = int(contradicted_claims) + int(pure_unsupported_claims)
    uncertain_claims = db.query(func.count(Claim.id)).filter(Claim.verification_label == "UNCERTAIN").scalar() or 0
    conflict_claims = db.query(func.count(Claim.id)).filter(Claim.has_conflict == True).scalar() or 0
    correction_attempts = (
        db.query(func.count(CorrectionIteration.id))
        .filter(CorrectionIteration.decision.in_(["RETRIEVE_AGAIN", "REGENERATE"]))
        .scalar()
        or 0
    )
    correction_successes = (
        db.query(func.count(GeneratedAnswer.id)).filter(GeneratedAnswer.status == "CORRECTED").scalar() or 0
    )
    abstentions = (
        db.query(func.count(GeneratedAnswer.id)).filter(GeneratedAnswer.status == "ABSTAINED").scalar() or 0
    )
    avg_ms = db.query(func.coalesce(func.avg(GeneratedAnswer.latency_ms), 0)).scalar() or 0

    recent_answers = (
        db.query(GeneratedAnswer).order_by(GeneratedAnswer.created_at.desc()).limit(12).all()
    )
    latest_exp = (
        db.query(EvaluationExperiment)
        .filter(EvaluationExperiment.ablation_study == False)
        .order_by(EvaluationExperiment.created_at.desc())
        .first()
    ) or db.query(EvaluationExperiment).order_by(EvaluationExperiment.created_at.desc()).first()

    baseline_vs_trustrag = (
        db.query(EvaluationMetric).filter(EvaluationMetric.experiment_id == latest_exp.id).all()
        if latest_exp
        else []
    )

    latest_ablation = (
        db.query(EvaluationExperiment)
        .filter(EvaluationExperiment.ablation_study == True)
        .order_by(EvaluationExperiment.created_at.desc())
        .first()
    )
    ablation_metrics = (
        db.query(EvaluationMetric).filter(EvaluationMetric.experiment_id == latest_ablation.id).all()
        if latest_ablation
        else []
    )

    # Hallucination-related error analysis from stored claims
    error_claims = (
        db.query(Claim)
        .filter(
            (Claim.verification_label.in_(["CONTRADICTED", "UNSUPPORTED", "UNCERTAIN"]))
            | (Claim.has_conflict == True)
        )
        .order_by(Claim.created_at.desc())
        .limit(8)
        .all()
    )

    # Correction iteration distribution from stored CorrectionIteration rows
    iter_rows = db.query(CorrectionIteration).all()
    decision_counts = {"ACCEPT": 0, "RETRIEVE_AGAIN": 0, "REGENERATE": 0, "ABSTAIN": 0}
    deltas = []
    chunks_added_total = 0
    for ir in iter_rows:
        decision_counts[ir.decision] = decision_counts.get(ir.decision, 0) + 1
        deltas.append(float(ir.support_rate_after or 0.0) - float(ir.support_rate_before or 0.0))
        chunks_added_total += int(ir.additional_chunks_count or 0)

    experiments_count = db.query(func.count(EvaluationExperiment.id)).scalar() or 0
    recent_experiments = (
        db.query(EvaluationExperiment).order_by(EvaluationExperiment.created_at.desc()).limit(8).all()
    )

    active_model = (
        cfg.gemini_model
        if cfg.active_provider == "gemini"
        else cfg.groq_model
        if cfg.active_provider == "groq"
        else cfg.ollama_model
        if cfg.active_provider == "ollama"
        else cfg.huggingface_model
    )

    return {
        "stats": {
            "totalDocuments": int(docs_count),
            "totalChunks": int(chunks_count),
            "totalQuestionsAnswered": int(answers_count),
            "verifiedClaims": int(verified_claims),
            "contradictedClaims": int(contradicted_claims),
            "pureUnsupportedClaims": int(pure_unsupported_claims),
            "unsupportedClaims": int(unsupported_claims),
            "uncertainClaims": int(uncertain_claims),
            "conflictClaims": int(conflict_claims),
            "correctionAttempts": int(correction_attempts),
            "correctionSuccesses": int(correction_successes),
            "abstentions": int(abstentions),
            "avgResponseTimeMs": int(round(float(avg_ms))),
            "experimentsCount": int(experiments_count),
            "activeProvider": cfg.active_provider,
            "activeModel": active_model,
            "embeddingModel": cfg.embedding_model,
            "verifierModel": cfg.verifier_model,
            "supportThreshold": cfg.support_threshold,
            "contradictionThreshold": cfg.contradiction_threshold,
            "minClaimSupportRatio": cfg.min_claim_support_ratio,
            "fusionMethod": cfg.fusion_method,
            "topK": cfg.final_top_k,
        },
        "recentAnswers": [
            {
                "id": a.id,
                "query_text": a.query_text,
                "status": a.status,
                "confidence": a.confidence,
                "latency_ms": a.latency_ms,
                "iterations_count": a.iterations_count,
                "created_at": a.created_at.isoformat() if a.created_at else "",
            }
            for a in recent_answers
        ],
        "latestExperiment": serialize_experiment(latest_exp) if latest_exp else None,
        "baselineVsTrustrag": [serialize_metric(m) for m in baseline_vs_trustrag],
        "latestAblation": serialize_experiment(latest_ablation) if latest_ablation else None,
        "ablationMetrics": [serialize_metric(m) for m in ablation_metrics],
        "errorAnalysis": [
            {
                "id": c.id,
                "answer_id": c.answer_id,
                "claim_text": c.claim_text,
                "label": c.verification_label,
                "has_conflict": bool(getattr(c, "has_conflict", False)),
                "contradiction_score": c.contradiction_score,
                "entailment_score": c.entailment_score,
                "source_document": c.source_document,
                "classification_reason": getattr(c, "classification_reason", ""),
            }
            for c in error_claims
        ],
        "correctionAnalysis": {
            "totalIterations": len(iter_rows),
            "decisionCounts": decision_counts,
            "avgSupportDelta": round(sum(deltas) / len(deltas), 4) if deltas else 0.0,
            "totalAdditionalChunks": chunks_added_total,
        },
        "datasets": list_datasets()["datasets"],
        "recentExperiments": [serialize_experiment(e) for e in recent_experiments],
    }


@router.get("/answers")
def list_answers(db: Session = Depends(get_db)):
    answers = db.query(GeneratedAnswer).order_by(GeneratedAnswer.created_at.desc()).limit(30).all()
    return {
        "answers": [
            {
                "id": a.id,
                "query_text": a.query_text,
                "status": a.status,
                "confidence": a.confidence,
                "provider": a.provider,
                "model": a.model,
                "latency_ms": a.latency_ms,
                "iterations_count": a.iterations_count,
                "retrieval_attempts": a.retrieval_attempts,
                "created_at": a.created_at.isoformat() if a.created_at else "",
            }
            for a in answers
        ]
    }
