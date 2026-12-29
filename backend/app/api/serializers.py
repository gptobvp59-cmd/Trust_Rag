import json
from typing import Any, Dict, List
from backend.app.core.query_processor import ProcessedQuery
from backend.app.retrieval.hybrid_retriever import RetrievedChunk
from backend.app.verification.verification_report import VerificationReportData


def serialize_query_analysis(q: ProcessedQuery) -> Dict[str, Any]:
    return {
        "originalQuery": q.original_query,
        "normalizedQuery": q.normalized_query,
        "keywords": q.keywords,
        "mainTopic": q.main_topic,
        "requiresMultiDoc": q.requires_multi_doc,
        "expandedQueries": q.expanded_queries,
        "route": q.route,
    }


def serialize_hit(h: RetrievedChunk) -> Dict[str, Any]:
    return {
        "chunkId": h.chunk_id,
        "documentId": h.document_id,
        "filename": h.filename,
        "pageNumber": h.page_number,
        "chunkIndex": h.chunk_index,
        "chunkText": h.chunk_text,
        "semanticScore": h.semantic_score,
        "bm25Score": h.bm25_score,
        "hybridScore": h.hybrid_score,
        "rank": h.rank,
        "fusionMethod": h.fusion_method,
    }


def serialize_report(r: VerificationReportData) -> Dict[str, Any]:
    return {
        "verifierModel": r.verifier_model,
        "verificationMode": getattr(r, "verification_mode", "HEURISTIC_FALLBACK"),
        "totalClaims": r.total_claims,
        "supportedCount": r.supported_count,
        "contradictedCount": r.contradicted_count,
        "unsupportedCount": r.unsupported_count,
        "uncertainCount": r.uncertain_count,
        "conflictCount": getattr(r, "conflict_count", 0),
        "supportRate": r.support_rate,
        "overallFaithfulness": r.overall_faithfulness,
        "overallStatus": r.overall_status,
        "claims": [
            {
                "claimIndex": c.claim_index,
                "claimText": c.claim_text,
                "label": c.label,
                "confidence": c.confidence,
                "entailmentScore": c.entailment_score,
                "contradictionScore": c.contradiction_score,
                "neutralScore": c.neutral_score,
                "sourceDocument": c.source_document,
                "sourcePage": c.source_page,
                "supportingEvidence": c.supporting_evidence,
                "contradictingEvidence": c.contradicting_evidence,
                "hasConflict": getattr(c, "has_conflict", False),
                "classificationReason": getattr(c, "classification_reason", ""),
            }
            for c in r.claims
        ],
    }


def serialize_model_config(cfg: Any) -> Dict[str, Any]:
    return {
        "id": cfg.id,
        "active_provider": cfg.active_provider,
        "gemini_model": cfg.gemini_model,
        "groq_model": cfg.groq_model,
        "ollama_base_url": cfg.ollama_base_url,
        "ollama_model": cfg.ollama_model,
        "huggingface_model": cfg.huggingface_model,
        "embedding_model": cfg.embedding_model,
        "verifier_model": cfg.verifier_model,
        "semantic_top_k": cfg.semantic_top_k,
        "bm25_top_k": cfg.bm25_top_k,
        "final_top_k": cfg.final_top_k,
        "fusion_method": cfg.fusion_method,
        "semantic_weight": cfg.semantic_weight,
        "bm25_weight": cfg.bm25_weight,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "support_threshold": cfg.support_threshold,
        "contradiction_threshold": cfg.contradiction_threshold,
        "min_claim_support_ratio": cfg.min_claim_support_ratio,
        "max_correction_iterations": cfg.max_correction_iterations,
        "max_retrieval_attempts": cfg.max_retrieval_attempts,
        "updated_at": cfg.updated_at.isoformat() if cfg.updated_at else "",
    }


def serialize_experiment(exp: Any) -> Dict[str, Any]:
    return {
        "id": exp.id,
        "name": exp.name,
        "dataset_name": exp.dataset_name,
        "dataset_source": getattr(exp, "dataset_source", "synthetic_sanity"),
        "dataset_version": getattr(exp, "dataset_version", "1.0"),
        "dataset_license": getattr(exp, "dataset_license", "Internal MIT"),
        "dataset_split": getattr(exp, "dataset_split", "sanity"),
        "mode": exp.mode,
        "sample_size": exp.sample_size,
        "repeated_runs": getattr(exp, "repeated_runs", 1),
        "random_seed": getattr(exp, "random_seed", 42),
        "ablation_study": bool(getattr(exp, "ablation_study", False)),
        "top_k": exp.top_k,
        "chunk_size": exp.chunk_size,
        "verification_threshold": exp.verification_threshold,
        "max_iterations": exp.max_iterations,
        "config_json": exp.config_json,
        "statistical_analysis_json": getattr(exp, "statistical_analysis_json", "{}"),
        "reproducibility_json": getattr(exp, "reproducibility_json", "{}"),
        "status": exp.status,
        "created_at": exp.created_at.isoformat() if exp.created_at else "",
    }


def serialize_metric(m: Any) -> Dict[str, Any]:
    return {
        "id": m.id,
        "experiment_id": m.experiment_id,
        "system_variant": m.system_variant,
        "precision_at_k": m.precision_at_k,
        "recall_at_k": m.recall_at_k,
        "mrr": m.mrr,
        "ndcg": m.ndcg,
        "answer_faithfulness": m.answer_faithfulness,
        "claim_support_rate": m.claim_support_rate,
        "unsupported_claim_rate": m.unsupported_claim_rate,
        "contradiction_rate": m.contradiction_rate,
        "answer_relevance": m.answer_relevance,
        "abstention_rate": m.abstention_rate,
        "correction_success_rate": m.correction_success_rate,
        "avg_response_time_ms": m.avg_response_time_ms,
        "is_ground_truth_based": 1 if m.is_ground_truth_based else 0,
        "num_runs": getattr(m, "num_runs", 1),
        "std_faithfulness": getattr(m, "std_faithfulness", 0.0),
        "std_support_rate": getattr(m, "std_support_rate", 0.0),
        "ci_95_faithfulness": getattr(m, "ci_95_faithfulness", 0.0),
        "ci_95_support_rate": getattr(m, "ci_95_support_rate", 0.0),
        "ablation_config_json": getattr(m, "ablation_config_json", "{}"),
        "raw_runs_json": getattr(m, "raw_runs_json", "[]"),
        "heuristic_metrics_json": getattr(m, "heuristic_metrics_json", "{}"),
        "details_json": m.details_json,
        "created_at": m.created_at.isoformat() if m.created_at else "",
    }

