import csv
import io
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from backend.app.api.routes.documents import ingest_sample_corpus
from backend.app.api.serializers import serialize_experiment, serialize_metric, serialize_model_config
from backend.app.database.database import get_db
from backend.app.database.models import Document, EvaluationExperiment, EvaluationMetric, HumanEvaluation
from backend.app.database.repositories import ExperimentRepository
from backend.app.config import get_settings
from backend.app.dependencies import (
    build_controller,
    get_embedding_service,
    get_nli_verifier,
    get_or_create_model_config,
)
from backend.app.evaluation.ablation_runner import (
    AblationStudyRunner,
    ablation_results_to_csv,
    render_ablation_svg_chart,
)
from backend.app.evaluation.benchmark_runner import BenchmarkRunner
from backend.app.evaluation.paper_generator import generate_research_paper_package
from backend.app.evaluation.statistics import build_reproducibility_report, compare_paired_variants
from datasets.adapters import (
    DatasetAdapter,
    import_official_dataset,
    list_imported_datasets,
    validate_official_dataset,
)

router = APIRouter(prefix="/api/evaluation", tags=["Evaluation"])

SYNTHETIC_DATASET_REGISTRY = {
    "synthetic_trustrag_sanity": {
        "name": "TrustRAG Internal Synthetic Sanity Suite",
        "description": "Internal synthetic sanity questions verifying pipeline behavior against the TrustRAG sample corpus (NOT an official external benchmark).",
        "licenseNote": "MIT (Internal Synthetic Sanity Fixture)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/synthetic_trustrag_sanity.json",
        "loader": DatasetAdapter.load_synthetic_sanity,
    },
    "hotpotqa_sample": {
        "name": "Synthetic HotpotQA-Schema Sanity Fixture (Local Profile)",
        "description": "Internal synthetic multi-hop sanity fixture modeled on HotpotQA schema (NOT official HotpotQA benchmark data).",
        "licenseNote": "MIT (Internal Synthetic Fixture — HotpotQA Schema)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/hotpotqa_sample.json",
        "loader": DatasetAdapter.load_hotpotqa_sample,
    },
    "fever_sample": {
        "name": "Synthetic FEVER-Schema Sanity Fixture (Local Profile)",
        "description": "Internal synthetic claim-verification fixture modeled on FEVER schema (NOT official FEVER benchmark data).",
        "licenseNote": "MIT (Internal Synthetic Fixture — FEVER Schema)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/fever_sample.json",
        "loader": DatasetAdapter.load_fever_sample,
    },
    "ragtruth_sample": {
        "name": "Synthetic RAGTruth-Schema Sanity Fixture (Local Profile)",
        "description": "Internal synthetic hallucination-check fixture modeled on RAGTruth schema (NOT official RAGTruth benchmark data).",
        "licenseNote": "MIT (Internal Synthetic Fixture — RAGTruth Schema)",
        "datasetSource": "synthetic_sanity",
        "datasetVersion": "1.0",
        "datasetSplit": "sanity",
        "isOfficial": False,
        "path": "datasets/evaluation/ragtruth_sample.json",
        "loader": DatasetAdapter.load_ragtruth_sample,
    },
}


class EvalRunPayload(BaseModel):
    name: str = "TrustRAG Experiment"
    datasetName: Optional[str] = None
    dataset_name: Optional[str] = None
    mode: str = "compare"
    sampleSize: Optional[int] = None
    sample_size: Optional[int] = None
    topK: Optional[int] = None
    top_k: Optional[int] = None
    maxIterations: Optional[int] = None
    max_iterations: Optional[int] = None
    numRuns: Optional[int] = None
    num_runs: Optional[int] = None
    randomSeed: Optional[int] = None
    random_seed: Optional[int] = None


class AblationRunPayload(BaseModel):
    name: str = "TrustRAG 6-Configuration Ablation Study"
    datasetName: Optional[str] = None
    sampleSize: int = Field(default=6, ge=1, le=50)
    topK: int = Field(default=5, ge=1, le=15)
    maxIterations: int = Field(default=2, ge=1, le=5)
    numRuns: int = Field(default=2, ge=1, le=10)
    randomSeed: int = Field(default=42, ge=0, le=999999)


class DatasetValidationPayload(BaseModel):
    datasetType: str = "hotpotqa"
    datasetName: Optional[str] = None
    datasetVersion: Optional[str] = None
    datasetLicense: Optional[str] = None
    datasetSplit: Optional[str] = None
    payload: Any


class DatasetImportPayload(BaseModel):
    datasetType: str = "hotpotqa"
    datasetName: str = "official_benchmark"
    datasetVersion: str = "1.0"
    datasetLicense: str = "CC BY-SA 4.0"
    datasetSplit: str = "dev"
    payload: Any


class HumanEvalPayload(BaseModel):
    experimentId: str
    sampleId: str
    systemVariant: str = "trustrag"
    annotator: str = "researcher"
    faithfulnessScore: float = Field(ge=0.0, le=1.0)
    relevanceScore: float = Field(ge=0.0, le=1.0)
    hallucinationPresent: bool = False
    notes: str = ""


def _resolve_dataset(ds_key: str) -> Dict[str, Any]:
    if ds_key in SYNTHETIC_DATASET_REGISTRY:
        return SYNTHETIC_DATASET_REGISTRY[ds_key]
    for imported in list_imported_datasets():
        if imported["id"] == ds_key:
            return {
                **imported,
                "loader": DatasetAdapter.load_synthetic_sanity,
            }
    return SYNTHETIC_DATASET_REGISTRY["synthetic_trustrag_sanity"]


@router.get("/datasets")
def list_datasets():
    items = []
    for key, meta in SYNTHETIC_DATASET_REGISTRY.items():
        sample_count = 0
        if Path(meta["path"]).exists():
            sample_count = len(meta["loader"](meta["path"], limit=200))
        items.append(
            {
                "id": key,
                "name": meta["name"],
                "description": meta["description"],
                "licenseNote": meta["licenseNote"],
                "datasetSource": meta["datasetSource"],
                "datasetVersion": meta["datasetVersion"],
                "datasetSplit": meta["datasetSplit"],
                "isOfficial": meta["isOfficial"],
                "sampleCount": sample_count,
            }
        )
    items.extend(list_imported_datasets())
    return {"datasets": items}


@router.post("/datasets/validate")
def validate_dataset(body: DatasetValidationPayload):
    return validate_official_dataset(
        body.payload,
        dataset_type=body.datasetType,
        dataset_name=body.datasetName,
        dataset_version=body.datasetVersion,
        dataset_license=body.datasetLicense,
        dataset_split=body.datasetSplit,
    )


@router.post("/datasets/import", status_code=201)
def import_dataset(body: DatasetImportPayload):
    try:
        return import_official_dataset(
            body.payload,
            dataset_type=body.datasetType,
            dataset_name=body.datasetName,
            dataset_version=body.datasetVersion,
            dataset_license=body.datasetLicense,
            dataset_split=body.datasetSplit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/run", status_code=201)
def run_evaluation(payload: EvalRunPayload, db: Session = Depends(get_db)):
    cfg = get_or_create_model_config(db)
    if db.query(Document).count() == 0:
        ingest_sample_corpus(db)

    ds_key = payload.datasetName or payload.dataset_name or "synthetic_trustrag_sanity"
    ds_meta = _resolve_dataset(ds_key)
    sample_size = payload.sampleSize or payload.sample_size or 4
    top_k = payload.topK or payload.top_k or cfg.final_top_k
    max_iter = payload.maxIterations or payload.max_iterations or cfg.max_correction_iterations
    num_runs = max(1, min(10, int(payload.numRuns or payload.num_runs or 1)))
    seed = int(payload.randomSeed if payload.randomSeed is not None else (payload.random_seed if payload.random_seed is not None else 42))

    samples = ds_meta["loader"](ds_meta["path"], limit=max(1, sample_size))
    if not samples:
        raise HTTPException(status_code=400, detail=f"Dataset '{ds_key}' contains no usable records.")

    controller = build_controller(db)
    controller.max_iterations = max_iter
    runner = BenchmarkRunner(controller)

    exp_id = str(uuid.uuid4())
    variants = [False, True] if payload.mode == "compare" else [payload.mode == "trustrag"]
    variant_results: List[Dict[str, Any]] = []
    for is_adaptive in variants:
        variant_results.append(
            runner.evaluate_repeated(samples, adaptive=is_adaptive, top_k=top_k, num_runs=num_runs, seed=seed)
        )

    comparisons = []
    if len(variant_results) == 2:
        base_res, trust_res = variant_results[0], variant_results[1]
        base_scores = [float(d.get("faithfulness", 0.0)) for d in base_res.get("details", [])]
        trust_scores = [float(d.get("faithfulness", 0.0)) for d in trust_res.get("details", [])]
        base_pass = [float(d.get("faithfulness", 0.0)) >= 0.7 for d in base_res.get("details", [])]
        trust_pass = [float(d.get("faithfulness", 0.0)) >= 0.7 for d in trust_res.get("details", [])]
        comparisons.append(
            compare_paired_variants(
                "baseline_rag",
                "trustrag",
                base_scores,
                trust_scores,
                binary_a=base_pass,
                binary_b=trust_pass,
                metric_name="answer_faithfulness",
            )
        )

    emb = get_embedding_service(cfg.embedding_model, get_settings().device)
    nli = get_nli_verifier(cfg.verifier_model, get_settings().device)
    runtime_modes = {
        "embedding_mode": emb.last_mode,
        "verification_mode": nli.last_mode,
        "device": emb.device,
    }
    model_snapshot = {
        "provider": cfg.active_provider,
        "embeddingModel": cfg.embedding_model,
        "verifierModel": cfg.verifier_model,
        "fusionMethod": cfg.fusion_method,
        "supportThreshold": cfg.support_threshold,
        "contradictionThreshold": cfg.contradiction_threshold,
        "minClaimSupportRatio": cfg.min_claim_support_ratio,
        "isOfficialDataset": bool(ds_meta.get("isOfficial", False)),
        "repeatedRuns": num_runs,
        "randomSeed": seed,
    }
    repro = build_reproducibility_report(
        experiment_id=exp_id,
        experiment_name=payload.name,
        dataset_meta={
            "dataset_id": ds_key,
            "dataset_source": ds_meta.get("datasetSource", "synthetic_sanity"),
            "dataset_version": ds_meta.get("datasetVersion", "1.0"),
            "dataset_license": ds_meta.get("licenseNote", "Internal MIT"),
            "dataset_split": ds_meta.get("datasetSplit", "sanity"),
            "isOfficial": bool(ds_meta.get("isOfficial", False)),
            "sample_count": len(samples),
        },
        model_config=model_snapshot,
        seed=seed,
        num_runs=num_runs,
        runtime_modes=runtime_modes,
        statistical_comparisons=comparisons,
    )

    exp = EvaluationExperiment(
        id=exp_id,
        name=payload.name,
        dataset_name=ds_key,
        dataset_source=ds_meta.get("datasetSource", "synthetic_sanity"),
        dataset_version=ds_meta.get("datasetVersion", "1.0"),
        dataset_license=ds_meta.get("licenseNote", "Internal MIT"),
        dataset_split=ds_meta.get("datasetSplit", "sanity"),
        mode=payload.mode,
        sample_size=len(samples),
        repeated_runs=num_runs,
        random_seed=seed,
        ablation_study=False,
        top_k=top_k,
        chunk_size=cfg.chunk_size,
        verification_threshold=cfg.support_threshold,
        max_iterations=max_iter,
        config_json=json.dumps(model_snapshot),
        statistical_analysis_json=json.dumps({"comparisons": comparisons}),
        reproducibility_json=json.dumps(repro),
    )
    db.add(exp)

    for metrics in variant_results:
        db.add(
            EvaluationMetric(
                id=str(uuid.uuid4()),
                experiment_id=exp_id,
                system_variant=metrics["variant"],
                precision_at_k=metrics["precision_at_k"],
                recall_at_k=metrics["recall_at_k"],
                mrr=metrics["mrr"],
                ndcg=metrics["ndcg"],
                answer_faithfulness=metrics["answer_faithfulness"],
                claim_support_rate=metrics["claim_support_rate"],
                unsupported_claim_rate=metrics["unsupported_claim_rate"],
                contradiction_rate=metrics["contradiction_rate"],
                answer_relevance=metrics["answer_relevance"],
                abstention_rate=metrics["abstention_rate"],
                correction_success_rate=metrics["correction_success_rate"],
                avg_response_time_ms=metrics["avg_response_time_ms"],
                is_ground_truth_based=bool(metrics["is_ground_truth_based"]),
                num_runs=metrics.get("num_runs", num_runs),
                std_faithfulness=metrics.get("std_faithfulness", 0.0),
                std_support_rate=metrics.get("std_support_rate", 0.0),
                ci_95_faithfulness=metrics.get("ci_95_faithfulness", 0.0),
                ci_95_support_rate=metrics.get("ci_95_support_rate", 0.0),
                raw_runs_json=json.dumps(metrics.get("raw_runs", [])),
                heuristic_metrics_json=json.dumps(metrics.get("heuristic_metrics", {})),
                details_json=json.dumps(metrics.get("details", [])),
            )
        )
    db.commit()
    return {"experimentId": exp_id, "experiment_id": exp_id}


@router.post("/ablation", status_code=201)
def run_ablation_study(payload: AblationRunPayload, db: Session = Depends(get_db)):
    cfg = get_or_create_model_config(db)
    if db.query(Document).count() == 0:
        ingest_sample_corpus(db)

    ds_key = payload.datasetName or "synthetic_trustrag_sanity"
    ds_meta = _resolve_dataset(ds_key)
    samples = ds_meta["loader"](ds_meta["path"], limit=max(1, payload.sampleSize))
    if not samples:
        raise HTTPException(status_code=400, detail=f"Dataset '{ds_key}' contains no usable records.")

    controller = build_controller(db)
    controller.max_iterations = payload.maxIterations
    ablation = AblationStudyRunner(controller)
    study_out = ablation.run_study(
        samples,
        top_k=payload.topK,
        num_runs=payload.numRuns,
        seed=payload.randomSeed,
    )

    emb = get_embedding_service(cfg.embedding_model, get_settings().device)
    nli = get_nli_verifier(cfg.verifier_model, get_settings().device)
    exp_id = str(uuid.uuid4())
    runtime_modes = {
        "embedding_mode": emb.last_mode,
        "verification_mode": nli.last_mode,
        "device": emb.device,
    }
    model_snapshot = {
        "provider": cfg.active_provider,
        "embeddingModel": cfg.embedding_model,
        "verifierModel": cfg.verifier_model,
        "fusionMethod": cfg.fusion_method,
        "supportThreshold": cfg.support_threshold,
        "contradictionThreshold": cfg.contradiction_threshold,
        "minClaimSupportRatio": cfg.min_claim_support_ratio,
        "isOfficialDataset": bool(ds_meta.get("isOfficial", False)),
        "repeatedRuns": payload.numRuns,
        "randomSeed": payload.randomSeed,
    }
    repro = build_reproducibility_report(
        experiment_id=exp_id,
        experiment_name=payload.name,
        dataset_meta={
            "dataset_id": ds_key,
            "dataset_source": ds_meta.get("datasetSource", "synthetic_sanity"),
            "dataset_version": ds_meta.get("datasetVersion", "1.0"),
            "dataset_license": ds_meta.get("licenseNote", "Internal MIT"),
            "dataset_split": ds_meta.get("datasetSplit", "sanity"),
            "isOfficial": bool(ds_meta.get("isOfficial", False)),
            "sample_count": len(samples),
        },
        model_config=model_snapshot,
        seed=payload.randomSeed,
        num_runs=payload.numRuns,
        runtime_modes=runtime_modes,
        statistical_comparisons=study_out["statistical_comparisons"],
    )

    exp = EvaluationExperiment(
        id=exp_id,
        name=payload.name,
        dataset_name=ds_key,
        dataset_source=ds_meta.get("datasetSource", "synthetic_sanity"),
        dataset_version=ds_meta.get("datasetVersion", "1.0"),
        dataset_license=ds_meta.get("licenseNote", "Internal MIT"),
        dataset_split=ds_meta.get("datasetSplit", "sanity"),
        mode="ablation",
        sample_size=len(samples),
        repeated_runs=payload.numRuns,
        random_seed=payload.randomSeed,
        ablation_study=True,
        top_k=payload.topK,
        chunk_size=cfg.chunk_size,
        verification_threshold=cfg.support_threshold,
        max_iterations=payload.maxIterations,
        config_json=json.dumps(model_snapshot),
        statistical_analysis_json=json.dumps({"comparisons": study_out["statistical_comparisons"]}),
        reproducibility_json=json.dumps(repro),
    )
    db.add(exp)

    for m in study_out["variants"]:
        db.add(
            EvaluationMetric(
                id=str(uuid.uuid4()),
                experiment_id=exp_id,
                system_variant=m["variant"],
                precision_at_k=m["precision_at_k"],
                recall_at_k=m["recall_at_k"],
                mrr=m["mrr"],
                ndcg=m["ndcg"],
                answer_faithfulness=m["answer_faithfulness"],
                claim_support_rate=m["claim_support_rate"],
                unsupported_claim_rate=m["unsupported_claim_rate"],
                contradiction_rate=m["contradiction_rate"],
                answer_relevance=m["answer_relevance"],
                abstention_rate=m["abstention_rate"],
                correction_success_rate=m["correction_success_rate"],
                avg_response_time_ms=m["avg_response_time_ms"],
                is_ground_truth_based=bool(m["is_ground_truth_based"]),
                num_runs=m.get("num_runs", payload.numRuns),
                std_faithfulness=m.get("std_faithfulness", 0.0),
                std_support_rate=m.get("std_support_rate", 0.0),
                ci_95_faithfulness=m.get("ci_95_faithfulness", 0.0),
                ci_95_support_rate=m.get("ci_95_support_rate", 0.0),
                ablation_config_json=json.dumps(m.get("ablation_config", {})),
                raw_runs_json=json.dumps(m.get("raw_runs", [])),
                heuristic_metrics_json=json.dumps(m.get("heuristic_metrics", {})),
                details_json=json.dumps(m.get("details", [])),
            )
        )
    db.commit()
    return {
        "experimentId": exp_id,
        "experiment_id": exp_id,
        "variantsCount": len(study_out["variants"]),
        "statisticalComparisons": study_out["statistical_comparisons"],
    }


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)):
    exps = ExperimentRepository(db).list_experiments()
    metrics = db.query(EvaluationMetric).all()
    return {
        "experiments": [serialize_experiment(e) for e in exps],
        "metrics": [serialize_metric(m) for m in metrics],
    }


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    metrics = ExperimentRepository(db).get_metrics(experiment_id)
    human_summary = _summarize_human_evals(db, experiment_id)
    return {
        "experiment": serialize_experiment(exp),
        "metrics": [serialize_metric(m) for m in metrics],
        "humanEvaluation": human_summary,
    }


@router.post("/human", status_code=201)
def submit_human_evaluation(payload: HumanEvalPayload, db: Session = Depends(get_db)):
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == payload.experimentId).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    row = HumanEvaluation(
        id=str(uuid.uuid4()),
        experiment_id=payload.experimentId,
        sample_id=payload.sampleId,
        system_variant=payload.systemVariant,
        annotator=payload.annotator.strip() or "researcher",
        faithfulness_score=payload.faithfulnessScore,
        relevance_score=payload.relevanceScore,
        hallucination_present=payload.hallucinationPresent,
        notes=payload.notes.strip(),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "annotation": {
            "id": row.id,
            "experiment_id": row.experiment_id,
            "sample_id": row.sample_id,
            "system_variant": row.system_variant,
            "annotator": row.annotator,
            "faithfulness_score": row.faithfulness_score,
            "relevance_score": row.relevance_score,
            "hallucination_present": bool(row.hallucination_present),
            "notes": row.notes,
            "created_at": row.created_at.isoformat() if row.created_at else "",
        }
    }


def _summarize_human_evals(db: Session, experiment_id: str) -> Dict[str, Any]:
    rows = (
        db.query(HumanEvaluation)
        .filter(HumanEvaluation.experiment_id == experiment_id)
        .order_by(HumanEvaluation.created_at.desc())
        .all()
    )
    by_variant: Dict[str, List[HumanEvaluation]] = {}
    for r in rows:
        by_variant.setdefault(r.system_variant, []).append(r)

    summary = {}
    for variant, items in by_variant.items():
        n = len(items)
        summary[variant] = {
            "count": n,
            "avg_human_faithfulness": round(sum(i.faithfulness_score for i in items) / n, 4),
            "avg_human_relevance": round(sum(i.relevance_score for i in items) / n, 4),
            "human_hallucination_rate": round(sum(1 for i in items if i.hallucination_present) / n, 4),
        }

    return {
        "totalAnnotations": len(rows),
        "byVariant": summary,
        "annotations": [
            {
                "id": r.id,
                "experiment_id": r.experiment_id,
                "sample_id": r.sample_id,
                "system_variant": r.system_variant,
                "annotator": r.annotator,
                "faithfulness_score": r.faithfulness_score,
                "relevance_score": r.relevance_score,
                "hallucination_present": bool(r.hallucination_present),
                "notes": r.notes,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ],
    }


@router.get("/experiments/{experiment_id}/human")
def get_human_evaluations(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return _summarize_human_evals(db, experiment_id)


@router.get("/experiments/{experiment_id}/export")
def export_experiment(experiment_id: str, format: str = Query("json"), db: Session = Depends(get_db)):
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    metrics = ExperimentRepository(db).get_metrics(experiment_id)
    human_eval = _summarize_human_evals(db, experiment_id)

    if format.lower() == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "experiment_id",
                "experiment_name",
                "dataset_name",
                "dataset_source",
                "dataset_version",
                "dataset_license",
                "dataset_split",
                "system_variant",
                "num_runs",
                "precision_at_k",
                "recall_at_k",
                "mrr",
                "ndcg",
                "answer_faithfulness",
                "ci_95_faithfulness",
                "claim_support_rate",
                "ci_95_support_rate",
                "unsupported_claim_rate",
                "contradiction_rate",
                "answer_relevance",
                "abstention_rate",
                "correction_success_rate",
                "avg_response_time_ms",
                "is_ground_truth_based",
            ]
        )
        for m in metrics:
            writer.writerow(
                [
                    exp.id,
                    exp.name,
                    exp.dataset_name,
                    getattr(exp, "dataset_source", "synthetic_sanity"),
                    getattr(exp, "dataset_version", "1.0"),
                    getattr(exp, "dataset_license", ""),
                    getattr(exp, "dataset_split", "sanity"),
                    m.system_variant,
                    getattr(m, "num_runs", 1),
                    m.precision_at_k,
                    m.recall_at_k,
                    m.mrr,
                    m.ndcg,
                    m.answer_faithfulness,
                    getattr(m, "ci_95_faithfulness", 0.0),
                    m.claim_support_rate,
                    getattr(m, "ci_95_support_rate", 0.0),
                    m.unsupported_claim_rate,
                    m.contradiction_rate,
                    m.answer_relevance,
                    m.abstention_rate,
                    m.correction_success_rate,
                    m.avg_response_time_ms,
                    1 if m.is_ground_truth_based else 0,
                ]
            )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="trustrag_experiment_{exp.id}.csv"'},
        )

    payload = json.dumps(
        {
            "experiment": serialize_experiment(exp),
            "metrics": [serialize_metric(m) for m in metrics],
            "humanEvaluation": human_eval,
        },
        indent=2,
    )
    return Response(
        content=payload,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="trustrag_experiment_{exp.id}.json"'},
    )


@router.get("/compare")
def compare_latest(db: Session = Depends(get_db)):
    exp = (
        db.query(EvaluationExperiment)
        .filter(EvaluationExperiment.mode == "compare")
        .order_by(EvaluationExperiment.created_at.desc())
        .first()
    )
    if not exp:
        return {"experiment": None, "metrics": []}
    metrics = ExperimentRepository(db).get_metrics(exp.id)
    return {
        "experiment": serialize_experiment(exp),
        "metrics": [serialize_metric(m) for m in metrics],
    }


@router.get("/experiments/{experiment_id}/reproducibility")
def export_reproducibility_report(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    repro = getattr(exp, "reproducibility_json", "{}") or "{}"
    return Response(
        content=repro,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="trustrag_reproducibility_{exp.id}.json"'},
    )


@router.get("/experiments/{experiment_id}/ablation-svg")
def export_ablation_svg(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    metrics = [serialize_metric(m) for m in ExperimentRepository(db).get_metrics(experiment_id)]
    svg_input = [
        {**m, "variant": m["system_variant"]}
        for m in metrics
    ]
    svg = render_ablation_svg_chart(svg_input, title=f"TrustRAG Ablation — {exp.name}")
    return Response(
        content=svg,
        media_type="image/svg+xml; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="trustrag_ablation_{exp.id}.svg"'},
    )


@router.get("/paper-package")
def get_paper_package(
    format: str = Query("json"),
    experimentId: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    cfg = serialize_model_config(get_or_create_model_config(db))
    datasets = list_datasets()["datasets"]

    base_exp = None
    abl_exp = None
    if experimentId:
        target = db.query(EvaluationExperiment).filter(EvaluationExperiment.id == experimentId).first()
        if not target:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        if getattr(target, "ablation_study", False):
            abl_exp = target
        else:
            base_exp = target

    if not base_exp:
        base_exp = (
            db.query(EvaluationExperiment)
            .filter(EvaluationExperiment.ablation_study == False)
            .order_by(EvaluationExperiment.created_at.desc())
            .first()
        )
    if not abl_exp:
        abl_exp = (
            db.query(EvaluationExperiment)
            .filter(EvaluationExperiment.ablation_study == True)
            .order_by(EvaluationExperiment.created_at.desc())
            .first()
        )

    base_metrics = (
        [serialize_metric(m) for m in ExperimentRepository(db).get_metrics(base_exp.id)]
        if base_exp
        else []
    )
    abl_metrics = (
        [serialize_metric(m) for m in ExperimentRepository(db).get_metrics(abl_exp.id)]
        if abl_exp
        else []
    )
    human_summary = _summarize_human_evals(db, (abl_exp or base_exp).id) if (abl_exp or base_exp) else None
    emb = get_embedding_service(cfg.get("embedding_model"), get_settings().device)
    nli = get_nli_verifier(cfg.get("verifier_model"), get_settings().device)
    pkg = generate_research_paper_package(
        model_config=cfg,
        datasets=datasets,
        baseline_experiment=serialize_experiment(base_exp) if base_exp else None,
        baseline_metrics=base_metrics,
        ablation_experiment=serialize_experiment(abl_exp) if abl_exp else None,
        ablation_metrics=abl_metrics,
        runtime_modes={
            "embedding_mode": emb.last_mode,
            "verification_mode": nli.last_mode,
            "device": emb.device,
        },
        human_eval_summary=human_summary,
    )

    if format.lower() == "markdown" or format.lower() == "md":
        return Response(
            content=pkg["markdown"],
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="trustrag_research_paper_package.md"'},
        )
    return pkg
