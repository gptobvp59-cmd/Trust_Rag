"""CLI script to export TrustRAG's 19-section Research Paper Preparation Package from trustrag.db."""
import argparse
import json
from pathlib import Path
from backend.app.api.routes.evaluation import list_datasets, _summarize_human_evals
from backend.app.api.serializers import serialize_experiment, serialize_metric, serialize_model_config
from backend.app.database.database import SessionLocal
from backend.app.database.migrations import apply_sqlite_migrations
from backend.app.database.models import EvaluationExperiment, EvaluationMetric
from backend.app.dependencies import get_embedding_service, get_nli_verifier, get_or_create_model_config
from backend.app.evaluation.paper_generator import generate_research_paper_package


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TrustRAG research paper preparation package.")
    parser.add_argument("--output-dir", default="results/paper_package", help="Output directory for Markdown & JSON.")
    args = parser.parse_args()

    apply_sqlite_migrations("trustrag.db")
    db = SessionLocal()
    try:
        cfg = serialize_model_config(get_or_create_model_config(db))
        datasets = list_datasets()["datasets"]

        base_exp = (
            db.query(EvaluationExperiment)
            .filter(EvaluationExperiment.ablation_study == False)
            .order_by(EvaluationExperiment.created_at.desc())
            .first()
        )
        base_metrics = (
            [serialize_metric(m) for m in db.query(EvaluationMetric).filter(EvaluationMetric.experiment_id == base_exp.id).all()]
            if base_exp
            else []
        )

        abl_exp = (
            db.query(EvaluationExperiment)
            .filter(EvaluationExperiment.ablation_study == True)
            .order_by(EvaluationExperiment.created_at.desc())
            .first()
        )
        abl_metrics = (
            [serialize_metric(m) for m in db.query(EvaluationMetric).filter(EvaluationMetric.experiment_id == abl_exp.id).all()]
            if abl_exp
            else []
        )

        human_summary = (
            _summarize_human_evals(db, (abl_exp or base_exp).id) if (abl_exp or base_exp) else None
        )
        emb = get_embedding_service()
        nli = get_nli_verifier()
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

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "trustrag_research_paper.md").write_text(pkg["markdown"], encoding="utf-8")
        (out_dir / "trustrag_paper_package.json").write_text(json.dumps(pkg, indent=2), encoding="utf-8")
        print(f"Generated research paper package in {out_dir}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
