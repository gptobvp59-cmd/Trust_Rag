"""Reproducible CLI runner for TrustRAG's 6-configuration ablation study and statistical analysis."""
import argparse
import json
import uuid
from pathlib import Path
from backend.app.api.routes.documents import ingest_sample_corpus
from backend.app.api.routes.evaluation import _resolve_dataset
from backend.app.database.database import SessionLocal
from backend.app.database.migrations import apply_sqlite_migrations
from backend.app.database.models import Document, EvaluationExperiment, EvaluationMetric
from backend.app.dependencies import build_controller, get_embedding_service, get_nli_verifier, get_or_create_model_config
from backend.app.evaluation.ablation_runner import AblationStudyRunner
from backend.app.evaluation.statistics import build_reproducibility_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible 6-variant TrustRAG ablation study.")
    parser.add_argument("--config", default="configs/ablation_study.json", help="Path to ablation config JSON.")
    parser.add_argument("--dataset", default=None, help="Override dataset ID.")
    parser.add_argument("--samples", type=int, default=None, help="Override sample limit.")
    parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top-K.")
    parser.add_argument("--runs", type=int, default=None, help="Repeated runs count (1-10).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--output-dir", default="results/ablation/latest", help="Directory for CSV/JSON/SVG outputs.")
    parser.add_argument("--save-db", action="store_true", help="Persist ablation experiment into trustrag.db.")
    args = parser.parse_args()

    cfg_file = Path(args.config)
    study_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}

    ds_key = args.dataset or study_cfg.get("dataset_name", "synthetic_trustrag_sanity")
    sample_limit = args.samples or int(study_cfg.get("sample_size", 6))
    top_k = args.top_k or int(study_cfg.get("top_k", 5))
    num_runs = max(1, min(10, args.runs or int(study_cfg.get("num_runs", 3))))
    seed = args.seed if args.seed is not None else int(study_cfg.get("random_seed", 42))

    apply_sqlite_migrations("trustrag.db")
    db = SessionLocal()
    try:
        if db.query(Document).count() == 0:
            ingest_sample_corpus(db)
        model_cfg = get_or_create_model_config(db)
        ds_meta = _resolve_dataset(ds_key)
        samples = ds_meta["loader"](ds_meta["path"], limit=max(1, sample_limit))
        if not samples:
            raise RuntimeError(f"Dataset '{ds_key}' contains no usable samples.")

        ctrl = build_controller(db)
        runner = AblationStudyRunner(ctrl)
        study_out = runner.run_study(samples, top_k=top_k, num_runs=num_runs, seed=seed)

        emb = get_embedding_service()
        nli = get_nli_verifier()
        runtime_modes = {
            "embedding_mode": emb.last_mode,
            "verification_mode": nli.last_mode,
            "device": emb.device,
        }
        exp_id = str(uuid.uuid4())
        repro = build_reproducibility_report(
            experiment_id=exp_id,
            experiment_name=study_cfg.get("study_name", "TrustRAG Ablation Study"),
            dataset_meta={
                "dataset_id": ds_key,
                "dataset_source": ds_meta.get("datasetSource", "synthetic_sanity"),
                "dataset_version": ds_meta.get("datasetVersion", "1.0"),
                "dataset_license": ds_meta.get("licenseNote", "Internal MIT"),
                "dataset_split": ds_meta.get("datasetSplit", "sanity"),
                "isOfficial": bool(ds_meta.get("isOfficial", False)),
                "sample_count": len(samples),
            },
            model_config={
                "active_provider": model_cfg.active_provider,
                "embedding_model": model_cfg.embedding_model,
                "verifier_model": model_cfg.verifier_model,
                "fusion_method": model_cfg.fusion_method,
                "top_k": top_k,
                "chunk_size": model_cfg.chunk_size,
                "support_threshold": model_cfg.support_threshold,
                "contradiction_threshold": model_cfg.contradiction_threshold,
                "min_claim_support_ratio": model_cfg.min_claim_support_ratio,
                "max_correction_iterations": model_cfg.max_correction_iterations,
            },
            seed=seed,
            num_runs=num_runs,
            runtime_modes=runtime_modes,
            statistical_comparisons=study_out["statistical_comparisons"],
        )

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ablation_results.csv").write_text(study_out["csv_content"], encoding="utf-8")
        (out_dir / "ablation_chart.svg").write_text(study_out["svg_chart"], encoding="utf-8")
        (out_dir / "ablation_table.md").write_text(study_out["markdown_table"], encoding="utf-8")
        (out_dir / "reproducibility_report.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
        (out_dir / "ablation_raw.json").write_text(
            json.dumps(
                {
                    "experiment_id": exp_id,
                    "reproducibility": repro,
                    "variants": study_out["variants"],
                    "statistical_comparisons": study_out["statistical_comparisons"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        if args.save_db:
            exp = EvaluationExperiment(
                id=exp_id,
                name=study_cfg.get("study_name", "TrustRAG Ablation Study"),
                dataset_name=ds_key,
                dataset_source=ds_meta.get("datasetSource", "synthetic_sanity"),
                dataset_version=ds_meta.get("datasetVersion", "1.0"),
                dataset_license=ds_meta.get("licenseNote", "Internal MIT"),
                dataset_split=ds_meta.get("datasetSplit", "sanity"),
                mode="ablation",
                sample_size=len(samples),
                repeated_runs=num_runs,
                random_seed=seed,
                ablation_study=True,
                top_k=top_k,
                chunk_size=model_cfg.chunk_size,
                verification_threshold=model_cfg.support_threshold,
                max_iterations=model_cfg.max_correction_iterations,
                config_json=json.dumps(repro["model_and_thresholds"]),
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
                        num_runs=m.get("num_runs", num_runs),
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

        print(study_out["markdown_table"])
        print(f"\nSaved ablation outputs to {out_dir}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
