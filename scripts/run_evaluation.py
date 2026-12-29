"""CLI script to run Baseline RAG vs TrustRAG evaluation on sample datasets."""
import json
from pathlib import Path
from datasets.adapters import DatasetAdapter
from backend.app.database.database import SessionLocal
from backend.app.dependencies import build_controller
from backend.app.evaluation.benchmark_runner import BenchmarkRunner


def main():
    samples = DatasetAdapter.load_hotpotqa_sample("datasets/evaluation/hotpotqa_sample.json", limit=5)
    db = SessionLocal()
    try:
        ctrl = build_controller(db)
        runner = BenchmarkRunner(ctrl)
        baseline = runner.evaluate_samples(samples, adaptive=False)
        trustrag = runner.evaluate_samples(samples, adaptive=True)
        out = {"baseline_rag": baseline, "trustrag": trustrag}
        Path("results/metrics").mkdir(parents=True, exist_ok=True)
        Path("results/metrics/latest_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
