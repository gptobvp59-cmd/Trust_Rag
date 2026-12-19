"""Reproducible 6-configuration Ablation Study Runner for TrustRAG."""
import csv
import io
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController
from backend.app.evaluation.benchmark_runner import BenchmarkRunner
from backend.app.evaluation.statistics import compare_paired_variants


@dataclass(frozen=True)
class AblationVariantConfig:
    variant_id: str
    label: str
    description: str
    retrieval_mode: str
    verify_in_pipeline: bool
    adaptive_retrieval_enabled: bool
    regeneration_enabled: bool
    abstention_enabled: bool

    def to_controller_kwargs(self) -> Dict[str, Any]:
        return {
            "retrieval_mode": self.retrieval_mode,
            "verify_in_pipeline": self.verify_in_pipeline,
            "adaptive_retrieval_enabled": self.adaptive_retrieval_enabled,
            "regeneration_enabled": self.regeneration_enabled,
            "abstention_enabled": self.abstention_enabled,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "label": self.label,
            "description": self.description,
            "retrieval_mode": self.retrieval_mode,
            "verify_in_pipeline": self.verify_in_pipeline,
            "adaptive_retrieval_enabled": self.adaptive_retrieval_enabled,
            "regeneration_enabled": self.regeneration_enabled,
            "abstention_enabled": self.abstention_enabled,
        }


ABLATION_VARIANTS: List[AblationVariantConfig] = [
    AblationVariantConfig(
        variant_id="semantic_rag",
        label="1. Standard RAG (Semantic)",
        description="Dense vector retrieval only; single-pass generation; no NLI gating or correction.",
        retrieval_mode="semantic",
        verify_in_pipeline=False,
        adaptive_retrieval_enabled=False,
        regeneration_enabled=False,
        abstention_enabled=False,
    ),
    AblationVariantConfig(
        variant_id="bm25_rag",
        label="2. Standard RAG (BM25)",
        description="Okapi BM25 lexical retrieval only; single-pass generation; no NLI gating or correction.",
        retrieval_mode="bm25",
        verify_in_pipeline=False,
        adaptive_retrieval_enabled=False,
        regeneration_enabled=False,
        abstention_enabled=False,
    ),
    AblationVariantConfig(
        variant_id="hybrid_rag",
        label="3. Hybrid RAG (Semantic + BM25)",
        description="Hybrid semantic + BM25 fusion retrieval; single-pass generation; no inline NLI gating.",
        retrieval_mode="hybrid",
        verify_in_pipeline=False,
        adaptive_retrieval_enabled=False,
        regeneration_enabled=False,
        abstention_enabled=False,
    ),
    AblationVariantConfig(
        variant_id="hybrid_nli_rag",
        label="4. Hybrid RAG + NLI Verification",
        description="Hybrid retrieval with inline NLI claim decomposition and verification reporting (no correction loop).",
        retrieval_mode="hybrid",
        verify_in_pipeline=True,
        adaptive_retrieval_enabled=False,
        regeneration_enabled=False,
        abstention_enabled=False,
    ),
    AblationVariantConfig(
        variant_id="hybrid_nli_adaptive_rag",
        label="5. Hybrid + NLI + Adaptive Retrieval",
        description="Hybrid retrieval + NLI verification + query-rewritten adaptive re-retrieval on weak/conflicting claims.",
        retrieval_mode="hybrid",
        verify_in_pipeline=True,
        adaptive_retrieval_enabled=True,
        regeneration_enabled=False,
        abstention_enabled=False,
    ),
    AblationVariantConfig(
        variant_id="full_trustrag",
        label="6. Full TrustRAG",
        description="Full pipeline: hybrid retrieval + NLI verification + adaptive retrieval + grounded regeneration + calibrated abstention.",
        retrieval_mode="hybrid",
        verify_in_pipeline=True,
        adaptive_retrieval_enabled=True,
        regeneration_enabled=True,
        abstention_enabled=True,
    ),
]


def _extract_sample_scores(result_dict: Dict[str, Any], field: str) -> List[float]:
    return [float(d.get(field, 0.0)) for d in result_dict.get("details", [])]


def _extract_sample_pass(result_dict: Dict[str, Any]) -> List[bool]:
    return [float(d.get("faithfulness", 0.0)) >= 0.7 for d in result_dict.get("details", [])]


def render_ablation_svg_chart(variant_results: List[Dict[str, Any]], title: str = "TrustRAG Ablation Comparison") -> str:
    """Render a clean, standalone SVG grouped bar chart from actual ablation metrics."""
    width = 920
    height = 380
    pad_left = 65
    pad_right = 30
    pad_top = 50
    pad_bottom = 95
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    n = max(1, len(variant_results))
    group_w = plot_w / n
    bar_w = min(22.0, group_w * 0.24)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_left}" y="26" font-family="sans-serif" font-size="15" font-weight="600" fill="#0f172a">{title}</text>',
    ]
    for pct in (0, 25, 50, 75, 100):
        y = pad_top + plot_h - (pct / 100.0) * plot_h
        lines.append(f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="monospace" font-size="10" fill="#64748b">{pct}%</text>')

    colors = [
        ("answer_faithfulness", "Faithfulness", "#2563eb"),
        ("claim_support_rate", "Claim Support", "#16a34a"),
        ("unsupported_claim_rate", "Unsupported", "#dc2626"),
    ]

    for idx, res in enumerate(variant_results):
        cx = pad_left + idx * group_w + group_w * 0.15
        for b_idx, (key, _, color) in enumerate(colors):
            val = max(0.0, min(1.0, float(res.get(key, 0.0))))
            bh = val * plot_h
            bx = cx + b_idx * (bar_w + 4)
            by = pad_top + plot_h - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="monospace" font-size="9" fill="#334155">{val * 100:.0f}</text>'
            )
        label = str(res.get("variant", ""))
        lines.append(
            f'<text x="{cx + bar_w * 1.6:.1f}" y="{pad_top + plot_h + 18}" text-anchor="middle" font-family="monospace" font-size="10" fill="#0f172a">{label}</text>'
        )

    # Legend
    lx = width - pad_right - 340
    for idx, (_, lbl, color) in enumerate(colors):
        x0 = lx + idx * 115
        lines.append(f'<rect x="{x0}" y="16" width="10" height="10" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{x0 + 15}" y="25" font-family="sans-serif" font-size="11" fill="#334155">{lbl}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def format_ablation_markdown_table(variant_results: List[Dict[str, Any]]) -> str:
    header = (
        "| Configuration | P@K | R@K | MRR | nDCG | Support | Unsupported | Contradiction | "
        "Faithfulness (CI95) | Overlap | Abstain | Corr. Success | Latency (ms) |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, sep]
    for r in variant_results:
        gt = bool(r.get("is_ground_truth_based"))
        pk = f"{r['precision_at_k']:.3f}" if gt else "N/A"
        rk = f"{r['recall_at_k']:.3f}" if gt else "N/A"
        mrr = f"{r['mrr']:.3f}" if gt else "N/A"
        ndcg = f"{r['ndcg']:.3f}" if gt else "N/A"
        ci_f = float(r.get("ci_95_faithfulness", 0.0))
        faith_str = f"{r['answer_faithfulness']:.3f}" + (f" ±{ci_f:.3f}" if ci_f > 0 else "")
        rows.append(
            f"| {r.get('label', r['variant'])} | {pk} | {rk} | {mrr} | {ndcg} | "
            f"{r['claim_support_rate']:.3f} | {r['unsupported_claim_rate']:.3f} | {r['contradiction_rate']:.3f} | "
            f"{faith_str} | {r['answer_relevance']:.3f} | {r['abstention_rate']:.3f} | "
            f"{r['correction_success_rate']:.3f} | {r['avg_response_time_ms']:.1f} |"
        )
    return "\n".join(rows)


def ablation_results_to_csv(variant_results: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "variant_id",
            "label",
            "retrieval_mode",
            "verify_in_pipeline",
            "adaptive_retrieval_enabled",
            "regeneration_enabled",
            "abstention_enabled",
            "num_runs",
            "is_ground_truth_based",
            "precision_at_k",
            "recall_at_k",
            "mrr",
            "ndcg",
            "claim_support_rate",
            "std_support_rate",
            "ci_95_support_rate",
            "unsupported_claim_rate",
            "contradiction_rate",
            "answer_faithfulness",
            "std_faithfulness",
            "ci_95_faithfulness",
            "answer_relevance",
            "abstention_rate",
            "correction_success_rate",
            "avg_response_time_ms",
        ]
    )
    for r in variant_results:
        cfg = r.get("ablation_config", {})
        writer.writerow(
            [
                r["variant"],
                r.get("label", r["variant"]),
                cfg.get("retrieval_mode", "hybrid"),
                cfg.get("verify_in_pipeline", True),
                cfg.get("adaptive_retrieval_enabled", False),
                cfg.get("regeneration_enabled", False),
                cfg.get("abstention_enabled", False),
                r.get("num_runs", 1),
                1 if r.get("is_ground_truth_based") else 0,
                r["precision_at_k"],
                r["recall_at_k"],
                r["mrr"],
                r["ndcg"],
                r["claim_support_rate"],
                r.get("std_support_rate", 0.0),
                r.get("ci_95_support_rate", 0.0),
                r["unsupported_claim_rate"],
                r["contradiction_rate"],
                r["answer_faithfulness"],
                r.get("std_faithfulness", 0.0),
                r.get("ci_95_faithfulness", 0.0),
                r["answer_relevance"],
                r["abstention_rate"],
                r["correction_success_rate"],
                r["avg_response_time_ms"],
            ]
        )
    return buf.getvalue()


class AblationStudyRunner:
    """Executes all 6 controlled ablation configurations on identical datasets and corpus."""

    def __init__(self, controller: AdaptiveCorrectionController):
        self.controller = controller
        self.benchmark = BenchmarkRunner(controller)

    def run_study(
        self,
        samples: List[Dict],
        top_k: int = 5,
        num_runs: int = 1,
        seed: int = 42,
        variants: Optional[List[AblationVariantConfig]] = None,
    ) -> Dict[str, Any]:
        selected = variants or ABLATION_VARIANTS
        results: List[Dict[str, Any]] = []
        for cfg in selected:
            res = self.benchmark.evaluate_repeated(
                samples,
                adaptive=cfg.adaptive_retrieval_enabled or cfg.regeneration_enabled or cfg.abstention_enabled,
                top_k=top_k,
                num_runs=num_runs,
                variant_name=cfg.variant_id,
                controller_kwargs=cfg.to_controller_kwargs(),
                seed=seed,
            )
            res["label"] = cfg.label
            res["ablation_config"] = cfg.to_dict()
            results.append(res)

        # Compute paired statistical tests comparing Full TrustRAG vs baseline/ablated configurations
        by_id = {r["variant"]: r for r in results}
        comparisons: List[Dict[str, Any]] = []
        full = by_id.get("full_trustrag")
        if full:
            full_faith = _extract_sample_scores(full, "faithfulness")
            full_pass = _extract_sample_pass(full)
            for base_id in (
                "semantic_rag",
                "bm25_rag",
                "hybrid_rag",
                "hybrid_nli_rag",
                "hybrid_nli_adaptive_rag",
            ):
                base = by_id.get(base_id)
                if not base:
                    continue
                comparisons.append(
                    compare_paired_variants(
                        base_id,
                        "full_trustrag",
                        _extract_sample_scores(base, "faithfulness"),
                        full_faith,
                        binary_a=_extract_sample_pass(base),
                        binary_b=full_pass,
                        metric_name="answer_faithfulness",
                    )
                )

        # Also compare semantic_rag vs hybrid_rag on retrieval Recall@K if GT IDs exist
        sem = by_id.get("semantic_rag")
        hyb = by_id.get("hybrid_rag")
        if sem and hyb and sem.get("is_ground_truth_based"):
            comparisons.append(
                compare_paired_variants(
                    "semantic_rag",
                    "hybrid_rag",
                    _extract_sample_scores(sem, "recallAtK"),
                    _extract_sample_scores(hyb, "recallAtK"),
                    metric_name="recall_at_k",
                )
            )

        return {
            "variants": results,
            "statistical_comparisons": comparisons,
            "markdown_table": format_ablation_markdown_table(results),
            "svg_chart": render_ablation_svg_chart(results),
            "csv_content": ablation_results_to_csv(results),
        }
