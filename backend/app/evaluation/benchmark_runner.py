import re
from pathlib import Path
from typing import Dict, List, Set, Tuple
from backend.app.correction.adaptive_controller import AdaptiveCorrectionController, PipelineResult
from backend.app.evaluation.claim_metrics import compute_claim_rates
from backend.app.evaluation.correction_metrics import compute_correction_rates
from backend.app.evaluation.latency_metrics import average_latency_ms
from backend.app.evaluation.retrieval_metrics import (
    mean_and_ci95,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def _heuristic_lexical_overlap(text_a: str, text_b: str) -> float:
    tokens_a = {w for w in re.findall(r"[a-z0-9]+", (text_a or "").lower()) if len(w) > 3}
    tokens_b = {w for w in re.findall(r"[a-z0-9]+", (text_b or "").lower()) if len(w) > 3}
    if not tokens_a or not tokens_b:
        return 0.0
    hits = len(tokens_a & tokens_b)
    return round(min(1.0, hits / max(1, min(len(tokens_a), 15))), 4)


def _canonical_gt_docs(sample: Dict) -> List[str]:
    seen = []
    for raw in sample.get("relevant_doc_ids") or []:
        s = str(raw).strip().lower()
        if s and s not in seen:
            seen.append(s)
    return seen


def _canonical_gt_passages(sample: Dict) -> List[str]:
    seen = []
    for raw in sample.get("relevant_passage_ids") or []:
        s = str(raw).strip().lower()
        if s and s not in seen:
            seen.append(s)
    return seen


class BenchmarkRunner:
    """Runs identical samples, corpus, and model config across Baseline RAG vs TrustRAG.

    Retrieval metrics (Precision@K, Recall@K, MRR, nDCG) are computed strictly from
    explicit ground-truth relevant_doc_ids / relevant_passage_ids. When a sample lacks
    ground-truth relevance IDs, retrieval metrics are NOT fabricated via token overlap;
    lexical overlap is reported solely inside heuristic_metrics.
    """

    def __init__(self, controller: AdaptiveCorrectionController):
        self.controller = controller

    def evaluate_samples(
        self,
        samples: List[Dict],
        adaptive: bool = True,
        top_k: int = 5,
        variant_name: str | None = None,
        controller_kwargs: Dict | None = None,
        seed: int = 42,
    ) -> Dict:
        import random as _random

        _random.seed(seed)
        results: List[PipelineResult] = []
        p_scores: List[float] = []
        r_scores: List[float] = []
        mrr_scores: List[float] = []
        ndcg_scores: List[float] = []
        gt_evaluated_count = 0

        faith_scores: List[float] = []
        sup_rates: List[float] = []
        unsup_rates: List[float] = []
        con_rates: List[float] = []
        heuristic_ctx_overlaps: List[float] = []
        heuristic_ans_overlaps: List[float] = []
        details: List[Dict] = []

        run_kwargs = dict(controller_kwargs or {})
        for sample in samples:
            res = self.controller.run(
                sample["question"],
                adaptive=adaptive,
                top_k=top_k,
                **run_kwargs,
            )
            results.append(res)

            gt_docs = _canonical_gt_docs(sample)
            gt_passages = _canonical_gt_passages(sample)
            total_relevant = len(gt_docs) if gt_docs else len(gt_passages)
            sample_has_gt = total_relevant > 0

            rel_flags: List[int] = []
            seen_relevant_keys: Set[str] = set()
            for ch in res.evidence[:top_k]:
                ch_id = (ch.chunk_id or "").strip().lower()
                doc_id = (ch.document_id or "").strip().lower()
                fname = (ch.filename or "").strip().lower()
                stem = Path(fname).stem if fname else ""

                matched_gt = None
                # Prefer exact chunk/passage IDs when the corpus has a real ID mapping.
                if gt_passages and ch_id in gt_passages:
                    matched_gt = f"p:{ch_id}"
                # HotpotQA/FEVER passage IDs often look like "Title#sent_3", while
                # indexed chunks have generated UUIDs. In that case evaluate at the
                # document-title level instead of returning false zero retrieval scores.
                if matched_gt is None and gt_docs:
                    for gt in gt_docs:
                        gt_stem = Path(gt).stem.lower()
                        passage_titles = [Path(pid.split("#", 1)[0]).stem.lower() for pid in gt_passages]
                        if (
                            doc_id.lower() == gt or fname.lower() == gt
                            or (stem and stem.lower() == gt_stem)
                            or (gt_stem and stem and gt_stem in passage_titles and stem.lower() == gt_stem)
                        ):
                            matched_gt = f"d:{gt}"
                            break

                if matched_gt and matched_gt not in seen_relevant_keys:
                    rel_flags.append(1)
                    seen_relevant_keys.add(matched_gt)
                else:
                    rel_flags.append(0)

            if sample_has_gt:
                gt_evaluated_count += 1
                p_val = precision_at_k(rel_flags, top_k)
                r_val = recall_at_k(rel_flags, total_relevant, top_k)
                mrr_val = mean_reciprocal_rank(rel_flags)
                ndcg_val = ndcg_at_k(rel_flags, top_k, total_relevant=total_relevant)
                p_scores.append(p_val)
                r_scores.append(r_val)
                mrr_scores.append(mrr_val)
                ndcg_scores.append(ndcg_val)
            else:
                p_val = 0.0
                r_val = 0.0
                mrr_val = 0.0
                ndcg_val = 0.0

            joined_evidence = " ".join(ch.chunk_text for ch in res.evidence[:top_k])
            ctx_overlap = _heuristic_lexical_overlap(joined_evidence, sample.get("supporting_context", ""))
            ans_overlap = _heuristic_lexical_overlap(res.final_answer, f"{sample.get('reference_answer', '')} {sample['question']}")
            heuristic_ctx_overlaps.append(ctx_overlap)
            heuristic_ans_overlaps.append(ans_overlap)

            cr = compute_claim_rates(res.verification_report)
            faith_scores.append(res.verification_report.overall_faithfulness)
            sup_rates.append(cr["claim_support_rate"])
            unsup_rates.append(cr["unsupported_claim_rate"])
            con_rates.append(cr["contradiction_rate"])

            details.append(
                {
                    "sampleId": sample.get("id", ""),
                    "recordId": sample.get("record_id", sample.get("id", "")),
                    "question": sample["question"],
                    "groundTruthLabel": sample.get("label", "SUPPORTED"),
                    "hasGroundTruthIds": sample_has_gt,
                    "status": res.status,
                    "generationMode": res.generation_mode,
                    "verificationMode": res.verification_report.verification_mode,
                    "supportRate": res.verification_report.support_rate,
                    "faithfulness": res.verification_report.overall_faithfulness,
                    "contradictionRate": cr["contradiction_rate"],
                    "unsupportedRate": cr["unsupported_claim_rate"],
                    "latencyMs": res.latency_ms,
                    "iterationsCount": len(res.correction_history),
                    "retrievalAttempts": res.retrieval_attempts,
                    "precisionAtK": round(p_val, 4),
                    "recallAtK": round(r_val, 4),
                    "mrr": round(mrr_val, 4),
                    "ndcg": round(ndcg_val, 4),
                    "heuristicAnswerOverlap": ans_overlap,
                    "heuristicContextOverlap": ctx_overlap,
                }
            )

        corr = compute_correction_rates(results)
        n = max(1, len(samples))
        is_gt = gt_evaluated_count > 0
        gt_denom = max(1, gt_evaluated_count)

        heuristic_metrics = {
            "heuristic_answer_lexical_overlap": round(sum(heuristic_ans_overlaps) / n, 4),
            "heuristic_context_lexical_overlap": round(sum(heuristic_ctx_overlaps) / n, 4),
            "gt_samples_covered": gt_evaluated_count,
            "total_samples": len(samples),
            "answer_relevance_metric": "HEURISTIC_ANSWER_LEXICAL_OVERLAP",
            "note": "Lexical overlap indicators are heuristic estimates only; not a validated semantic answer-relevance metric and never used in place of ground-truth retrieval metrics.",
        }

        return {
            "variant": variant_name or ("trustrag" if adaptive else "baseline_rag"),
            "precision_at_k": round(sum(p_scores) / gt_denom, 4) if is_gt else 0.0,
            "recall_at_k": round(sum(r_scores) / gt_denom, 4) if is_gt else 0.0,
            "mrr": round(sum(mrr_scores) / gt_denom, 4) if is_gt else 0.0,
            "ndcg": round(sum(ndcg_scores) / gt_denom, 4) if is_gt else 0.0,
            "answer_faithfulness": round(sum(faith_scores) / n, 4),
            "claim_support_rate": round(sum(sup_rates) / n, 4),
            "unsupported_claim_rate": round(sum(unsup_rates) / n, 4),
            "contradiction_rate": round(sum(con_rates) / n, 4),
            # Preserve answer_relevance column purely from explicit heuristic overlap and document it honestly
            "answer_relevance": heuristic_metrics["heuristic_answer_lexical_overlap"],
            "abstention_rate": round(corr["abstention_rate"], 4),
            "correction_success_rate": round(corr["correction_success_rate"], 4),
            "avg_response_time_ms": average_latency_ms([r.latency_ms for r in results]),
            "is_ground_truth_based": is_gt,
            "num_runs": 1,
            "std_faithfulness": 0.0,
            "std_support_rate": 0.0,
            "ci_95_faithfulness": 0.0,
            "ci_95_support_rate": 0.0,
            "heuristic_metrics": heuristic_metrics,
            "details": details,
        }

    def evaluate_repeated(
        self,
        samples: List[Dict],
        adaptive: bool = True,
        top_k: int = 5,
        num_runs: int = 1,
        variant_name: str | None = None,
        controller_kwargs: Dict | None = None,
        seed: int = 42,
    ) -> Dict:
        runs_count = max(1, min(10, int(num_runs)))
        run_outputs = [
            self.evaluate_samples(
                samples,
                adaptive=adaptive,
                top_k=top_k,
                variant_name=variant_name,
                controller_kwargs=controller_kwargs,
                seed=seed + idx,
            )
            for idx in range(runs_count)
        ]

        scalar_keys = [
            "precision_at_k",
            "recall_at_k",
            "mrr",
            "ndcg",
            "answer_faithfulness",
            "claim_support_rate",
            "unsupported_claim_rate",
            "contradiction_rate",
            "answer_relevance",
            "abstention_rate",
            "correction_success_rate",
            "avg_response_time_ms",
        ]
        raw_runs = [
            {"run_index": i + 1, "seed": seed + i, **{k: r[k] for k in scalar_keys}}
            for i, r in enumerate(run_outputs)
        ]

        if runs_count == 1:
            out = dict(run_outputs[0])
            out["raw_runs"] = raw_runs
            return out

        aggregated = dict(run_outputs[-1])
        for key in scalar_keys:
            aggregated[key] = mean_and_ci95([float(r[key]) for r in run_outputs])["mean"]

        faith_stats = mean_and_ci95([float(r["answer_faithfulness"]) for r in run_outputs])
        sup_stats = mean_and_ci95([float(r["claim_support_rate"]) for r in run_outputs])
        aggregated["num_runs"] = runs_count
        aggregated["std_faithfulness"] = faith_stats["std"]
        aggregated["std_support_rate"] = sup_stats["std"]
        aggregated["ci_95_faithfulness"] = faith_stats["ci95"]
        aggregated["ci_95_support_rate"] = sup_stats["ci95"]
        aggregated["raw_runs"] = raw_runs
        aggregated["heuristic_metrics"] = {
            **run_outputs[-1].get("heuristic_metrics", {}),
            "repeated_runs": runs_count,
            "faithfulness_std": faith_stats["std"],
            "support_rate_std": sup_stats["std"],
        }
        return aggregated
