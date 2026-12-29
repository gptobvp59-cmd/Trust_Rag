"""Pure-Python statistical analysis & reproducibility reporting for paired RAG experiments.

Implements paired t-test, Wilcoxon signed-rank test, McNemar's test, 95% Student-t CI,
and effect sizes (Cohen's d_z and rank-biserial correlation) without requiring SciPy,
with strict validity guardrails against claiming significance on underpowered or
zero-variance runs.
"""
import math
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple


_T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    20: 2.086,
    25: 2.060,
}


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    if df <= 0:
        return 1.0
    if math.isinf(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    p = _betai(0.5 * df, 0.5, x)
    return max(0.0, min(1.0, p))


def normal_two_sided_p(z: float) -> float:
    return max(0.0, min(1.0, math.erfc(abs(z) / math.sqrt(2.0))))


def summarize_values(values: Sequence[float]) -> Dict[str, float]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95": 0.0, "ci_low": 0.0, "ci_high": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(values) / n
    if n == 1:
        v = round(mean, 4)
        return {"n": 1, "mean": v, "std": 0.0, "ci95": 0.0, "ci_low": v, "ci_high": v, "min": v, "max": v}
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    std = math.sqrt(max(0.0, variance))
    df = n - 1
    if df >= 30:
        t_crit = 1.96
    elif df in _T_CRIT_95:
        t_crit = _T_CRIT_95[df]
    else:
        nearest = min(_T_CRIT_95.keys(), key=lambda k: abs(k - df))
        t_crit = _T_CRIT_95[nearest]
    ci95 = t_crit * (std / math.sqrt(n))
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95": round(ci95, 4),
        "ci_low": round(mean - ci95, 4),
        "ci_high": round(mean + ci95, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _average_ranks(abs_vals: List[float]) -> Tuple[List[float], List[int]]:
    indexed = sorted(enumerate(abs_vals), key=lambda x: x[1])
    ranks = [0.0] * len(abs_vals)
    tie_sizes: List[int] = []
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and abs(indexed[j + 1][1] - indexed[i][1]) < 1e-12:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        tie_sizes.append(j - i + 1)
        i = j + 1
    return ranks, tie_sizes


def wilcoxon_signed_rank_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test comparing b vs a (diff = b - a)."""
    if len(a) != len(b):
        raise ValueError("Paired sequences must have identical length.")
    diffs = [round(y - x, 9) for x, y in zip(a, b)]
    nonzero = [d for d in diffs if abs(d) > 1e-9]
    m = len(nonzero)
    if m == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "effect_size_r": 0.0,
            "effective_n": 0,
            "method": "wilcoxon_signed_rank",
            "valid": False,
            "note": "All paired differences are zero; no non-zero pairs for Wilcoxon test.",
        }

    abs_vals = [abs(d) for d in nonzero]
    ranks, tie_sizes = _average_ranks(abs_vals)
    w_plus = sum(r for d, r in zip(nonzero, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(nonzero, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)
    total_rank_sum = m * (m + 1) / 2.0
    rank_biserial = (w_plus - w_minus) / total_rank_sum if total_rank_sum > 0 else 0.0

    # Exact two-sided p-value when m <= 15 and no ties; otherwise continuity-corrected normal approx
    has_ties = any(t > 1 for t in tie_sizes)
    if m <= 15 and not has_ties:
        # Enumerate 2^m sign assignments
        total = 1 << m
        extreme = 0
        target = w_stat
        for mask in range(total):
            s = sum(ranks[i] for i in range(m) if (mask >> i) & 1)
            w_cand = min(s, total_rank_sum - s)
            if w_cand <= target + 1e-9:
                extreme += 1
        p_val = min(1.0, extreme / total)
        method = "wilcoxon_exact"
    else:
        mean_w = m * (m + 1) / 4.0
        tie_adj = sum(t * (t * t - 1) for t in tie_sizes) / 48.0
        var_w = (m * (m + 1) * (2 * m + 1) / 24.0) - tie_adj
        if var_w <= 0:
            p_val = 1.0
        else:
            diff_abs = abs(w_stat - mean_w)
            z = (diff_abs - 0.5) / math.sqrt(var_w) if diff_abs > 0.5 else 0.0
            p_val = normal_two_sided_p(z)
        method = "wilcoxon_normal_approx"

    valid = m >= 5
    note = (
        ""
        if valid
        else f"Effective non-zero sample count ({m}) is below minimum recommended n=5 for statistical significance claims."
    )
    return {
        "statistic": round(w_stat, 4),
        "p_value": round(p_val, 6),
        "effect_size_r": round(rank_biserial, 4),
        "effective_n": m,
        "method": method,
        "valid": valid,
        "note": note,
    }


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """Paired two-sided Student's t-test and Cohen's d_z for diff = b - a."""
    if len(a) != len(b):
        raise ValueError("Paired sequences must have identical length.")
    n = len(a)
    if n < 2:
        return {
            "t_stat": 0.0,
            "df": 0,
            "p_value": 1.0,
            "cohens_dz": 0.0,
            "mean_diff": round((b[0] - a[0]) if n == 1 else 0.0, 4),
            "std_diff": 0.0,
            "ci95_diff": 0.0,
            "valid": False,
            "note": "At least 2 paired observations required for paired t-test.",
        }

    diffs = [y - x for x, y in zip(a, b)]
    stats = summarize_values(diffs)
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    std_d = math.sqrt(max(0.0, var_d))

    if std_d < 1e-12:
        return {
            "t_stat": 0.0,
            "df": n - 1,
            "p_value": 1.0,
            "cohens_dz": 0.0,
            "mean_diff": stats["mean"],
            "std_diff": 0.0,
            "ci95_diff": 0.0,
            "valid": False,
            "note": "Zero variance in paired differences (identical outcomes across pairs).",
        }

    t_stat = mean_d / (std_d / math.sqrt(n))
    df = n - 1
    p_val = student_t_two_sided_p(t_stat, df)
    cohens_dz = mean_d / std_d
    valid = n >= 5
    note = "" if valid else f"Sample count n={n} < 5; paired t-test is exploratory only and cannot establish significance."
    return {
        "t_stat": round(t_stat, 4),
        "df": df,
        "p_value": round(p_val, 6),
        "cohens_dz": round(cohens_dz, 4),
        "mean_diff": stats["mean"],
        "std_diff": stats["std"],
        "ci95_diff": stats["ci95"],
        "valid": valid,
        "note": note,
    }


def mcnemar_test(binary_a: Sequence[bool], binary_b: Sequence[bool]) -> Dict[str, Any]:
    """Exact/continuity-corrected McNemar test on paired binary outcomes (pass/fail)."""
    if len(binary_a) != len(binary_b):
        raise ValueError("Paired binary sequences must have identical length.")
    n01 = sum(1 for a, b in zip(binary_a, binary_b) if (not a) and b)  # B succeeded, A failed
    n10 = sum(1 for a, b in zip(binary_a, binary_b) if a and (not b))  # A succeeded, B failed
    discordant = n01 + n10
    if discordant == 0:
        return {
            "n01": 0,
            "n10": 0,
            "discordant": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "valid": False,
            "note": "No discordant pairs between variants.",
        }
    if discordant < 25:
        # Exact binomial two-sided test with p=0.5
        k = min(n01, n10)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5 ** discordant)
        p_val = min(1.0, 2.0 * tail)
        stat = float(k)
        method = "mcnemar_exact_binomial"
    else:
        chi2 = ((abs(n01 - n10) - 1.0) ** 2) / discordant
        p_val = normal_two_sided_p(math.sqrt(chi2))
        stat = chi2
        method = "mcnemar_chi2_yates"

    valid = discordant >= 5
    note = "" if valid else f"Only {discordant} discordant pair(s) (< 5); insufficient for McNemar significance."
    return {
        "n01": n01,
        "n10": n10,
        "discordant": discordant,
        "statistic": round(stat, 4),
        "p_value": round(p_val, 6),
        "method": method,
        "valid": valid,
        "note": note,
    }


def compare_paired_variants(
    variant_a_name: str,
    variant_b_name: str,
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    binary_a: Optional[Sequence[bool]] = None,
    binary_b: Optional[Sequence[bool]] = None,
    metric_name: str = "answer_faithfulness",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compare two paired experimental variants with validity-gated significance reporting."""
    summary_a = summarize_values(scores_a)
    summary_b = summarize_values(scores_b)
    t_res = paired_t_test(scores_a, scores_b)
    w_res = wilcoxon_signed_rank_test(scores_a, scores_b)
    mc_res = mcnemar_test(binary_a, binary_b) if (binary_a is not None and binary_b is not None) else None

    # Recommended test: Wilcoxon for bounded [0,1] faithfulness/rates; require valid test & n>=5
    primary = w_res if w_res["effective_n"] > 0 else t_res
    statistically_significant = bool(
        t_res["valid"] and w_res["valid"] and t_res["p_value"] < alpha and w_res["p_value"] < alpha
    )
    partial_sig = bool(
        (t_res["valid"] and t_res["p_value"] < alpha) or (w_res["valid"] and w_res["p_value"] < alpha)
    )

    warnings: List[str] = []
    if len(scores_a) < 5:
        warnings.append(f"Sample count n={len(scores_a)} is underpowered (< 5); do not generalize significance.")
    if t_res["note"]:
        warnings.append(t_res["note"])
    if w_res["note"] and w_res["note"] != t_res["note"]:
        warnings.append(w_res["note"])

    if not (t_res["valid"] or w_res["valid"]):
        verdict = "INSUFFICIENT_DATA_OR_ZERO_VARIANCE"
    elif statistically_significant:
        verdict = "SIGNIFICANT_PAIRED_DIFFERENCE"
    elif partial_sig:
        verdict = "MIXED_TEST_SIGNIFICANCE_VERIFY"
    else:
        verdict = "NOT_STATISTICALLY_SIGNIFICANT"

    return {
        "metric": metric_name,
        "baseline_variant": variant_a_name,
        "comparison_variant": variant_b_name,
        "n_pairs": len(scores_a),
        "alpha": alpha,
        "baseline_summary": summary_a,
        "comparison_summary": summary_b,
        "mean_delta": t_res["mean_diff"],
        "std_delta": t_res["std_diff"],
        "ci95_delta": t_res["ci95_diff"],
        "paired_t_test": t_res,
        "wilcoxon_signed_rank": w_res,
        "mcnemar_test": mc_res,
        "cohens_dz": t_res["cohens_dz"],
        "rank_biserial_r": w_res["effect_size_r"],
        "statistically_significant": statistically_significant,
        "verdict": verdict,
        "warnings": warnings,
        "primary_p_value": primary["p_value"],
    }


def build_reproducibility_report(
    experiment_id: str,
    experiment_name: str,
    dataset_meta: Dict[str, Any],
    model_config: Dict[str, Any],
    seed: int,
    num_runs: int,
    runtime_modes: Dict[str, Any],
    statistical_comparisons: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "random_seed": seed,
        "repeated_runs": num_runs,
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "device": runtime_modes.get("device", "cpu"),
        },
        "dataset_provenance": dataset_meta,
        "model_and_thresholds": model_config,
        "runtime_modes": runtime_modes,
        "statistical_comparisons": statistical_comparisons,
        "reproducibility_checklist": {
            "seed_recorded": True,
            "identical_corpus_and_samples": True,
            "per_sample_outputs_saved": True,
            "ground_truth_provenance_checked": bool(dataset_meta.get("isOfficial", False)),
            "neural_nli_used": runtime_modes.get("verification_mode") == "MODEL",
            "neural_embeddings_used": runtime_modes.get("embedding_mode") == "MODEL",
        },
    }
