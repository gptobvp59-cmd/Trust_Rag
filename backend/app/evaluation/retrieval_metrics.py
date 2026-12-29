import math
from typing import Dict, List, Optional, Sequence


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
    15: 2.131,
    20: 2.086,
    25: 2.060,
}


def precision_at_k(relevant_flags: Sequence[int], k: int) -> float:
    if k <= 0 or not relevant_flags:
        return 0.0
    top = relevant_flags[:k]
    return sum(1 for f in top if f) / len(top)


def recall_at_k(relevant_flags: Sequence[int], total_relevant: int, k: int) -> float:
    if k <= 0 or total_relevant <= 0 or not relevant_flags:
        return 0.0
    hits = sum(1 for f in relevant_flags[:k] if f)
    return min(1.0, hits / total_relevant)


def mean_reciprocal_rank(relevant_flags: Sequence[int]) -> float:
    for idx, flag in enumerate(relevant_flags, start=1):
        if flag:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    relevant_flags: Sequence[float],
    k: int,
    total_relevant: Optional[int] = None,
) -> float:
    if k <= 0 or not relevant_flags:
        return 0.0
    top = list(relevant_flags[:k])
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(top))
    if total_relevant is not None and total_relevant > 0:
        ideal_count = min(k, total_relevant)
        ideal = [1.0] * ideal_count + [0.0] * max(0, len(top) - ideal_count)
    else:
        ideal = sorted(top, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def mean_and_ci95(values: List[float]) -> Dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0}
    mean = sum(values) / n
    if n == 1:
        return {"mean": round(mean, 4), "std": 0.0, "ci95": 0.0}
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    std = math.sqrt(max(0.0, variance))
    df = n - 1
    if df >= 30:
        t_val = 1.96
    elif df in _T_CRIT_95:
        t_val = _T_CRIT_95[df]
    else:
        nearest = min(_T_CRIT_95.keys(), key=lambda key: abs(key - df))
        t_val = _T_CRIT_95[nearest]
    ci = t_val * (std / math.sqrt(n))
    return {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci, 4)}
