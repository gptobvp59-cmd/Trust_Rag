from typing import List
from backend.app.correction.adaptive_controller import PipelineResult


def compute_correction_rates(results: List[PipelineResult]) -> dict:
    if not results:
        return {"abstention_rate": 0.0, "correction_success_rate": 0.0}
    abstained = sum(1 for r in results if r.status == "ABSTAINED")
    needed = [r for r in results if any(s.decision in ("RETRIEVE_AGAIN", "REGENERATE") for s in r.correction_history)]
    succeeded = sum(1 for r in needed if r.status in ("CORRECTED", "ABSTAINED"))
    return {
        "abstention_rate": abstained / len(results),
        "correction_success_rate": (succeeded / len(needed)) if needed else 1.0,
    }
