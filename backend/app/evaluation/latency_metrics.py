from typing import List


def average_latency_ms(latencies_ms: List[int]) -> float:
    if not latencies_ms:
        return 0.0
    return round(sum(latencies_ms) / len(latencies_ms), 2)
