"""Latency and VRAM utilities."""
from __future__ import annotations

import statistics
from typing import Any


def summarize_numeric(values: list[float]) -> dict[str, float]:
    if not values:
        return {'mean': 0.0, 'p50': 0.0, 'p95': 0.0}
    xs = sorted(float(v) for v in values)
    def percentile(p: float) -> float:
        if len(xs) == 1:
            return xs[0]
        idx = int(round((p / 100) * (len(xs) - 1)))
        return xs[max(0, min(idx, len(xs) - 1))]
    return {'mean': float(statistics.mean(xs)), 'p50': percentile(50), 'p95': percentile(95)}


def overhead(current: float, baseline: float) -> float:
    if baseline == 0:
        return 0.0
    return (current - baseline) / baseline
