"""Benchmark metrics."""
from __future__ import annotations

import numpy as np


def recall_at_k(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean fraction of true neighbours recovered per row; -1 padding is ignored."""
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    k = truth.shape[1]
    if k == 0 or truth.shape[0] == 0:
        return 0.0
    hits = 0
    for p, t in zip(pred.tolist(), truth.tolist()):
        hits += len({x for x in p if x >= 0} & set(t))
    return hits / (truth.shape[0] * k)


def latency_percentiles(samples: list[float]) -> dict[str, float]:
    """p50 / p95 / p99 in milliseconds from samples given in seconds."""
    if not samples:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.asarray(samples, dtype=np.float64) * 1000.0
    return {f"p{p}": float(np.percentile(arr, p)) for p in (50, 95, 99)}
