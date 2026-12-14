"""Quality and latency metrics used by the MiniVec benchmarks."""

from __future__ import annotations

import numpy as np

__all__ = ["recall_at_k", "latency_percentiles"]


def recall_at_k(pred: np.ndarray, truth: np.ndarray) -> float:
    """Compute the average recall@k of a set of predictions.

    For every row the size of the intersection between the predicted ids and
    the true ids is divided by ``k`` (the number of columns); the mean over all
    rows is returned.  The ``-1`` padding of short results is ignored, so two
    padded rows never count the padding as a hit.

    Args:
        pred: Array of shape ``(m, k)`` holding predicted ids.
        truth: Array of shape ``(m, k)`` holding the ground truth ids.

    Returns:
        The mean recall in ``[0, 1]``; ``0.0`` when there is nothing to score.

    Raises:
        ValueError: If the inputs are not 2-D or disagree on the number of rows.
    """
    pred_arr = np.asarray(pred)
    truth_arr = np.asarray(truth)
    if pred_arr.ndim != 2:
        raise ValueError(f"pred must be 2-D, got shape {pred_arr.shape}")
    if truth_arr.ndim != 2:
        raise ValueError(f"truth must be 2-D, got shape {truth_arr.shape}")
    if pred_arr.shape[0] != truth_arr.shape[0]:
        raise ValueError(
            f"pred has {pred_arr.shape[0]} rows but truth has {truth_arr.shape[0]}"
        )
    k = int(pred_arr.shape[1])
    rows = int(pred_arr.shape[0])
    if k == 0 or rows == 0:
        return 0.0
    total = 0
    for row in range(rows):
        predicted = {int(v) for v in np.asarray(pred_arr[row]).tolist() if v != -1}
        expected = {int(v) for v in np.asarray(truth_arr[row]).tolist() if v != -1}
        total += len(predicted & expected)
    return float(total) / float(rows * k)


def latency_percentiles(samples: list[float]) -> dict[str, float]:
    """Summarise a list of latencies with the p50, p95 and p99 percentiles.

    Args:
        samples: Latency samples **in seconds**.

    Returns:
        A dictionary ``{"p50": ..., "p95": ..., "p99": ...}`` in
        **milliseconds**.  An empty input yields zeros.

    Raises:
        ValueError: If a sample is not a finite number.
    """
    arr = np.asarray(list(samples), dtype=np.float64)
    if arr.size == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    if not np.all(np.isfinite(arr)):
        raise ValueError("latency samples must be finite")
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return {
        "p50": float(p50) * 1000.0,
        "p95": float(p95) * 1000.0,
        "p99": float(p99) * 1000.0,
    }
