"""Distance functions. Smaller is always closer."""
from __future__ import annotations

from typing import Callable

import numpy as np

MetricFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize along the last axis; zero vectors stay zero."""
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    safe = np.where(norm == 0, 1.0, norm)
    return (x / safe).astype(np.float32)


def l2_squared(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance from q (d,) to every row of X (n, d)."""
    diff = np.asarray(X, dtype=np.float32) - np.asarray(q, dtype=np.float32)
    return np.einsum("ij,ij->i", diff, diff)


def neg_inner_product(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Negative inner product, so that smaller is closer."""
    return -(np.asarray(X, dtype=np.float32) @ np.asarray(q, dtype=np.float32))


def cosine_distance(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """1 - cosine similarity; 1.0 whenever either side is a zero vector."""
    X = np.asarray(X, dtype=np.float32)
    q = np.asarray(q, dtype=np.float32)
    qn = float(np.linalg.norm(q))
    xn = np.linalg.norm(X, axis=1)
    denom = xn * qn
    ok = denom > 0
    sim = np.zeros(X.shape[0], dtype=np.float32)
    sim[ok] = (X[ok] @ q) / denom[ok]
    return (1.0 - sim).astype(np.float32)


_METRICS: dict[str, MetricFn] = {
    "l2": l2_squared,
    "ip": neg_inner_product,
    "cosine": cosine_distance,
}


def get_metric(name: str) -> MetricFn:
    """Return the single-query distance function for a metric name."""
    if name not in _METRICS:
        raise ValueError(f"unknown metric: {name!r}")
    return _METRICS[name]


def pairwise(Q: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray:
    """Distance matrix (m, n) between rows of Q and rows of X."""
    if metric not in _METRICS:
        raise ValueError(f"unknown metric: {metric!r}")
    Q = np.asarray(Q, dtype=np.float32)
    X = np.asarray(X, dtype=np.float32)
    if metric == "ip":
        return -(Q @ X.T)
    if metric == "l2":
        qq = np.einsum("ij,ij->i", Q, Q)[:, None]
        xx = np.einsum("ij,ij->i", X, X)[None, :]
        d = qq + xx - 2.0 * (Q @ X.T)
        return np.maximum(d, 0.0)
    qn = np.linalg.norm(Q, axis=1)[:, None]
    xn = np.linalg.norm(X, axis=1)[None, :]
    denom = qn * xn
    sim = np.divide(Q @ X.T, denom, out=np.zeros((Q.shape[0], X.shape[0]), dtype=np.float32), where=denom > 0)
    return (1.0 - sim).astype(np.float32)
