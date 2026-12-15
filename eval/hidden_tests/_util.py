"""Helpers shared by the hidden tests. Deliberately independent of the code under test."""
from __future__ import annotations

import numpy as np


def clustered(n: int, dim: int, n_clusters: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim))
    labels = rng.integers(0, n_clusters, size=n)
    return (centres[labels] + 0.3 * rng.standard_normal((n, dim))).astype(np.float32)


def dist_matrix(Q: np.ndarray, X: np.ndarray, metric: str = "l2") -> np.ndarray:
    Q = Q.astype(np.float64)
    X = X.astype(np.float64)
    if metric == "l2":
        return ((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    if metric == "ip":
        return -(Q @ X.T)
    qn = np.linalg.norm(Q, axis=1)[:, None]
    xn = np.linalg.norm(X, axis=1)[None, :]
    denom = qn * xn
    sim = np.divide(Q @ X.T, denom, out=np.zeros_like(denom), where=denom > 0)
    return 1.0 - sim


def brute(Q: np.ndarray, X: np.ndarray, k: int, metric: str = "l2") -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k row indices and distances."""
    d = dist_matrix(Q, X, metric)
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(d, idx, axis=1)


def recall(pred: np.ndarray, truth: np.ndarray) -> float:
    hits = 0
    for p, t in zip(np.asarray(pred).tolist(), np.asarray(truth).tolist()):
        hits += len(set(p) & set(t))
    return hits / truth.size
