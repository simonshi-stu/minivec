"""Synthetic datasets and exact ground truth."""
from __future__ import annotations

import numpy as np

from ..distance import pairwise
from ..topk import top_k_batch


def make_clustered(n: int, dim: int, n_clusters: int = 50, seed: int = 0) -> np.ndarray:
    """Gaussian blobs: centres ~ N(0, 1), points = centre + N(0, 0.3)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim))
    labels = rng.integers(0, n_clusters, size=n)
    return (centres[labels] + 0.3 * rng.standard_normal((n, dim))).astype(np.float32)


def ground_truth(base: np.ndarray, queries: np.ndarray, k: int, metric: str) -> np.ndarray:
    """Row indices of the exact k nearest base vectors for every query."""
    out = np.empty((queries.shape[0], min(k, base.shape[0])), dtype=np.int64)
    for s in range(0, queries.shape[0], 256):
        idx, _ = top_k_batch(pairwise(queries[s: s + 256], base, metric), out.shape[1])
        out[s: s + 256] = idx
    return out
