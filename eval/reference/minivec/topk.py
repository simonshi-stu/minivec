"""Top-k selection."""
from __future__ import annotations

import numpy as np


def top_k(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and values of the k smallest entries, ascending, ties by lower index."""
    dist = np.asarray(dist)
    n = dist.shape[0]
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=dist.dtype)
    if k >= n:
        idx = np.arange(n)
    else:
        kth = dist[np.argpartition(dist, k - 1)[k - 1]]
        less = np.flatnonzero(dist < kth)
        eq = np.flatnonzero(dist == kth)[: k - less.shape[0]]
        idx = np.concatenate([less, eq])
    order = np.lexsort((idx, dist[idx]))
    idx = idx[order].astype(np.int64)
    return idx, dist[idx]


def top_k_batch(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k; pads with -1 / inf when a row has fewer than k entries."""
    dist = np.asarray(dist)
    m = dist.shape[0]
    ids = np.full((m, k), -1, dtype=np.int64)
    out = np.full((m, k), np.inf, dtype=np.float32)
    for i in range(m):
        idx, d = top_k(dist[i], k)
        ids[i, : idx.shape[0]] = idx
        out[i, : idx.shape[0]] = d
    return ids, out
