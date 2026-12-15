"""k-means clustering (Lloyd's algorithm with k-means++ init)."""
from __future__ import annotations

import numpy as np

_CHUNK = 4096


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    xx = np.einsum("ij,ij->i", X, X)[:, None]
    cc = np.einsum("ij,ij->i", C, C)[None, :]
    return np.maximum(xx + cc - 2.0 * (X @ C.T), 0.0)


def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding; returns (k, d) centroids."""
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    centroids = np.empty((k, X.shape[1]), dtype=np.float32)
    centroids[0] = X[int(rng.integers(n))]
    closest = _sq_dists(X, centroids[:1])[:, 0].astype(np.float64)
    for i in range(1, k):
        total = float(closest.sum())
        if total <= 0:
            centroids[i] = X[int(rng.integers(n))]
        else:
            centroids[i] = X[int(rng.choice(n, p=closest / total))]
        closest = np.minimum(closest, _sq_dists(X, centroids[i: i + 1])[:, 0])
    return centroids


def _assign_with_dist(X: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    labels = np.empty(n, dtype=np.int64)
    best = np.empty(n, dtype=np.float32)
    for s in range(0, n, _CHUNK):
        d = _sq_dists(X[s: s + _CHUNK], centroids)
        labels[s: s + _CHUNK] = d.argmin(axis=1)
        best[s: s + _CHUNK] = d.min(axis=1)
    return labels, best


def assign(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid for every row of X, computed in chunks."""
    return _assign_with_dist(np.asarray(X, dtype=np.float32), np.asarray(centroids, dtype=np.float32))[0]


def kmeans(X: np.ndarray, k: int, n_iter: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Run Lloyd iterations; returns (centroids, assignment)."""
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    if k <= 0 or k > n:
        raise ValueError("k must satisfy 1 <= k <= n")
    rng = np.random.default_rng(seed)
    centroids = kmeans_pp_init(X, k, rng)
    labels, best = _assign_with_dist(X, centroids)
    for _ in range(n_iter):
        sums = np.zeros((k, X.shape[1]), dtype=np.float64)
        np.add.at(sums, labels, X)
        counts = np.bincount(labels, minlength=k)
        nonempty = counts > 0
        centroids[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
        err = best.copy()
        for c in np.flatnonzero(~nonempty):
            far = int(err.argmax())
            centroids[c] = X[far]
            err[far] = -1.0
        new_labels, best = _assign_with_dist(X, centroids)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
    counts = np.bincount(labels, minlength=k)
    if (counts == 0).any():  # final repair so that no cluster is returned empty
        err = best.copy()
        for c in np.flatnonzero(counts == 0):
            far = int(err.argmax())
            centroids[c] = X[far]
            err[far] = -1.0
        labels = assign(X, centroids)
    return centroids, labels
