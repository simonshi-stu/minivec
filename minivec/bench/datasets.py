"""Synthetic data sets and brute-force ground truth for the benchmarks.

The generator :func:`make_clustered` produces the kind of data real embedding
models produce: a handful of dense clusters.  That structure is what makes
graph (HNSW) and inverted-file (IVF-PQ) indexes look good compared with a flat
scan, so it is the data set used by every benchmark in MiniVec.
"""

from __future__ import annotations

import numpy as np

from ..distance import pairwise
from ..topk import top_k_batch

__all__ = ["make_clustered", "ground_truth"]

#: Standard deviation of the noise added around every cluster centre.
CLUSTER_NOISE = 0.3


def _positive_int(name: str, value: object, minimum: int) -> int:
    """Validate an integer argument.

    Args:
        name: Argument name used in error messages.
        value: Value supplied by the caller.
        minimum: Smallest accepted value.

    Returns:
        The value as a plain ``int``.

    Raises:
        ValueError: If ``value`` is not an integer or is below ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def make_clustered(
    n: int, dim: int, n_clusters: int = 50, seed: int = 0
) -> np.ndarray:
    """Generate ``n`` clustered ``float32`` vectors of dimension ``dim``.

    Cluster centres are drawn from a standard normal distribution and every
    vector is a centre plus ``N(0, 0.3)`` noise.  Equal seeds produce identical
    arrays.

    Args:
        n: Number of vectors to generate; must be non-negative.
        dim: Dimensionality; must be positive.
        n_clusters: Number of cluster centres; must be positive.
        seed: Seed of the random generator.

    Returns:
        A contiguous ``float32`` array of shape ``(n, dim)``.

    Raises:
        ValueError: If any argument is invalid.
    """
    n = _positive_int("n", n, 0)
    dim = _positive_int("dim", dim, 1)
    n_clusters = _positive_int("n_clusters", n_clusters, 1)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    rng = np.random.default_rng(int(seed))
    centers = rng.standard_normal((n_clusters, dim))
    if n == 0:
        return np.empty((0, dim), dtype=np.float32)
    which = rng.integers(0, n_clusters, size=n)
    noise = rng.standard_normal((n, dim)) * CLUSTER_NOISE
    data = centers[which] + noise
    return np.ascontiguousarray(data, dtype=np.float32)


def ground_truth(
    base: np.ndarray, queries: np.ndarray, k: int, metric: str
) -> np.ndarray:
    """Compute the exact ``k`` nearest neighbours of every query by brute force.

    Args:
        base: Matrix of shape ``(n, dim)`` holding the indexed vectors.
        queries: Array of shape ``(m, dim)`` or ``(dim,)``.
        k: Number of neighbours per query.
        metric: Distance metric name, one of ``"l2"``, ``"ip"``, ``"cosine"``.

    Returns:
        An ``int64`` array of shape ``(m, k)`` holding row indices into
        ``base``, ordered by ascending distance.  Rows with fewer than ``k``
        candidates are padded with ``-1``.

    Raises:
        ValueError: If an argument is invalid or the dimensions do not match.
    """
    base_arr = np.asarray(base)
    if base_arr.ndim != 2:
        raise ValueError(f"base must be 2-D, got shape {base_arr.shape}")
    query_arr = np.asarray(queries)
    if query_arr.ndim == 1:
        query_arr = query_arr.reshape(1, -1)
    if query_arr.ndim != 2:
        raise ValueError(f"queries must be 1-D or 2-D, got shape {query_arr.shape}")
    if query_arr.shape[1] != base_arr.shape[1]:
        raise ValueError(
            f"queries have dimension {query_arr.shape[1]}, "
            f"base has dimension {base_arr.shape[1]}"
        )
    k = _positive_int("k", k, 0)
    dist = pairwise(query_arr, base_arr, metric)
    ids, _ = top_k_batch(dist, k)
    return np.asarray(ids, dtype=np.int64)
