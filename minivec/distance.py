"""Distance functions used across MiniVec.

Every function in this module follows MiniVec's global convention: a smaller
distance value means the vectors are closer together.  The inner product metric
is therefore returned negated.

Vectors are stored as ``np.float32`` inside MiniVec but all arithmetic here is
carried out in ``float64`` for accuracy and the results are returned as
``float64`` arrays.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = [
    "normalize",
    "l2_squared",
    "neg_inner_product",
    "cosine_distance",
    "pairwise",
    "get_metric",
]

#: Upper bound (in bytes) for one temporary block allocated inside
#: :func:`pairwise`.  Keeps peak memory usage bounded for large batches.
_BLOCK_BYTES = 32 * 1024 * 1024


def _as_matrix(X: np.ndarray) -> np.ndarray:
    """Convert ``X`` to a 2-D ``float64`` matrix of shape ``(n, d)``.

    A 1-D input is treated as a single row.

    Args:
        X: Array-like of shape ``(n, d)`` or ``(d,)``.

    Returns:
        A ``float64`` array with shape ``(n, d)``.

    Raises:
        ValueError: If the input has more than two dimensions.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"expected a 1-D or 2-D array, got shape {np.shape(X)}")
    return arr


def _as_query(q: np.ndarray) -> np.ndarray:
    """Convert ``q`` to a ``float64`` array of shape ``(d,)`` or ``(m, d)``.

    Args:
        q: Array-like query vector or batch of queries.

    Returns:
        A ``float64`` array with one or two dimensions.

    Raises:
        ValueError: If the input has more than two dimensions.
    """
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"expected a 1-D or 2-D query, got shape {np.shape(q)}")
    return arr


def _check_dims(q: np.ndarray, X: np.ndarray) -> None:
    """Validate that query and matrix share the same dimensionality.

    Args:
        q: Query array (1-D or 2-D).
        X: Matrix of shape ``(n, d)``.

    Raises:
        ValueError: If the last dimension of ``q`` differs from ``X``'s.
    """
    dq = q.shape[-1]
    dx = X.shape[-1]
    if dq != dx:
        raise ValueError(f"dimension mismatch: query has {dq}, matrix has {dx}")


def normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize an array along its last axis.

    Zero vectors are left untouched (they stay zero) so that no ``NaN`` values
    are ever produced.  The input array is not modified.

    Args:
        x: Array-like of shape ``(d,)`` or ``(n, d)``.

    Returns:
        A new array of the same shape and (floating) dtype as the input, or
        ``float32`` when the input is not floating point.
    """
    arr = np.asarray(x)
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32
    work = arr.astype(np.float64, copy=False)
    norms = np.linalg.norm(work, axis=-1, keepdims=True)
    out = np.zeros(work.shape, dtype=np.float64)
    np.divide(work, norms, out=out, where=norms > 0)
    return out.astype(dtype, copy=False)


def l2_squared(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute squared Euclidean distances from ``q`` to every row of ``X``.

    Args:
        q: Query array of shape ``(d,)`` (a ``(m, d)`` batch is also accepted).
        X: Matrix of shape ``(n, d)`` (a single ``(d,)`` vector is accepted).

    Returns:
        Array of shape ``(n,)`` with the squared L2 distances, or ``(m, n)``
        when ``q`` is a batch.

    Raises:
        ValueError: If the shapes cannot be broadcast against each other.
    """
    qa = _as_query(q)
    Xa = _as_matrix(X)
    _check_dims(qa, Xa)
    if qa.ndim == 1:
        diff = Xa - qa
        return np.einsum("ij,ij->i", diff, diff)
    diff = Xa[None, :, :] - qa[:, None, :]
    return np.einsum("mnd,mnd->mn", diff, diff)


def neg_inner_product(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute negated inner products between ``q`` and every row of ``X``.

    Args:
        q: Query array of shape ``(d,)`` (a ``(m, d)`` batch is also accepted).
        X: Matrix of shape ``(n, d)`` (a single ``(d,)`` vector is accepted).

    Returns:
        Array of shape ``(n,)`` holding ``-(X @ q)``, or ``(m, n)`` when ``q``
        is a batch.

    Raises:
        ValueError: If the shapes are incompatible.
    """
    qa = _as_query(q)
    Xa = _as_matrix(X)
    _check_dims(qa, Xa)
    if qa.ndim == 1:
        return -(Xa @ qa)
    return -(qa @ Xa.T)


def cosine_distance(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute ``1 - cosine similarity`` between ``q`` and every row of ``X``.

    When either side is a zero vector the similarity is undefined, so the
    distance is reported as ``1.0``.

    Args:
        q: Query array of shape ``(d,)`` (a ``(m, d)`` batch is also accepted).
        X: Matrix of shape ``(n, d)`` (a single ``(d,)`` vector is accepted).

    Returns:
        Array of shape ``(n,)`` of cosine distances, or ``(m, n)`` for a batch
        query.

    Raises:
        ValueError: If the shapes are incompatible.
    """
    qa = _as_query(q)
    Xa = _as_matrix(X)
    _check_dims(qa, Xa)
    x_norms = np.linalg.norm(Xa, axis=1)
    if qa.ndim == 1:
        q_norm = float(np.linalg.norm(qa))
        denom = x_norms * q_norm
        dots = Xa @ qa
        sim = np.zeros(dots.shape, dtype=np.float64)
        np.divide(dots, denom, out=sim, where=denom > 0)
        return 1.0 - sim
    q_norms = np.linalg.norm(qa, axis=1)
    denom = np.outer(q_norms, x_norms)
    dots = qa @ Xa.T
    sim = np.zeros(dots.shape, dtype=np.float64)
    np.divide(dots, denom, out=sim, where=denom > 0)
    return 1.0 - sim


def _pairwise_l2(Qa: np.ndarray, Xa: np.ndarray) -> np.ndarray:
    """Blocked, fully vectorized squared-L2 distance matrix.

    Args:
        Qa: ``float64`` matrix of shape ``(m, d)``.
        Xa: ``float64`` matrix of shape ``(n, d)``.

    Returns:
        ``float64`` matrix of shape ``(m, n)``.
    """
    m, d = Qa.shape
    n = Xa.shape[0]
    out = np.empty((m, n), dtype=np.float64)
    if m == 0 or n == 0 or d == 0:
        if m and n:
            out.fill(0.0)
        return out
    block = max(1, _BLOCK_BYTES // max(1, n * d * 8))
    for start in range(0, m, block):
        stop = min(start + block, m)
        diff = Qa[start:stop, None, :] - Xa[None, :, :]
        out[start:stop] = np.einsum("mnd,mnd->mn", diff, diff)
    return out


def _pairwise_cosine(Qa: np.ndarray, Xa: np.ndarray) -> np.ndarray:
    """Vectorized cosine distance matrix.

    Args:
        Qa: ``float64`` matrix of shape ``(m, d)``.
        Xa: ``float64`` matrix of shape ``(n, d)``.

    Returns:
        ``float64`` matrix of shape ``(m, n)``.
    """
    q_norms = np.linalg.norm(Qa, axis=1)
    x_norms = np.linalg.norm(Xa, axis=1)
    dots = Qa @ Xa.T
    denom = np.outer(q_norms, x_norms)
    sim = np.zeros(dots.shape, dtype=np.float64)
    np.divide(dots, denom, out=sim, where=denom > 0)
    return 1.0 - sim


def pairwise(Q: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray:
    """Compute the full distance matrix between two batches of vectors.

    The implementation is vectorized: there is no Python-level loop over the
    rows of ``Q`` (the L2 path blocks rows only to bound temporary memory).

    Args:
        Q: Query matrix of shape ``(m, d)`` (a ``(d,)`` vector is accepted and
            treated as ``m == 1``).
        X: Matrix of shape ``(n, d)``.
        metric: One of ``"l2"``, ``"ip"`` or ``"cosine"``.

    Returns:
        ``float64`` matrix of shape ``(m, n)`` with smaller values meaning
        closer vectors.

    Raises:
        ValueError: If the metric name is unknown or the dimensions differ.
    """
    if not isinstance(metric, str):
        raise ValueError(f"unknown metric: {metric!r}")
    Qa = _as_matrix(Q)
    Xa = _as_matrix(X)
    _check_dims(Qa, Xa)
    if metric == "l2":
        return _pairwise_l2(Qa, Xa)
    if metric == "ip":
        return -(Qa @ Xa.T)
    if metric == "cosine":
        return _pairwise_cosine(Qa, Xa)
    raise ValueError(f"unknown metric: {metric!r}")


def get_metric(name: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return the single-query distance function for a metric name.

    Args:
        name: Metric name, one of ``"l2"``, ``"ip"`` or ``"cosine"``.

    Returns:
        A callable ``(q, X) -> distances`` following the module conventions.

    Raises:
        ValueError: If ``name`` is not a supported metric name.
    """
    if not isinstance(name, str):
        raise ValueError(f"unknown metric: {name!r}")
    if name == "l2":
        return l2_squared
    if name == "ip":
        return neg_inner_product
    if name == "cosine":
        return cosine_distance
    raise ValueError(f"unknown metric: {name!r}")
