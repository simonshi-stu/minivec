"""Top-k selection helpers.

Both functions follow MiniVec's global conventions: distances are sorted in
ascending order, ties are broken by the smaller index, and missing results are
padded with ``-1`` (ids) and ``np.inf`` (distances).
"""

from __future__ import annotations

import numpy as np

__all__ = ["top_k", "top_k_batch"]


def _check_k(k: int) -> int:
    """Validate and normalize a ``k`` argument.

    Args:
        k: Requested number of neighbours.

    Returns:
        ``k`` as a plain ``int``.

    Raises:
        ValueError: If ``k`` is not a non-negative integer.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {k!r}")
    k = int(k)
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    return k


def top_k(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Select the ``k`` smallest distances from a 1-D array.

    ``np.argpartition`` is used to find the cut-off value in linear time; only
    the selected ``k`` elements are sorted.  Ties are broken by smaller index.

    Args:
        dist: 1-D array of distances.
        k: Number of entries to keep.  If ``k`` exceeds the length of ``dist``
            every entry is returned.

    Returns:
        A tuple ``(indices, values)`` where both arrays have the same length
        ``min(k, len(dist))`` and are ordered by ascending distance (then by
        ascending index).

    Raises:
        ValueError: If ``dist`` is not 1-D or ``k`` is not a non-negative
            integer.
    """
    d = np.asarray(dist)
    if d.ndim != 1:
        raise ValueError(f"top_k expects a 1-D array, got shape {d.shape}")
    k = _check_k(k)
    n = int(d.shape[0])
    if k == 0 or n == 0:
        return np.empty(0, dtype=np.int64), d[np.empty(0, dtype=np.int64)]
    if k >= n:
        sel = np.arange(n, dtype=np.int64)
    else:
        part = np.argpartition(d, k - 1)
        kth = d[part[k - 1]]
        less = np.nonzero(d < kth)[0]
        need = k - int(less.size)
        sel = None
        if need == 0:
            sel = less
        elif need > 0:
            equal = np.nonzero(d == kth)[0]
            if equal.size >= need:
                sel = np.concatenate([less, equal[:need]])
        if sel is None or sel.shape[0] != k:
            # Degenerate case (e.g. NaNs): fall back to the partition output.
            sel = part[:k]
        sel = np.asarray(sel, dtype=np.int64)
    order = np.lexsort((sel, d[sel]))
    sel = sel[order]
    return sel, d[sel]


def top_k_batch(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k selection over a 2-D distance matrix.

    Args:
        dist: 2-D array of shape ``(m, n)``.
        k: Number of entries to keep per row.

    Returns:
        A tuple ``(indices, values)`` of two ``(m, k)`` arrays.  Rows with
        fewer than ``k`` candidates are padded with ``-1`` and ``np.inf``.

    Raises:
        ValueError: If ``dist`` is not 2-D or ``k`` is not a non-negative
            integer.
    """
    d = np.asarray(dist)
    if d.ndim != 2:
        raise ValueError(f"top_k_batch expects a 2-D array, got shape {d.shape}")
    k = _check_k(k)
    m, n = int(d.shape[0]), int(d.shape[1])
    out_dtype = d.dtype if np.issubdtype(d.dtype, np.floating) else np.float64
    ids = np.full((m, k), -1, dtype=np.int64)
    vals = np.full((m, k), np.inf, dtype=out_dtype)
    if k == 0 or n == 0:
        return ids, vals
    for row in range(m):
        idx, val = top_k(d[row], k)
        take = int(idx.shape[0])
        if take:
            ids[row, :take] = idx
            vals[row, :take] = val
    return ids, vals
