"""k-means clustering used by the product quantiser and the IVF index.

Everything here is written from scratch on top of numpy:

* :func:`kmeans_pp_init` draws the initial centroids with the k-means++
  ``D^2`` sampling rule;
* :func:`assign` finds the nearest centroid of every point, computing the
  distance matrix in blocks so that a large data set never materialises a full
  ``(n, k)`` float64 matrix at once;
* :func:`kmeans` runs Lloyd iterations, repairs empty clusters by moving them
  onto the points with the largest error and returns the centroids together
  with the *nearest* assignment for those exact centroids.

All arithmetic is carried out in ``float64`` and the returned centroids are
``float64`` arrays: the objective value of the returned clustering never
increases when the iteration budget grows, and the returned labels are exactly
``assign(X, centroids)``.
"""

from __future__ import annotations

import numpy as np

from ..distance import l2_squared, pairwise

__all__ = ["kmeans_pp_init", "assign", "kmeans"]

#: Largest number of rows handled in a single block by :func:`assign`.
_MAX_BLOCK_ROWS = 4096

#: Soft upper bound (in bytes) for the temporary distance block of
#: :func:`assign`.
_BLOCK_BYTES = 32 * 1024 * 1024


def _int_arg(name: str, value: object, minimum: int) -> int:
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


def _as_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
    """Convert ``X`` to a 2-D ``float64`` matrix.

    Args:
        X: Array-like of shape ``(n, d)``.
        name: Name used in error messages.

    Returns:
        A contiguous ``float64`` array of shape ``(n, d)``.

    Raises:
        ValueError: If ``X`` is not a numeric 2-D array.
    """
    arr = np.asarray(X)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _make_rng(rng: np.random.Generator | int) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator` for ``rng``.

    Args:
        rng: Either an existing generator or an integer seed.

    Returns:
        A generator instance.

    Raises:
        ValueError: If ``rng`` is neither a generator nor an integer.
    """
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, bool):
        raise ValueError("rng must be a numpy Generator or an integer seed")
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if hasattr(rng, "random") and hasattr(rng, "integers"):
        return rng  # duck-typed generator (e.g. RandomState wrapper)
    raise ValueError(
        f"rng must be a numpy Generator or an integer seed, got {type(rng).__name__}"
    )


def kmeans_pp_init(
    X: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Pick ``k`` initial centroids with the k-means++ rule.

    The first centroid is drawn uniformly from the rows of ``X``; every
    following centroid is sampled from the remaining points with probability
    proportional to the squared distance to the closest already chosen
    centroid.

    Args:
        X: Data matrix of shape ``(n, d)``.
        k: Number of centroids, ``1 <= k <= n``.
        rng: Random generator (an integer seed is accepted as well).

    Returns:
        Array of shape ``(k, d)`` holding the chosen centroids in ``float64``.

    Raises:
        ValueError: If ``X`` is not 2-D, ``k`` is not a positive integer or
            ``k`` exceeds the number of rows of ``X``.
    """
    Xa = _as_matrix(X, "X")
    n, d = (int(Xa.shape[0]), int(Xa.shape[1]))
    k = _int_arg("k", k, 1)
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed the number of points ({n})")
    gen = _make_rng(rng)

    centroids = np.empty((k, d), dtype=np.float64)
    first = int(gen.integers(n))
    centroids[0] = Xa[first]
    if k == 1:
        return centroids

    closest = np.asarray(l2_squared(centroids[0], Xa), dtype=np.float64)
    for i in range(1, k):
        total = float(closest.sum())
        if not np.isfinite(total) or total <= 0.0:
            # Every point coincides with a chosen centroid: fall back to a
            # uniform draw so that the loop always terminates.
            index = int(gen.integers(n))
        else:
            probabilities = closest / total
            cumulative = np.cumsum(probabilities)
            draw = float(gen.random()) * float(cumulative[-1])
            index = int(np.searchsorted(cumulative, draw, side="right"))
            if index >= n:
                index = n - 1
        centroids[i] = Xa[index]
        new_closest = np.asarray(l2_squared(centroids[i], Xa), dtype=np.float64)
        np.minimum(closest, new_closest, out=closest)
    return centroids


def assign(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assign every row of ``X`` to its nearest centroid.

    The distance matrix is computed in blocks of at most 4096 rows so a large
    data set never allocates the whole ``(n, k)`` matrix at once.

    Args:
        X: Data matrix of shape ``(n, d)``.
        centroids: Centroid matrix of shape ``(k, d)``.

    Returns:
        Array of shape ``(n,)`` with ``int64`` centroid indices.

    Raises:
        ValueError: If the inputs are not 2-D, the dimensions disagree or no
            centroid was given.
    """
    Xa = _as_matrix(X, "X")
    Ca = _as_matrix(centroids, "centroids")
    if Xa.shape[1] != Ca.shape[1]:
        raise ValueError(
            f"dimension mismatch: X has {Xa.shape[1]}, centroids have {Ca.shape[1]}"
        )
    if Ca.shape[0] == 0:
        raise ValueError("centroids must not be empty")
    n = int(Xa.shape[0])
    out = np.empty(n, dtype=np.int64)
    if n == 0:
        return out
    k = int(Ca.shape[0])
    d = int(Ca.shape[1])
    block = max(1, _BLOCK_BYTES // max(1, k * d * 8))
    block = min(_MAX_BLOCK_ROWS, block)
    for start in range(0, n, block):
        stop = min(start + block, n)
        dists = pairwise(Xa[start:stop], Ca, "l2")
        out[start:stop] = np.argmin(dists, axis=1)
    return out


def _mean_update(Xa: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Compute the new centroids for the given assignment.

    Empty clusters keep their previous slot but are moved onto the points with
    the largest error, which is the standard repair and keeps the k-means
    objective monotone.

    Args:
        Xa: ``float64`` data matrix of shape ``(n, d)``.
        labels: Current assignment of shape ``(n,)``.
        k: Number of clusters.

    Returns:
        New centroid matrix of shape ``(k, d)``.
    """
    n, d = (int(Xa.shape[0]), int(Xa.shape[1]))
    counts = np.bincount(labels, minlength=k)
    sums = np.empty((k, d), dtype=np.float64)
    for column in range(d):
        sums[:, column] = np.bincount(labels, weights=Xa[:, column], minlength=k)
    centroids = np.zeros((k, d), dtype=np.float64)
    nonempty = counts > 0
    centroids[nonempty] = sums[nonempty] / counts[nonempty, None]

    empty = np.nonzero(~nonempty)[0]
    if empty.size:
        diff = Xa - centroids[labels]
        errors = np.einsum("ij,ij->i", diff, diff)
        order = np.argsort(-errors, kind="stable")
        chosen = order[: min(int(empty.size), n)]
        centroids[empty[: chosen.size]] = Xa[chosen]
    return centroids


def kmeans(
    X: np.ndarray,
    k: int,
    n_iter: int = 20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Lloyd's algorithm on ``X``.

    The initial centroids come from :func:`kmeans_pp_init`; every iteration
    assigns the points, recomputes the means and repairs empty clusters by
    moving them onto the points with the largest error.  The returned labels
    are always the nearest assignment for the returned centroids.

    Args:
        X: Data matrix of shape ``(n, d)``.
        k: Number of clusters, ``1 <= k <= n``.
        n_iter: Maximum number of Lloyd iterations (``0`` returns the
            initialisation only).
        seed: Seed of the random number generator.

    Returns:
        A tuple ``(centroids, labels)`` with ``centroids`` of shape ``(k, d)``
        (``float64``) and ``labels`` of shape ``(n,)`` (``int64``).

    Raises:
        ValueError: If ``X`` is not 2-D, ``k`` / ``n_iter`` are invalid or
            ``k`` exceeds the number of points.
    """
    Xa = _as_matrix(X, "X")
    n = int(Xa.shape[0])
    k = _int_arg("k", k, 1)
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed the number of points ({n})")
    n_iter = _int_arg("n_iter", n_iter, 0)
    seed = _int_arg("seed", seed, 0)
    rng = np.random.default_rng(seed)

    centroids = kmeans_pp_init(Xa, k, rng)
    labels = assign(Xa, centroids)
    for _ in range(n_iter):
        new_centroids = _mean_update(Xa, labels, k)
        new_labels = assign(Xa, new_centroids)
        converged = bool(np.array_equal(new_centroids, centroids))
        centroids = new_centroids
        labels = new_labels
        if converged:
            break
    return centroids, labels
