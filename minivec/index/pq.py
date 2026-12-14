"""Product quantisation (PQ).

A ``dim``-dimensional vector is split into ``m`` contiguous sub-vectors of
width ``dim // m``.  Every sub-vector is replaced by the index of its nearest
centroid in a per-segment codebook of ``2 ** nbits`` entries, so a vector is
stored in ``m`` bytes.

Distances between a query and a batch of codes are computed with the
asymmetric distance table (ADC) returned by :meth:`ProductQuantizer.adc_table`:
the table holds the squared L2 distance between every sub-vector of the query
and every centroid of the matching codebook, and
:meth:`ProductQuantizer.adc_distances` turns a batch of codes into distances
with a single fancy-indexing operation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..distance import l2_squared, pairwise
from .kmeans import kmeans

__all__ = ["ProductQuantizer"]

#: Largest number of rows encoded in one block.
_MAX_BLOCK_ROWS = 4096

#: Soft upper bound (in bytes) for a temporary distance block while encoding.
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


def _as_vectors(X: np.ndarray, dim: int, name: str = "X") -> np.ndarray:
    """Convert ``X`` to a 2-D ``float32`` matrix with ``dim`` columns.

    Args:
        X: Array-like of shape ``(n, dim)`` (a ``(dim,)`` vector is accepted
            and treated as a single row).
        dim: Expected dimensionality.
        name: Name used in error messages.

    Returns:
        A contiguous ``float32`` array of shape ``(n, dim)``.

    Raises:
        ValueError: If ``X`` is not numeric, not 1-D/2-D or has the wrong
        dimensionality.
    """
    arr = np.asarray(X)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.ndim == 1:
        if arr.shape[0] != dim:
            raise ValueError(
                f"expected {name} with dimension {dim}, got {arr.shape[0]}"
            )
        arr = arr.reshape(1, dim)
    if arr.ndim != 2:
        raise ValueError(f"{name} must have shape (n, {dim}), got {arr.shape}")
    if arr.shape[1] != dim:
        raise ValueError(
            f"expected {name} with dimension {dim}, got {arr.shape[1]}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


class ProductQuantizer:
    """Product quantiser with ``m`` sub-quantisers of ``2 ** nbits`` centroids.

    Args:
        dim: Dimensionality of the vectors to encode; must be divisible by
            ``m``.
        m: Number of sub-quantisers (bytes per encoded vector).
        nbits: Number of bits per sub-quantiser, ``1 <= nbits <= 8``.

    Raises:
        ValueError: If any argument is invalid, ``dim`` is not divisible by
            ``m`` or ``nbits`` exceeds 8.
    """

    def __init__(self, dim: int, m: int, nbits: int = 8) -> None:
        """Create an untrained product quantiser (see the class docstring)."""
        dim = _int_arg("dim", dim, 1)
        m = _int_arg("m", m, 1)
        nbits = _int_arg("nbits", nbits, 1)
        if nbits > 8:
            raise ValueError(f"nbits must be <= 8, got {nbits}")
        if dim % m != 0:
            raise ValueError(f"dim ({dim}) must be divisible by m ({m})")
        self.dim: int = dim
        self.m: int = m
        self.nbits: int = nbits
        self.ksub: int = 1 << nbits
        self.dsub: int = dim // m
        self._codebooks: np.ndarray | None = None

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"ProductQuantizer(dim={self.dim}, m={self.m}, nbits={self.nbits}, "
            f"trained={self.is_trained})"
        )

    @property
    def is_trained(self) -> bool:
        """Whether the codebooks have been trained."""
        return self._codebooks is not None

    @property
    def codebooks(self) -> np.ndarray:
        """Return the codebooks of shape ``(m, 2 ** nbits, dim // m)``.

        Raises:
            RuntimeError: If the quantiser is not trained yet.
        """
        if self._codebooks is None:
            raise RuntimeError("product quantizer is not trained")
        return self._codebooks

    def memory_bytes(self) -> dict[str, int]:
        """Return the number of bytes used by the codebooks.

        Returns:
            A dictionary with the key ``"codebooks"``.
        """
        size = int(self._codebooks.nbytes) if self._codebooks is not None else 0
        return {"codebooks": size}

    def _require_trained(self) -> np.ndarray:
        """Return the codebooks, raising when the quantiser is untrained.

        Returns:
            The codebook array of shape ``(m, ksub, dsub)``.

        Raises:
            RuntimeError: If the quantiser has not been trained.
        """
        if self._codebooks is None:
            raise RuntimeError("product quantizer is not trained")
        return self._codebooks

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def train(self, X: np.ndarray, n_iter: int = 20, seed: int = 0) -> None:
        """Train one k-means codebook per sub-vector.

        Args:
            X: Training matrix of shape ``(n, dim)``.
            n_iter: Number of Lloyd iterations per sub-quantiser.
            seed: Base seed; sub-quantiser ``i`` uses ``seed + i`` so the
                result is fully reproducible.

        Raises:
            ValueError: If ``X`` has the wrong shape or holds fewer rows than
                there are centroids per sub-quantiser.
        """
        Xa = _as_vectors(X, self.dim, "X")
        n_iter = _int_arg("n_iter", n_iter, 0)
        seed = _int_arg("seed", seed, 0)
        n = int(Xa.shape[0])
        if n < self.ksub:
            raise ValueError(
                f"product quantizer needs at least {self.ksub} training vectors, "
                f"got {n}"
            )
        codebooks = np.empty((self.m, self.ksub, self.dsub), dtype=np.float32)
        for i in range(self.m):
            start = i * self.dsub
            sub = Xa[:, start : start + self.dsub]
            centroids, _ = kmeans(sub, self.ksub, n_iter=n_iter, seed=seed + i)
            codebooks[i] = np.asarray(centroids, dtype=np.float32)
        self._codebooks = codebooks

    # ------------------------------------------------------------------
    # encoding / decoding
    # ------------------------------------------------------------------
    def encode(self, X: np.ndarray) -> np.ndarray:
        """Quantise a batch of vectors.

        Args:
            X: Matrix of shape ``(n, dim)`` (or a single ``(dim,)`` vector).

        Returns:
            Array of shape ``(n, m)`` with ``uint8`` codes.

        Raises:
            RuntimeError: If the quantiser is not trained.
            ValueError: If ``X`` has the wrong shape.
        """
        codebooks = self._require_trained()
        Xa = _as_vectors(X, self.dim, "X")
        n = int(Xa.shape[0])
        codes = np.empty((n, self.m), dtype=np.uint8)
        if n == 0:
            return codes
        block = max(1, min(_MAX_BLOCK_ROWS, _BLOCK_BYTES // max(1, self.ksub * self.dsub * 8)))
        for i in range(self.m):
            start = i * self.dsub
            book = codebooks[i]
            for lo in range(0, n, block):
                hi = min(lo + block, n)
                dists = pairwise(Xa[lo:hi, start : start + self.dsub], book, "l2")
                codes[lo:hi, i] = np.argmin(dists, axis=1).astype(np.uint8)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Reconstruct approximate vectors from codes.

        Args:
            codes: Array of shape ``(n, m)`` with integer codes.

        Returns:
            Array of shape ``(n, dim)`` with ``float32`` reconstructions.

        Raises:
            RuntimeError: If the quantiser is not trained.
            ValueError: If the codes have the wrong shape or hold values
                outside ``[0, 2 ** nbits)``.
        """
        codebooks = self._require_trained()
        arr = np.asarray(codes)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.m:
            raise ValueError(
                f"codes must have shape (n, {self.m}), got {arr.shape}"
            )
        if arr.size and not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"codes must be integers, got dtype {arr.dtype}")
        if arr.size:
            if int(arr.min()) < 0 or int(arr.max()) >= self.ksub:
                raise ValueError(
                    f"codes must be in the range [0, {self.ksub})"
                )
        idx = arr.astype(np.int64, copy=False)
        n = int(idx.shape[0])
        out = np.empty((n, self.dim), dtype=np.float32)
        for i in range(self.m):
            start = i * self.dsub
            out[:, start : start + self.dsub] = codebooks[i][idx[:, i]]
        return out

    # ------------------------------------------------------------------
    # asymmetric distances
    # ------------------------------------------------------------------
    def adc_table(self, q: np.ndarray) -> np.ndarray:
        """Build the asymmetric distance lookup table for a query.

        Args:
            q: Query vector of shape ``(dim,)``.

        Returns:
            Array of shape ``(m, 2 ** nbits)`` where entry ``(i, j)`` is the
            squared L2 distance between the i-th sub-vector of ``q`` and the
            j-th centroid of the i-th codebook.

        Raises:
            RuntimeError: If the quantiser is not trained.
            ValueError: If ``q`` has the wrong shape.
        """
        codebooks = self._require_trained()
        arr = np.asarray(q)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(f"expected a query of dimension {self.dim}, got {arr.shape}")
        query = np.asarray(arr, dtype=np.float64)
        table = np.empty((self.m, self.ksub), dtype=np.float64)
        for i in range(self.m):
            start = i * self.dsub
            sub_q = query[start : start + self.dsub]
            table[i] = np.asarray(
                l2_squared(sub_q, codebooks[i]), dtype=np.float64
            )
        return table

    def adc_distances(self, table: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Compute approximate distances for a batch of codes.

        Args:
            table: Lookup table of shape ``(m, 2 ** nbits)`` as returned by
                :meth:`adc_table`.
            codes: Array of shape ``(n, m)`` with integer codes.

        Returns:
            Array of shape ``(n,)`` holding ``table[i, codes[i, j]]`` summed
            over the sub-quantiser index ``j``.

        Raises:
            ValueError: If the table or codes have an invalid shape or the
                codes fall outside ``[0, 2 ** nbits)``.
        """
        tab = np.asarray(table)
        if tab.ndim != 2 or tab.shape[0] != self.m or tab.shape[1] != self.ksub:
            raise ValueError(
                f"table must have shape ({self.m}, {self.ksub}), got {tab.shape}"
            )
        arr = np.asarray(codes)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.m:
            raise ValueError(
                f"codes must have shape (n, {self.m}), got {arr.shape}"
            )
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"codes must be integers, got dtype {arr.dtype}")
        if int(arr.min()) < 0 or int(arr.max()) >= self.ksub:
            raise ValueError(f"codes must be in the range [0, {self.ksub})")
        idx = arr.astype(np.int64, copy=False)
        rows = np.arange(self.m, dtype=np.int64)[None, :]
        picked = tab[rows, idx]
        return picked.sum(axis=1, dtype=np.float64)

    # ------------------------------------------------------------------
    # serialization helpers (used by the IVF-PQ index)
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, np.ndarray]:
        """Export the codebooks as a name -> numpy array mapping.

        Returns:
            A dictionary with the scalar configuration and ``"codebooks"``.

        Raises:
            RuntimeError: If the quantiser is not trained.
        """
        codebooks = self._require_trained()
        return {
            "dim": np.array(self.dim, dtype=np.int64),
            "m": np.array(self.m, dtype=np.int64),
            "nbits": np.array(self.nbits, dtype=np.int64),
            "codebooks": codebooks.copy(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "ProductQuantizer":
        """Rebuild a trained quantiser from :meth:`state_dict` output.

        Args:
            state: State dictionary produced by :meth:`state_dict`.

        Returns:
            The restored :class:`ProductQuantizer`.

        Raises:
            ValueError: If required keys are missing or inconsistent.
        """
        dim = int(np.asarray(state["dim"]).reshape(-1)[0])
        m = int(np.asarray(state["m"]).reshape(-1)[0])
        nbits = int(np.asarray(state["nbits"]).reshape(-1)[0])
        pq = cls(dim, m, nbits)
        codebooks = np.asarray(state["codebooks"], dtype=np.float32)
        expected = (pq.m, pq.ksub, pq.dsub)
        if codebooks.shape != expected:
            raise ValueError(
                f"codebooks must have shape {expected}, got {codebooks.shape}"
            )
        pq._codebooks = np.ascontiguousarray(codebooks)
        return pq
