"""Product quantization."""
from __future__ import annotations

import numpy as np

from .kmeans import assign, kmeans


class ProductQuantizer:
    """Splits vectors into m sub-vectors and quantizes each with its own codebook."""

    def __init__(self, dim: int, m: int, nbits: int = 8) -> None:
        if dim <= 0 or m <= 0 or dim % m != 0:
            raise ValueError("dim must be a positive multiple of m")
        if not 1 <= nbits <= 8:
            raise ValueError("nbits must be in [1, 8]")
        self.dim, self.m, self.nbits = int(dim), int(m), int(nbits)
        self.ksub = 2 ** self.nbits
        self.dsub = self.dim // self.m
        self.codebooks: np.ndarray | None = None

    @property
    def is_trained(self) -> bool:
        """Whether codebooks exist."""
        return self.codebooks is not None

    def _require(self) -> np.ndarray:
        if self.codebooks is None:
            raise RuntimeError("product quantizer is not trained")
        return self.codebooks

    def _split(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim})")
        return X.reshape(X.shape[0], self.m, self.dsub)

    def train(self, X: np.ndarray, n_iter: int = 20, seed: int = 0) -> None:
        """Fit one codebook per sub-space."""
        parts = self._split(X)
        if parts.shape[0] < self.ksub:
            raise ValueError("not enough training vectors")
        books = np.empty((self.m, self.ksub, self.dsub), dtype=np.float32)
        for i in range(self.m):
            books[i], _ = kmeans(parts[:, i, :], self.ksub, n_iter=n_iter, seed=seed + i)
        self.codebooks = books

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Return (n, m) uint8 codes."""
        books = self._require()
        parts = self._split(X)
        codes = np.empty((parts.shape[0], self.m), dtype=np.uint8)
        for i in range(self.m):
            codes[:, i] = assign(parts[:, i, :], books[i])
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Reconstruct approximate vectors from codes."""
        books = self._require()
        codes = np.asarray(codes)
        out = books[np.arange(self.m)[None, :], codes.astype(np.int64)]
        return out.reshape(codes.shape[0], self.dim)

    def adc_table(self, q: np.ndarray) -> np.ndarray:
        """(m, ksub) table of squared L2 distances from each query sub-vector to each centroid."""
        books = self._require()
        qs = np.asarray(q, dtype=np.float32).reshape(self.m, 1, self.dsub)
        diff = books - qs
        return np.einsum("ijk,ijk->ij", diff, diff)

    def adc_distances(self, table: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Approximate distances for a batch of codes using a lookup table."""
        codes = np.asarray(codes).astype(np.int64)
        return table[np.arange(self.m)[None, :], codes].sum(axis=1)
