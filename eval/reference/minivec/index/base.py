"""Abstract index interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..distance import get_metric


class BaseIndex(ABC):
    """An index maps int64 ids to vectors and answers nearest-neighbour queries."""

    def __init__(self, dim: int, metric: str = "l2") -> None:
        if not isinstance(dim, (int, np.integer)) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        self._metric_fn = get_metric(metric)
        self.dim = int(dim)
        self.metric = metric
        self._stats: dict[str, int] = {"distance_computations": 0}

    def _check_batch(self, vectors: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (n, {self.dim})")
        if vectors.shape[0] != ids.shape[0]:
            raise ValueError("vectors and ids length mismatch")
        if len(set(ids.tolist())) != ids.shape[0]:
            raise ValueError("duplicate ids in batch")
        for i in ids.tolist():
            if i in self:
                raise ValueError(f"id already exists: {i}")
        return vectors, ids

    def _check_queries(self, queries: np.ndarray) -> np.ndarray:
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (m, {self.dim})")
        return queries

    @abstractmethod
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """Add a batch of vectors."""

    @abstractmethod
    def remove(self, ids: np.ndarray) -> int:
        """Remove ids; returns how many were actually removed."""

    @abstractmethod
    def search(self, queries: np.ndarray, k: int, allowed: set[int] | None = None,
               **params: object) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, dists), each (m, k), rows ascending by distance."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of live vectors."""

    @abstractmethod
    def __contains__(self, id_: int) -> bool:
        """Whether a live vector with this id exists."""

    @abstractmethod
    def state_dict(self) -> dict[str, np.ndarray]:
        """Export the full state as named arrays."""

    @classmethod
    @abstractmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "BaseIndex":
        """Rebuild an index from state_dict output."""

    @property
    def stats(self) -> dict[str, int]:
        """Counters since the last reset."""
        return dict(self._stats)

    def reset_stats(self) -> None:
        """Zero all counters."""
        self._stats = {"distance_computations": 0}
