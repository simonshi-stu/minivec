"""Exact brute-force index."""
from __future__ import annotations

import numpy as np

from ..distance import pairwise
from ..topk import top_k_batch
from .base import BaseIndex


class FlatIndex(BaseIndex):
    """Stores all vectors in one contiguous matrix and scans it on every query."""

    def __init__(self, dim: int, metric: str = "l2") -> None:
        super().__init__(dim, metric)
        self._vecs = np.empty((0, self.dim), dtype=np.float32)
        self._ids = np.empty(0, dtype=np.int64)
        self._n = 0
        self._row: dict[int, int] = {}

    def _grow(self, min_capacity: int) -> None:
        cap = self._vecs.shape[0]
        if min_capacity <= cap:
            return
        new_cap = max(min_capacity, cap * 2, 16)
        vecs = np.empty((new_cap, self.dim), dtype=np.float32)
        ids = np.empty(new_cap, dtype=np.int64)
        vecs[: self._n] = self._vecs[: self._n]
        ids[: self._n] = self._ids[: self._n]
        self._vecs, self._ids = vecs, ids

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors, ids = self._check_batch(vectors, ids)
        n = ids.shape[0]
        self._grow(self._n + n)
        self._vecs[self._n: self._n + n] = vectors
        self._ids[self._n: self._n + n] = ids
        for j, i in enumerate(ids.tolist()):
            self._row[i] = self._n + j
        self._n += n

    def remove(self, ids: np.ndarray) -> int:
        removed = 0
        for i in np.asarray(ids, dtype=np.int64).reshape(-1).tolist():
            row = self._row.pop(i, None)
            if row is None:
                continue
            last = self._n - 1
            if row != last:
                self._vecs[row] = self._vecs[last]
                moved = int(self._ids[last])
                self._ids[row] = moved
                self._row[moved] = row
            self._n -= 1
            removed += 1
        return removed

    def search(self, queries: np.ndarray, k: int, allowed: set[int] | None = None,
               **params: object) -> tuple[np.ndarray, np.ndarray]:
        queries = self._check_queries(queries)
        if k <= 0:
            raise ValueError("k must be positive")
        m = queries.shape[0]
        if allowed is None:
            rows = np.arange(self._n)
        else:
            rows = np.array(sorted(self._row[i] for i in allowed if i in self._row), dtype=np.int64)
        out_ids = np.full((m, k), -1, dtype=np.int64)
        out_d = np.full((m, k), np.inf, dtype=np.float32)
        if rows.shape[0] == 0:
            return out_ids, out_d
        dist = pairwise(queries, self._vecs[rows], self.metric)
        self._stats["distance_computations"] += m * rows.shape[0]
        idx, d = top_k_batch(dist, k)
        valid = idx >= 0
        out_ids[valid] = self._ids[rows[idx[valid]]]
        out_d[valid] = d[valid]
        return out_ids, out_d

    def get_vectors(self, ids: np.ndarray) -> np.ndarray:
        """Return stored vectors for the given ids."""
        return self._vecs[[self._row[int(i)] for i in ids]].copy()

    def __len__(self) -> int:
        return self._n

    def __contains__(self, id_: int) -> bool:
        return int(id_) in self._row

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "dim": np.array(self.dim),
            "metric": np.array(self.metric),
            "vectors": self._vecs[: self._n].copy(),
            "ids": self._ids[: self._n].copy(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "FlatIndex":
        idx = cls(int(state["dim"]), str(state["metric"]))
        if state["ids"].shape[0]:
            idx.add(state["vectors"], state["ids"])
        return idx
