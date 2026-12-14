"""Brute-force (flat) index.

All vectors live in one contiguous ``float32`` matrix that grows geometrically
so repeated ``add`` calls never copy the whole dataset.  Removals swap the
deleted row with the last row and shrink the live region, keeping the matrix
compact.  This index is exact and serves as the ground truth for the other
indexes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..distance import pairwise
from ..topk import top_k_batch
from .base import BaseIndex

__all__ = ["FlatIndex"]

#: Minimum capacity allocated on the first growth.
_MIN_CAPACITY = 8


class FlatIndex(BaseIndex):
    """Exhaustive nearest-neighbour index backed by one dense matrix.

    Args:
        dim: Vector dimensionality.
        metric: Distance metric (``"l2"``, ``"ip"`` or ``"cosine"``).

    Raises:
        ValueError: If ``dim`` is not positive or ``metric`` is unknown.
    """

    def __init__(self, dim: int, metric: str = "l2") -> None:
        """Create an empty flat index (see the class docstring)."""
        super().__init__(dim, metric)
        self._capacity: int = 0
        self._size: int = 0
        self._vectors: np.ndarray = np.empty((0, self.dim), dtype=np.float32)
        self._ids: np.ndarray = np.empty(0, dtype=np.int64)
        self._id_to_row: dict[int, int] = {}

    # ------------------------------------------------------------------
    # capacity management
    # ------------------------------------------------------------------
    def _grow(self, min_capacity: int) -> None:
        """Ensure the backing matrix can hold at least ``min_capacity`` rows.

        Capacity doubles on each growth (with a small minimum) so that a long
        sequence of single-vector inserts stays amortized O(1).

        Args:
            min_capacity: Smallest acceptable number of rows.
        """
        min_capacity = int(min_capacity)
        if min_capacity <= self._capacity:
            return
        new_capacity = max(_MIN_CAPACITY, self._capacity * 2)
        while new_capacity < min_capacity:
            new_capacity *= 2
        vectors = np.empty((new_capacity, self.dim), dtype=np.float32)
        ids = np.empty(new_capacity, dtype=np.int64)
        if self._size:
            vectors[: self._size] = self._vectors[: self._size]
            ids[: self._size] = self._ids[: self._size]
        self._vectors = vectors
        self._ids = ids
        self._capacity = new_capacity

    # ------------------------------------------------------------------
    # mutation
    # ------------------------------------------------------------------
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """Append a batch of vectors to the index.

        The batch is atomic: if any id already exists (or is duplicated inside
        the batch) a ``ValueError`` is raised and nothing is inserted.

        Args:
            vectors: Array of shape ``(n, dim)``.
            ids: Array of shape ``(n,)`` with unique integer ids.

        Raises:
            ValueError: If shapes are invalid or an id already exists.
        """
        vec, id_arr = self._check_add_inputs(vectors, ids)
        n = int(vec.shape[0])
        if n == 0:
            return
        seen: set[int] = set()
        for raw in id_arr.tolist():
            id_ = int(raw)
            if id_ in self._id_to_row or id_ in seen:
                raise ValueError(f"duplicate id: {id_}")
            seen.add(id_)
        self._grow(self._size + n)
        start = self._size
        self._vectors[start : start + n] = vec
        self._ids[start : start + n] = id_arr
        for offset, raw in enumerate(id_arr.tolist()):
            self._id_to_row[int(raw)] = start + offset
        self._size += n

    def remove(self, ids: np.ndarray) -> int:
        """Remove the given ids by swapping them with the last live row.

        Args:
            ids: Array of ids to delete.  Unknown ids are silently ignored.

        Returns:
            The number of ids that were actually removed.
        """
        id_arr = self._check_ids(ids)
        removed = 0
        for raw in id_arr.tolist():
            id_ = int(raw)
            row = self._id_to_row.pop(id_, None)
            if row is None:
                continue
            last = self._size - 1
            if row != last:
                self._vectors[row] = self._vectors[last]
                self._ids[row] = self._ids[last]
                self._id_to_row[int(self._ids[last])] = row
            self._size = last
            removed += 1
        return removed

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def search(
        self,
        queries: np.ndarray,
        k: int,
        allowed: set[int] | None = None,
        **params: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact ``k`` nearest neighbours of each query.

        Args:
            queries: Array of shape ``(m, dim)`` (or ``(dim,)``).
            k: Number of neighbours per query.
            allowed: Optional set of internal ids to restrict the search to.
                ``None`` means "no restriction"; an empty set yields a fully
                padded result.
            **params: Unused, accepted for interface compatibility.

        Returns:
            A tuple ``(ids, dists)`` of two ``(m, k)`` arrays.

        Raises:
            ValueError: If the queries or ``k`` are invalid.
        """
        Q = self._check_queries(queries)
        k = self._check_k(k)
        m = int(Q.shape[0])
        if k == 0:
            return self._pad_result(m, 0)
        if allowed is None:
            rows = np.arange(self._size, dtype=np.int64)
        else:
            if len(allowed) == 0:
                rows = np.empty(0, dtype=np.int64)
            else:
                rows = np.fromiter(
                    (self._id_to_row[int(i)] for i in allowed if int(i) in self._id_to_row),
                    dtype=np.int64,
                )
                rows = np.sort(rows)
        n_cand = int(rows.shape[0])
        if n_cand == 0:
            return self._pad_result(m, k)
        candidates = self._vectors[rows]
        dists = pairwise(Q, candidates, self.metric)
        self._count_distance_computations(m * n_cand)
        sub_ids, sub_dists = top_k_batch(dists, k)
        row_ids = self._ids[rows]
        out_ids = np.full(sub_ids.shape, -1, dtype=np.int64)
        mask = sub_ids >= 0
        if mask.any():
            out_ids[mask] = row_ids[sub_ids[mask]]
        out_dists = np.asarray(sub_dists, dtype=np.float64)
        return out_ids, out_dists

    # ------------------------------------------------------------------
    # container protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """Return the number of live vectors."""
        return self._size

    def __contains__(self, id_: int) -> bool:
        """Return whether ``id_`` is a live id in this index.

        Args:
            id_: Candidate id.

        Returns:
            ``True`` if the id is present.
        """
        try:
            key = int(id_)
        except (TypeError, ValueError):
            return False
        return key in self._id_to_row

    # ------------------------------------------------------------------
    # serialization
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, np.ndarray]:
        """Export the full index state.

        Returns:
            A dictionary with the scalar configuration (``"dim"`` and
            ``"metric"``) plus the live ``"vectors"`` and ``"ids"`` arrays.
        """
        state = self._config_state()
        state["vectors"] = self._vectors[: self._size].copy()
        state["ids"] = self._ids[: self._size].copy()
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "FlatIndex":
        """Rebuild a :class:`FlatIndex` from :meth:`state_dict` output.

        Args:
            state: State dictionary previously produced by :meth:`state_dict`.

        Returns:
            A new :class:`FlatIndex` with identical search behaviour.

        Raises:
            ValueError: If required keys are missing or invalid.
        """
        dim = cls._scalar_int(state, "dim")
        metric = cls._scalar_str(state, "metric")
        index = cls(dim=dim, metric=metric)
        if "vectors" not in state or "ids" not in state:
            raise ValueError("index state is missing 'vectors' or 'ids'")
        vectors = np.asarray(state["vectors"], dtype=np.float32)
        ids = np.asarray(state["ids"], dtype=np.int64)
        if vectors.ndim == 1:
            vectors = vectors.reshape(-1, dim) if vectors.size == 0 else vectors.reshape(1, dim)
        if vectors.ndim != 2 or vectors.shape[1] != dim:
            raise ValueError(
                f"index state vectors must have shape (n, {dim}), got {vectors.shape}"
            )
        if ids.ndim != 1 or ids.shape[0] != vectors.shape[0]:
            raise ValueError("index state ids do not match vectors")
        n = int(vectors.shape[0])
        index._grow(n)
        if n:
            index._vectors[:n] = vectors
            index._ids[:n] = ids
            index._id_to_row = {int(raw): row for row, raw in enumerate(ids.tolist())}
        index._size = n
        return index

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def memory_bytes(self) -> dict[str, int]:
        """Return the number of bytes used by the index buffers.

        Returns:
            A dictionary with the keys ``"vectors"`` and ``"ids"``.
        """
        return {
            "vectors": int(self._vectors.nbytes),
            "ids": int(self._ids.nbytes),
        }
