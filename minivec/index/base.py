"""Abstract base class shared by every MiniVec index.

The index layer only ever sees ``int64`` internal ids and ``float32`` vectors;
it knows nothing about string ids, metadata or filters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..distance import get_metric

__all__ = ["BaseIndex"]

#: Metric names accepted by every index.
VALID_METRICS: tuple[str, ...] = ("l2", "ip", "cosine")


class BaseIndex(ABC):
    """Abstract base class for all MiniVec indexes.

    Subclasses implement :meth:`add`, :meth:`remove`, :meth:`search`,
    :meth:`__len__`, :meth:`__contains__`, :meth:`state_dict` and
    :meth:`from_state_dict`.  This class provides configuration validation and
    the distance-computation counters reported through :attr:`stats`.

    Args:
        dim: Vector dimensionality, must be a positive integer.
        metric: Distance metric, one of ``"l2"``, ``"ip"`` or ``"cosine"``.

    Raises:
        ValueError: If ``dim`` is not positive or ``metric`` is unknown.
    """

    def __init__(self, dim: int, metric: str = "l2") -> None:
        """Validate the configuration and reset the counters (see the class docstring)."""
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
            raise ValueError(f"dim must be an integer, got {dim!r}")
        dim = int(dim)
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if not isinstance(metric, str):
            raise ValueError(f"unknown metric: {metric!r}")
        self.dim: int = dim
        self.metric: str = metric
        self._metric_fn = get_metric(metric)
        self._distance_computations: int = 0

    # ------------------------------------------------------------------
    # abstract API
    # ------------------------------------------------------------------
    @abstractmethod
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """Insert a batch of vectors.

        Args:
            vectors: Array of shape ``(n, dim)``.
            ids: Array of shape ``(n,)`` holding unique ``int64`` ids.

        Raises:
            ValueError: If the shapes are wrong or an id already exists.
        """

    @abstractmethod
    def remove(self, ids: np.ndarray) -> int:
        """Remove the given ids.

        Args:
            ids: Array of ids to delete.  Unknown ids are ignored.

        Returns:
            The number of ids that were actually removed.
        """

    @abstractmethod
    def search(
        self,
        queries: np.ndarray,
        k: int,
        allowed: set[int] | None = None,
        **params: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search for the ``k`` nearest neighbours of each query.

        Args:
            queries: Array of shape ``(m, dim)`` (a ``(dim,)`` vector is
                treated as a single query).
            k: Number of neighbours per query.
            allowed: Optional whitelist of internal ids; ``None`` means no
                restriction, an empty set means nothing is allowed.
            **params: Index specific search parameters.

        Returns:
            A tuple ``(ids, dists)`` of two ``(m, k)`` arrays ordered by
            ascending distance, padded with ``-1`` / ``np.inf`` when fewer
            than ``k`` results exist.
        """

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of live (non-deleted) vectors."""

    @abstractmethod
    def __contains__(self, id_: int) -> bool:
        """Return whether ``id_`` is a live id in this index."""

    @abstractmethod
    def state_dict(self) -> dict[str, np.ndarray]:
        """Export the complete index state as a name -> numpy array mapping."""

    @classmethod
    @abstractmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "BaseIndex":
        """Rebuild an index from the output of :meth:`state_dict`."""

    # ------------------------------------------------------------------
    # statistics
    # ------------------------------------------------------------------
    @property
    def stats(self) -> dict[str, int]:
        """Return index statistics, including distance computation counts.

        Returns:
            A dictionary with at least the key ``"distance_computations"``.
        """
        return {"distance_computations": int(self._distance_computations)}

    def reset_stats(self) -> None:
        """Reset all counters reported by :attr:`stats`."""
        self._distance_computations = 0

    # ------------------------------------------------------------------
    # internal helpers shared by subclasses
    # ------------------------------------------------------------------
    def _count_distance_computations(self, n: int) -> None:
        """Add ``n`` to the distance computation counter.

        Args:
            n: Number of query-to-vector distances just computed.
        """
        self._distance_computations += int(n)

    def _check_add_inputs(
        self, vectors: np.ndarray, ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate and normalize the arguments of :meth:`add`.

        Args:
            vectors: Array-like of shape ``(n, dim)``.
            ids: Array-like of shape ``(n,)`` with integer dtype.

        Returns:
            A tuple ``(vectors, ids)`` with dtypes ``float32`` and ``int64``.

        Raises:
            ValueError: If the shapes or dtypes are invalid.
        """
        vec = np.asarray(vectors)
        if vec.dtype != np.float32:
            if not (
                np.issubdtype(vec.dtype, np.floating)
                or np.issubdtype(vec.dtype, np.integer)
            ):
                raise ValueError(
                    f"vectors must be numeric, got dtype {vec.dtype}"
                )
            vec = vec.astype(np.float32)
        if vec.ndim == 1:
            if vec.shape[0] == 0:
                vec = vec.reshape(0, self.dim)
            elif vec.shape[0] != self.dim:
                raise ValueError(
                    f"expected vectors with dimension {self.dim}, got {vec.shape[0]}"
                )
            else:
                vec = vec.reshape(1, self.dim)
        if vec.ndim != 2:
            raise ValueError(
                f"vectors must have shape (n, {self.dim}), got {vec.shape}"
            )
        if vec.shape[1] != self.dim:
            raise ValueError(
                f"expected vectors with dimension {self.dim}, got {vec.shape[1]}"
            )
        id_arr = np.asarray(ids)
        if id_arr.ndim == 0:
            id_arr = id_arr.reshape(1)
        if id_arr.ndim != 1:
            raise ValueError(f"ids must have shape (n,), got {id_arr.shape}")
        if id_arr.shape[0] != vec.shape[0]:
            raise ValueError(
                f"ids length {id_arr.shape[0]} does not match vectors length "
                f"{vec.shape[0]}"
            )
        if id_arr.size and not np.issubdtype(id_arr.dtype, np.integer):
            raise ValueError(f"ids must be integers, got dtype {id_arr.dtype}")
        return vec, id_arr.astype(np.int64)

    def _check_queries(self, queries: np.ndarray) -> np.ndarray:
        """Validate and normalize a batch of query vectors.

        Args:
            queries: Array-like of shape ``(m, dim)`` or ``(dim,)``.

        Returns:
            A ``float32`` array of shape ``(m, dim)``.

        Raises:
            ValueError: If the shape is invalid.
        """
        q = np.asarray(queries)
        if q.dtype != np.float32:
            if not (
                np.issubdtype(q.dtype, np.floating)
                or np.issubdtype(q.dtype, np.integer)
            ):
                raise ValueError(f"queries must be numeric, got dtype {q.dtype}")
            q = q.astype(np.float32)
        if q.ndim == 1:
            if q.shape[0] != self.dim:
                raise ValueError(
                    f"expected queries with dimension {self.dim}, got {q.shape[0]}"
                )
            q = q.reshape(1, self.dim)
        if q.ndim != 2:
            raise ValueError(
                f"queries must have shape (m, {self.dim}), got {q.shape}"
            )
        if q.shape[1] != self.dim:
            raise ValueError(
                f"expected queries with dimension {self.dim}, got {q.shape[1]}"
            )
        return q

    @staticmethod
    def _check_ids(ids: np.ndarray) -> np.ndarray:
        """Validate and normalize an array of ids used for removal.

        Args:
            ids: Array-like of ids.

        Returns:
            A 1-D ``int64`` array (empty when no ids were given).

        Raises:
            ValueError: If the input is not a 1-D integer sequence.
        """
        arr = np.asarray(ids)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError(f"ids must have shape (n,), got {arr.shape}")
        if arr.size == 0:
            return np.empty(0, dtype=np.int64)
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"ids must be integers, got dtype {arr.dtype}")
        return arr.astype(np.int64)

    @staticmethod
    def _check_k(k: int) -> int:
        """Validate and normalize a ``k`` argument.

        Args:
            k: Requested number of results.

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

    @staticmethod
    def _scalar_int(state: dict[str, np.ndarray], key: str) -> int:
        """Read an integer scalar out of a state dictionary.

        Args:
            state: State dictionary produced by :meth:`state_dict`.
            key: Key to read.

        Returns:
            The scalar as a Python ``int``.

        Raises:
            ValueError: If the key is missing or cannot be converted.
        """
        if key not in state:
            raise ValueError(f"missing key {key!r} in index state")
        try:
            return int(np.asarray(state[key]).reshape(-1)[0])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"invalid integer value for key {key!r}") from exc

    @staticmethod
    def _scalar_str(state: dict[str, np.ndarray], key: str) -> str:
        """Read a string scalar out of a state dictionary.

        Args:
            state: State dictionary produced by :meth:`state_dict`.
            key: Key to read.

        Returns:
            The scalar as a Python ``str``.

        Raises:
            ValueError: If the key is missing.
        """
        if key not in state:
            raise ValueError(f"missing key {key!r} in index state")
        value = np.asarray(state[key]).reshape(-1)[0]
        if isinstance(value, (bytes, np.bytes_)):
            return bytes(value).decode("utf-8")
        return str(value)

    def _config_state(self) -> dict[str, np.ndarray]:
        """Return the configuration entries shared by all index states.

        Returns:
            A dictionary with 0-d arrays ``"dim"`` and ``"metric"``.
        """
        return {
            "dim": np.array(self.dim, dtype=np.int64),
            "metric": np.array(self.metric),
        }

    def _pad_result(
        self, m: int, k: int, dtype: np.dtype | type = np.float64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a fully padded ``(m, k)`` result pair.

        Args:
            m: Number of queries.
            k: Number of results per query.
            dtype: Floating dtype of the distance array.

        Returns:
            A tuple of ``(ids, dists)`` filled with ``-1`` and ``np.inf``.
        """
        ids = np.full((m, k), -1, dtype=np.int64)
        dists = np.full((m, k), np.inf, dtype=dtype)
        return ids, dists
