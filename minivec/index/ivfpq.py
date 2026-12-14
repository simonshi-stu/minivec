"""Inverted-file product quantisation (IVF-PQ) index.

The data set is coarsely clustered into ``nlist`` inverted lists.  Each vector
is stored in the list of its nearest coarse centroid, and only the residual
(vector minus coarse centroid) is product quantised into ``m`` bytes.  A query
probes the ``nprobe`` closest lists, scores their codes with a per-list
asymmetric distance table built from ``query - coarse_centroid`` and keeps the
``k`` best entries.  When raw vectors are kept, the best ``k * rerank``
candidates are rescored with exact distances before the final cut.

Only the ``"l2"`` and ``"cosine"`` metrics are supported; cosine similarity is
handled by L2-normalising vectors and queries on the way in, which turns the
cosine ranking into an L2 ranking.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..distance import normalize, pairwise
from ..topk import top_k
from .base import BaseIndex
from .kmeans import kmeans
from .pq import ProductQuantizer

__all__ = ["IVFPQIndex"]

#: Largest number of rows handled in one block while assigning lists.
_MAX_BLOCK_ROWS = 4096

#: Soft upper bound (in bytes) for a temporary distance block.
_BLOCK_BYTES = 32 * 1024 * 1024

#: Number of Lloyd iterations used for the coarse quantiser and the PQ.
_TRAIN_ITERATIONS = 20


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


def _as_matrix(X: np.ndarray, dim: int, name: str = "X") -> np.ndarray:
    """Convert ``X`` to a 2-D ``float32`` matrix with ``dim`` columns.

    Args:
        X: Array-like of shape ``(n, dim)``.
        dim: Expected dimensionality.
        name: Name used in error messages.

    Returns:
        A contiguous ``float32`` array of shape ``(n, dim)``.

    Raises:
        ValueError: If ``X`` is not a numeric 2-D array of the right width.
    """
    arr = np.asarray(X)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"{name} must have shape (n, {dim}), got {arr.shape}")
    if arr.shape[1] != dim:
        raise ValueError(
            f"expected {name} with dimension {dim}, got {arr.shape[1]}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


class IVFPQIndex(BaseIndex):
    """Inverted-file index with product-quantised residuals.

    Args:
        dim: Vector dimensionality; must be divisible by ``m``.
        metric: Either ``"l2"`` or ``"cosine"`` (``"ip"`` is rejected).
        nlist: Number of coarse inverted lists.
        m: Number of sub-quantisers, i.e. bytes per encoded vector.
        nbits: Bits per sub-quantiser, ``1 <= nbits <= 8``.
        nprobe: Default number of lists probed by :meth:`search`.
        keep_raw: Also store the raw vectors so that results can be rescored
            exactly and ``memory_bytes`` reports the raw footprint.
        seed: Seed of the coarse k-means and the PQ training.

    Raises:
        ValueError: If any argument is invalid or the metric is not supported.
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        nlist: int = 64,
        m: int = 8,
        nbits: int = 8,
        nprobe: int = 8,
        keep_raw: bool = True,
        seed: int = 0,
    ) -> None:
        """Create an untrained IVF-PQ index (see the class docstring)."""
        super().__init__(dim, metric)
        if self.metric not in ("l2", "cosine"):
            raise ValueError(
                f"IVF-PQ only supports the 'l2' and 'cosine' metrics, "
                f"got {metric!r}"
            )
        self.nlist: int = _int_arg("nlist", nlist, 1)
        self.m: int = _int_arg("m", m, 1)
        self.nbits: int = _int_arg("nbits", nbits, 1)
        if self.nbits > 8:
            raise ValueError(f"nbits must be <= 8, got {self.nbits}")
        self.nprobe: int = _int_arg("nprobe", nprobe, 1)
        if not isinstance(keep_raw, (bool, np.bool_)):
            raise ValueError(f"keep_raw must be a bool, got {keep_raw!r}")
        self.keep_raw: bool = bool(keep_raw)
        self.seed: int = _int_arg("seed", seed, 0)
        if self.dim % self.m != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by m ({self.m})")
        self.ksub: int = 1 << self.nbits
        self.dsub: int = self.dim // self.m

        self._pq: ProductQuantizer = ProductQuantizer(self.dim, self.m, self.nbits)
        self._coarse: np.ndarray = np.empty((0, self.dim), dtype=np.float32)
        self._trained: bool = False
        self._live: int = 0
        self._list_codes: list[np.ndarray] = []
        self._list_ids: list[np.ndarray] = []
        self._list_raw: list[np.ndarray] = []
        self._id_to_list: dict[int, int] = {}
        self._reset_lists()

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"IVFPQIndex(dim={self.dim}, metric={self.metric!r}, "
            f"nlist={self.nlist}, m={self.m}, nbits={self.nbits}, "
            f"nprobe={self.nprobe}, keep_raw={self.keep_raw}, "
            f"trained={self._trained}, count={self._live})"
        )

    @property
    def is_trained(self) -> bool:
        """Whether the coarse quantiser and the PQ codebooks are trained."""
        return self._trained

    @property
    def coarse_centroids(self) -> np.ndarray:
        """Return the coarse centroids of shape ``(nlist, dim)``.

        Raises:
            RuntimeError: If the index is not trained yet.
        """
        if not self._trained:
            raise RuntimeError("IVF-PQ index is not trained")
        return self._coarse

    @property
    def quantizer(self) -> ProductQuantizer:
        """Return the :class:`~minivec.index.pq.ProductQuantizer` in use."""
        return self._pq

    def _reset_lists(self) -> None:
        """Drop every inverted list and the id bookkeeping."""
        self._list_codes = [
            np.empty((0, self.m), dtype=np.uint8) for _ in range(self.nlist)
        ]
        self._list_ids = [np.empty(0, dtype=np.int64) for _ in range(self.nlist)]
        self._list_raw = [
            np.empty((0, self.dim), dtype=np.float32) for _ in range(self.nlist)
        ]
        self._id_to_list = {}
        self._live = 0

    def _require_trained(self) -> None:
        """Raise a :class:`RuntimeError` when the index is untrained."""
        if not self._trained:
            raise RuntimeError("IVF-PQ index is not trained")

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def train(self, X: np.ndarray) -> None:
        """Train the coarse quantiser and the product quantiser.

        The coarse centroids are found with k-means on the (normalised, for the
        cosine metric) training vectors; the PQ codebooks are then trained on
        the residuals w.r.t. the nearest coarse centroid.

        Training an already trained index replaces both quantisers; data that
        was added before is re-encoded when raw vectors are kept.

        Args:
            X: Training matrix of shape ``(n, dim)``.

        Raises:
            ValueError: If ``X`` has the wrong shape or holds fewer than
                ``max(nlist, 2 ** nbits)`` rows.
        """
        Xa = _as_matrix(X, self.dim, "X")
        n = int(Xa.shape[0])
        needed = max(self.nlist, self.ksub)
        if n < needed:
            raise ValueError(
                f"IVF-PQ training needs at least {needed} vectors, got {n}"
            )
        if self.metric == "cosine":
            Xa = np.ascontiguousarray(normalize(Xa), dtype=np.float32)

        keep_ids: np.ndarray | None = None
        keep_raw: np.ndarray | None = None
        if self._trained and self.keep_raw and self._live:
            keep_ids = np.concatenate(self._list_ids, axis=0)
            keep_raw = np.concatenate(self._list_raw, axis=0)

        coarse, _ = kmeans(
            Xa, self.nlist, n_iter=_TRAIN_ITERATIONS, seed=self.seed
        )
        self._coarse = np.ascontiguousarray(coarse, dtype=np.float32)
        lists = self._coarse_assign(Xa)
        residuals = Xa - self._coarse[lists]
        pq = ProductQuantizer(self.dim, self.m, self.nbits)
        pq.train(residuals, n_iter=_TRAIN_ITERATIONS, seed=self.seed + 1)
        self._pq = pq
        self._trained = True
        self._reset_lists()
        if keep_ids is not None and keep_raw is not None and keep_ids.size:
            self.add(keep_raw, keep_ids)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _coarse_assign(self, vectors: np.ndarray) -> np.ndarray:
        """Return the nearest coarse centroid of every row of ``vectors``.

        Args:
            vectors: ``float32`` matrix of shape ``(n, dim)``.

        Returns:
            Array of shape ``(n,)`` with ``int64`` list indices.
        """
        n = int(vectors.shape[0])
        out = np.empty(n, dtype=np.int64)
        if n == 0:
            return out
        block = max(
            1,
            min(
                _MAX_BLOCK_ROWS,
                _BLOCK_BYTES // max(1, self.nlist * self.dim * 8),
            ),
        )
        for start in range(0, n, block):
            stop = min(start + block, n)
            dists = pairwise(vectors[start:stop], self._coarse, "l2")
            out[start:stop] = np.argmin(dists, axis=1)
        return out

    # ------------------------------------------------------------------
    # mutation
    # ------------------------------------------------------------------
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """Append a batch of vectors to the inverted lists.

        The batch is atomic: if an id already exists (or is duplicated inside
        the batch) a ``ValueError`` is raised and nothing is added.

        Args:
            vectors: Array of shape ``(n, dim)``.
            ids: Array of shape ``(n,)`` with unique integer ids.

        Raises:
            RuntimeError: If the index is not trained yet.
            ValueError: If the shapes are invalid or an id already exists.
        """
        self._require_trained()
        vec, id_arr = self._check_add_inputs(vectors, ids)
        n = int(vec.shape[0])
        if n == 0:
            return
        seen: set[int] = set()
        for raw in id_arr.tolist():
            id_ = int(raw)
            if id_ in self._id_to_list or id_ in seen:
                raise ValueError(f"duplicate id: {id_}")
            seen.add(id_)

        stored = vec
        if self.metric == "cosine":
            stored = np.ascontiguousarray(normalize(vec), dtype=np.float32)
        lists = self._coarse_assign(stored)
        residuals = stored - self._coarse[lists]
        codes = self._pq.encode(residuals)

        order = np.argsort(lists, kind="stable")
        sorted_lists = lists[order]
        bounds = np.searchsorted(sorted_lists, np.arange(self.nlist + 1))
        for list_no in range(self.nlist):
            lo = int(bounds[list_no])
            hi = int(bounds[list_no + 1])
            if lo == hi:
                continue
            rows = order[lo:hi]
            self._list_ids[list_no] = np.concatenate(
                [self._list_ids[list_no], id_arr[rows]]
            )
            self._list_codes[list_no] = np.concatenate(
                [self._list_codes[list_no], codes[rows]], axis=0
            )
            if self.keep_raw:
                self._list_raw[list_no] = np.concatenate(
                    [self._list_raw[list_no], stored[rows]], axis=0
                )
            for row in rows.tolist():
                self._id_to_list[int(id_arr[row])] = list_no
        self._live += n

    def remove(self, ids: np.ndarray) -> int:
        """Delete ids from the inverted lists (no tombstones are left behind).

        Args:
            ids: Array of ids to delete.  Unknown ids are ignored.

        Returns:
            The number of ids that were actually removed.

        Raises:
            RuntimeError: If the index is not trained yet.
        """
        self._require_trained()
        id_arr = self._check_ids(ids)
        per_list: dict[int, list[int]] = {}
        removed = 0
        for raw in id_arr.tolist():
            id_ = int(raw)
            list_no = self._id_to_list.pop(id_, None)
            if list_no is None:
                continue
            per_list.setdefault(list_no, []).append(id_)
            removed += 1
        for list_no, dropped in per_list.items():
            targets = np.asarray(dropped, dtype=np.int64)
            keep = ~np.isin(self._list_ids[list_no], targets)
            self._list_ids[list_no] = self._list_ids[list_no][keep]
            self._list_codes[list_no] = self._list_codes[list_no][keep]
            if self.keep_raw:
                self._list_raw[list_no] = self._list_raw[list_no][keep]
            self._live -= len(dropped)
        return removed

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def _probe(self, q: np.ndarray, nprobe: int) -> np.ndarray:
        """Return the inverted lists a query has to visit.

        Args:
            q: Query of shape ``(dim,)`` or a batch of shape ``(m, dim)``.
            nprobe: Number of lists to visit (clamped to ``nlist``);
                ``None`` falls back to the configured default.

        Returns:
            For a single query an ``int64`` array of shape ``(min(nprobe,
            nlist),)`` holding list numbers in ascending distance order; for a
            batch an array of shape ``(m, min(nprobe, nlist))``.

        Raises:
            RuntimeError: If the index is not trained yet.
            ValueError: If ``q`` or ``nprobe`` are invalid.
        """
        self._require_trained()
        nprobe = self.nprobe if nprobe is None else _int_arg("nprobe", nprobe, 1)
        arr = np.asarray(q)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"query must be numeric, got dtype {arr.dtype}")
        single = arr.ndim == 1
        if single:
            if arr.shape[0] != self.dim:
                raise ValueError(
                    f"expected a query of dimension {self.dim}, got {arr.shape[0]}"
                )
            queries = arr.reshape(1, self.dim).astype(np.float32, copy=False)
        elif arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ValueError(
                    f"expected queries of dimension {self.dim}, got {arr.shape[1]}"
                )
            queries = arr.astype(np.float32, copy=False)
        else:
            raise ValueError(f"query must be 1-D or 2-D, got shape {arr.shape}")
        take = min(nprobe, self.nlist)
        m = int(queries.shape[0])
        dists = pairwise(queries, self._coarse, "l2")
        self._count_distance_computations(m * self.nlist)
        out = np.empty((m, take), dtype=np.int64)
        for row in range(m):
            idx, _ = top_k(dists[row], take)
            out[row] = idx
        if single:
            return out[0]
        return out

    def search(
        self,
        queries: np.ndarray,
        k: int,
        allowed: set[int] | None = None,
        **params: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search the ``k`` nearest neighbours of every query.

        Args:
            queries: Array of shape ``(m, dim)`` (a ``(dim,)`` vector is
                treated as one query).
            k: Number of neighbours per query.
            allowed: Optional whitelist of internal ids; an empty set yields a
                fully padded result.
            **params: ``nprobe`` (number of lists to probe) and ``rerank``
                (number of candidates to rescore exactly, ``0`` disables
                rescoring).

        Returns:
            A tuple ``(ids, dists)`` of two ``(m, k)`` arrays.

        Raises:
            RuntimeError: If the index is not trained yet.
            ValueError: If the arguments are invalid or ``rerank > 0`` while
                raw vectors are not kept.
        """
        self._require_trained()
        Q = self._check_queries(queries)
        k = self._check_k(k)
        raw_nprobe = params.get("nprobe", None)
        nprobe = self.nprobe if raw_nprobe is None else _int_arg("nprobe", raw_nprobe, 1)
        raw_rerank = params.get("rerank", None)
        rerank = 0 if raw_rerank is None else _int_arg("rerank", raw_rerank, 0)
        if rerank > 0 and not self.keep_raw:
            raise ValueError("rerank requires keep_raw=True")

        m = int(Q.shape[0])
        out_ids = np.full((m, k), -1, dtype=np.int64)
        out_dists = np.full((m, k), np.inf, dtype=np.float64)
        if k == 0:
            return out_ids, out_dists

        allowed_arr: np.ndarray | None = None
        if allowed is not None:
            allowed_set = {int(i) for i in allowed}
            if not allowed_set:
                return out_ids, out_dists
            allowed_arr = np.fromiter(
                allowed_set, dtype=np.int64, count=len(allowed_set)
            )
        if self._live == 0:
            return out_ids, out_dists

        if self.metric == "cosine":
            Q = np.ascontiguousarray(normalize(Q), dtype=np.float32)

        for row in range(m):
            q = np.ascontiguousarray(Q[row], dtype=np.float32)
            lists = self._probe(q, nprobe)

            cand_ids: list[np.ndarray] = []
            cand_dists: list[np.ndarray] = []
            cand_raw: list[np.ndarray] = []
            scored = 0
            for list_no in lists.tolist():
                ids_l = self._list_ids[list_no]
                if ids_l.size == 0:
                    continue
                codes_l = self._list_codes[list_no]
                mask: np.ndarray | None = None
                if allowed_arr is not None:
                    keep = np.isin(ids_l, allowed_arr)
                    if not keep.any():
                        continue
                    ids_l = ids_l[keep]
                    codes_l = codes_l[keep]
                    mask = keep
                table = self._pq.adc_table(q - self._coarse[list_no])
                approx = self._pq.adc_distances(table, codes_l)
                scored += int(codes_l.shape[0])
                cand_ids.append(ids_l)
                cand_dists.append(approx)
                if rerank > 0:
                    raw_l = self._list_raw[list_no]
                    if mask is not None:
                        raw_l = raw_l[mask]
                    cand_raw.append(raw_l)
            if not cand_ids:
                self._count_distance_computations(scored)
                continue

            all_ids = np.concatenate(cand_ids)
            all_dists = np.concatenate(cand_dists)
            take = min(k * rerank if rerank > 0 else k, int(all_ids.shape[0]))
            sel, sel_dists = top_k(all_dists, take)
            sel_ids = all_ids[sel]
            if rerank > 0:
                raw_vectors = np.concatenate(cand_raw, axis=0)[sel]
                exact = np.asarray(
                    self._metric_fn(q, raw_vectors), dtype=np.float64
                )
                scored += int(sel.size)
                order, values = top_k(exact, min(k, int(sel_ids.shape[0])))
                sel_ids = sel_ids[order]
                sel_dists = values
            self._count_distance_computations(scored)
            count = min(k, int(sel_ids.shape[0]))
            out_ids[row, :count] = sel_ids[:count]
            out_dists[row, :count] = np.asarray(sel_dists[:count], dtype=np.float64)
        return out_ids, out_dists

    # ------------------------------------------------------------------
    # container protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """Return the number of live (stored) vectors."""
        return self._live

    def __contains__(self, id_: int) -> bool:
        """Return whether ``id_`` is stored in the index.

        Args:
            id_: Candidate id.

        Returns:
            ``True`` if the id is present.
        """
        try:
            key = int(id_)
        except (TypeError, ValueError):
            return False
        return key in self._id_to_list

    # ------------------------------------------------------------------
    # serialization
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, np.ndarray]:
        """Export the full index state.

        Returns:
            A dictionary holding the scalar configuration, the coarse
            centroids, the PQ codebooks and the flattened inverted lists.
        """
        state = self._config_state()
        state["nlist"] = np.array(self.nlist, dtype=np.int64)
        state["m"] = np.array(self.m, dtype=np.int64)
        state["nbits"] = np.array(self.nbits, dtype=np.int64)
        state["nprobe"] = np.array(self.nprobe, dtype=np.int64)
        state["keep_raw"] = np.array(int(self.keep_raw), dtype=np.int64)
        state["seed"] = np.array(self.seed, dtype=np.int64)
        state["trained"] = np.array(int(self._trained), dtype=np.int64)
        state["coarse"] = self._coarse.copy()
        if self._trained:
            state["codebooks"] = self._pq.codebooks.copy()
        else:
            state["codebooks"] = np.empty(
                (self.m, self.ksub, self.dsub), dtype=np.float32
            )
        offsets = np.zeros(self.nlist + 1, dtype=np.int64)
        for list_no in range(self.nlist):
            offsets[list_no + 1] = offsets[list_no] + int(
                self._list_ids[list_no].shape[0]
            )
        state["list_offsets"] = offsets
        if offsets[-1]:
            state["codes"] = np.concatenate(self._list_codes, axis=0)
            state["ids"] = np.concatenate(self._list_ids, axis=0)
            state["raw"] = (
                np.concatenate(self._list_raw, axis=0)
                if self.keep_raw
                else np.empty((0, self.dim), dtype=np.float32)
            )
        else:
            state["codes"] = np.empty((0, self.m), dtype=np.uint8)
            state["ids"] = np.empty(0, dtype=np.int64)
            state["raw"] = np.empty((0, self.dim), dtype=np.float32)
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "IVFPQIndex":
        """Rebuild an :class:`IVFPQIndex` from :meth:`state_dict` output.

        Args:
            state: State dictionary previously produced by
                :meth:`state_dict`.

        Returns:
            A new :class:`IVFPQIndex` answering queries exactly like the
            original.

        Raises:
            ValueError: If required keys are missing or inconsistent.
        """
        dim = cls._scalar_int(state, "dim")
        metric = cls._scalar_str(state, "metric")
        index = cls(
            dim=dim,
            metric=metric,
            nlist=cls._scalar_int(state, "nlist") if "nlist" in state else 64,
            m=cls._scalar_int(state, "m") if "m" in state else 8,
            nbits=cls._scalar_int(state, "nbits") if "nbits" in state else 8,
            nprobe=cls._scalar_int(state, "nprobe") if "nprobe" in state else 8,
            keep_raw=bool(
                cls._scalar_int(state, "keep_raw") if "keep_raw" in state else 1
            ),
            seed=cls._scalar_int(state, "seed") if "seed" in state else 0,
        )
        trained = bool(cls._scalar_int(state, "trained") if "trained" in state else 0)
        if not trained:
            return index
        for key in ("coarse", "codebooks", "list_offsets"):
            if key not in state:
                raise ValueError(f"index state is missing {key!r}")
        coarse = np.asarray(state["coarse"], dtype=np.float32)
        if coarse.shape != (index.nlist, dim):
            raise ValueError(
                f"coarse centroids must have shape ({index.nlist}, {dim}), "
                f"got {coarse.shape}"
            )
        codebooks = np.asarray(state["codebooks"], dtype=np.float32)
        expected = (index.m, index.ksub, index.dsub)
        if codebooks.shape != expected:
            raise ValueError(
                f"codebooks must have shape {expected}, got {codebooks.shape}"
            )
        pq = ProductQuantizer(dim, index.m, index.nbits)
        pq._codebooks = np.ascontiguousarray(codebooks)
        offsets = np.asarray(state["list_offsets"], dtype=np.int64).reshape(-1)
        if offsets.shape[0] != index.nlist + 1:
            raise ValueError("list_offsets must have nlist + 1 entries")
        ids = np.asarray(state.get("ids", np.empty(0)), dtype=np.int64).reshape(-1)
        codes = np.asarray(
            state.get("codes", np.empty((0, index.m))), dtype=np.uint8
        )
        if codes.ndim == 1:
            codes = codes.reshape(0, index.m) if codes.size == 0 else codes.reshape(1, -1)
        if codes.ndim != 2 or codes.shape[1] != index.m:
            raise ValueError(
                f"codes must have shape (n, {index.m}), got {codes.shape}"
            )
        if ids.shape[0] != codes.shape[0] or offsets[-1] != ids.shape[0]:
            raise ValueError("index state arrays have inconsistent lengths")
        raw = np.asarray(state.get("raw", np.empty((0, dim))), dtype=np.float32)
        if index.keep_raw:
            if raw.ndim == 1:
                raw = raw.reshape(-1, dim) if raw.size == 0 else raw.reshape(1, dim)
            if raw.shape != (ids.shape[0], dim):
                raise ValueError(
                    f"raw vectors must have shape ({ids.shape[0]}, {dim}), got {raw.shape}"
                )
        else:
            raw = np.empty((0, dim), dtype=np.float32)

        index._coarse = np.ascontiguousarray(coarse)
        index._pq = pq
        index._trained = True
        index._reset_lists()
        for list_no in range(index.nlist):
            lo = int(offsets[list_no])
            hi = int(offsets[list_no + 1])
            if lo > hi or hi > ids.shape[0]:
                raise ValueError("list_offsets are not monotone")
            index._list_ids[list_no] = ids[lo:hi].copy()
            index._list_codes[list_no] = codes[lo:hi].copy()
            if index.keep_raw:
                index._list_raw[list_no] = raw[lo:hi].copy()
            for id_ in ids[lo:hi].tolist():
                index._id_to_list[int(id_)] = list_no
        index._live = int(ids.shape[0])
        return index

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def memory_bytes(self) -> dict[str, int]:
        """Return the number of bytes used by the index buffers.

        Returns:
            A dictionary with the keys ``"codes"`` (product-quantised
            residuals), ``"raw"`` (raw vectors, empty when ``keep_raw`` is
            ``False``) and ``"centroids"`` (coarse centroids plus PQ
            codebooks).
        """
        codes = sum(int(a.nbytes) for a in self._list_codes)
        raw = sum(int(a.nbytes) for a in self._list_raw)
        centroids = int(self._coarse.nbytes)
        if self._trained:
            centroids += int(self._pq.codebooks.nbytes)
        return {"codes": codes, "raw": raw, "centroids": centroids}
