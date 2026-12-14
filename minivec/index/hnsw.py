"""Hierarchical Navigable Small World (HNSW) graph index.

A from-scratch implementation of the HNSW algorithm (Malkov & Yashunin, 2016):

* every node draws a maximum level from a geometric distribution with
  multiplier ``mL = 1 / ln(M)``;
* insertion descends greedily through the upper layers, then runs the
  ``ef_construction`` beam search on every layer from the new node's level down
  to layer 0, selects neighbours with the *heuristic* of algorithm 4 and links
  them in both directions;
* deletion is a tombstone: the node stays in the graph so that routing still
  works, but it never shows up in a result;
* :meth:`HNSWIndex.compact` rebuilds the graph from the remaining live vectors.

All distance computations go through :meth:`HNSWIndex._dist`, which is the only
place that increments the ``distance_computations`` counter.
"""

from __future__ import annotations

import heapq
import math
from itertools import chain
from typing import Any

import numpy as np

from ..topk import top_k
from .base import BaseIndex

__all__ = ["HNSWIndex"]

#: Smallest capacity allocated on the first growth.
_MIN_CAPACITY = 16

#: Hard upper bound on a node's level (protects against pathological draws).
_MAX_LEVEL = 64

#: Mask for splitting 128-bit integers into 64-bit words.
_UINT64_MASK = (1 << 64) - 1

#: Fraction of live vectors below which a filtered search falls back to brute
#: force over the allowed set.
_BRUTE_FORCE_RATIO = 0.05


def _int_param(name: str, value: object, minimum: int) -> int:
    """Validate an integer keyword argument.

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


class HNSWIndex(BaseIndex):
    """Graph based approximate nearest neighbour index.

    Args:
        dim: Vector dimensionality, must be positive.
        metric: Distance metric, one of ``"l2"``, ``"ip"`` or ``"cosine"``.
        M: Maximum number of neighbours per layer.  Layer 0 uses ``2 * M``.
        ef_construction: Beam width used while inserting a vector.
        ef_search: Default beam width used while searching.
        seed: Seed of the random level generator; equal seeds produce
            identical graphs.

    Raises:
        ValueError: If ``dim`` is not positive, ``metric`` is unknown, ``M`` is
            smaller than 2, ``ef_construction`` / ``ef_search`` are smaller than
            1 or ``seed`` is not an integer.
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 0,
    ) -> None:
        """Create an empty HNSW graph (see the class docstring)."""
        super().__init__(dim, metric)
        self.M: int = _int_param("M", M, 2)
        self.M0: int = 2 * self.M
        self.ef_construction: int = _int_param("ef_construction", ef_construction, 1)
        self.ef_search: int = _int_param("ef_search", ef_search, 1)
        self.mL: float = 1.0 / math.log(self.M)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        self.seed: int = int(seed)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)

        self._capacity: int = 0
        self._n: int = 0
        self._live: int = 0
        self._vectors: np.ndarray = np.empty((0, self.dim), dtype=np.float32)
        self._ids: np.ndarray = np.empty(0, dtype=np.int64)
        self._deleted: np.ndarray = np.empty(0, dtype=bool)
        self._levels: np.ndarray = np.empty(0, dtype=np.int32)
        self._links: list[list[list[int]]] = []
        self._id_to_node: dict[int, int] = {}
        self._entry_point: int = -1
        self._max_level: int = -1

    # ------------------------------------------------------------------
    # introspection helpers
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"HNSWIndex(dim={self.dim}, metric={self.metric!r}, M={self.M}, "
            f"ef_construction={self.ef_construction}, ef_search={self.ef_search}, "
            f"count={self._live})"
        )

    @property
    def nodes(self) -> int:
        """Return the number of graph nodes, tombstones included."""
        return self._n

    @property
    def tombstones(self) -> int:
        """Return the number of deleted nodes still present in the graph."""
        return self._n - self._live

    # ------------------------------------------------------------------
    # storage growth
    # ------------------------------------------------------------------
    def _grow(self, min_capacity: int) -> None:
        """Ensure the node buffers can hold at least ``min_capacity`` nodes.

        The buffers double in size on every growth so a long sequence of single
        vector inserts stays amortised O(1).

        Args:
            min_capacity: Smallest acceptable number of nodes.
        """
        min_capacity = int(min_capacity)
        if min_capacity <= self._capacity:
            return
        new_capacity = max(_MIN_CAPACITY, self._capacity * 2)
        while new_capacity < min_capacity:
            new_capacity *= 2
        vectors = np.empty((new_capacity, self.dim), dtype=np.float32)
        ids = np.empty(new_capacity, dtype=np.int64)
        deleted = np.zeros(new_capacity, dtype=bool)
        levels = np.zeros(new_capacity, dtype=np.int32)
        n = self._n
        if n:
            vectors[:n] = self._vectors[:n]
            ids[:n] = self._ids[:n]
            deleted[:n] = self._deleted[:n]
            levels[:n] = self._levels[:n]
        self._vectors = vectors
        self._ids = ids
        self._deleted = deleted
        self._levels = levels
        self._capacity = new_capacity

    def _new_node(self, vector: np.ndarray, id_: int, level: int) -> int:
        """Append a new node to the graph buffers.

        Args:
            vector: ``float32`` vector of shape ``(dim,)``.
            id_: Internal ``int64`` id of the node.
            level: Highest layer the node belongs to.

        Returns:
            The index of the freshly created node.
        """
        node = self._n
        self._grow(node + 1)
        self._vectors[node] = vector
        self._ids[node] = id_
        self._deleted[node] = False
        self._levels[node] = level
        self._links.append([[] for _ in range(level + 1)])
        self._id_to_node[int(id_)] = node
        self._n += 1
        self._live += 1
        return node

    # ------------------------------------------------------------------
    # level generation / distance
    # ------------------------------------------------------------------
    def _random_level(self) -> int:
        """Draw the highest layer of a new node.

        Uses ``floor(-ln(U) * mL)`` with ``U`` uniform in ``(0, 1]``.

        Returns:
            A non-negative layer index.
        """
        u = float(self._rng.random())
        if u <= 0.0:
            u = 1e-12
        level = int(math.floor(-math.log(u) * self.mL))
        if level < 0:
            level = 0
        elif level > _MAX_LEVEL:
            level = _MAX_LEVEL
        return level

    def _dist(self, q: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        """Compute distances from ``q`` to a batch of graph nodes.

        This is the only place where query-to-vector distances are computed, so
        the ``distance_computations`` counter stays exact.

        Args:
            q: Query vector of shape ``(dim,)``.
            nodes: Array-like of node indices.

        Returns:
            A ``float64`` array with one distance per node (empty when ``nodes``
            is empty).
        """
        if isinstance(nodes, np.ndarray):
            arr = nodes.reshape(-1)
            if arr.dtype != np.int64:
                arr = arr.astype(np.int64)
        else:
            # ``np.fromiter`` skips the intermediate Python-object array that
            # ``np.asarray`` builds, which matters for the tiny batches that
            # dominate graph construction.
            arr = np.fromiter(nodes, dtype=np.int64)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        if self.metric == "l2":
            # Fast path: identical arithmetic to ``distance.l2_squared``
            # (float64 difference, then sum of squares) without the argument
            # normalisation overhead, which dominates for tiny batches.
            q64 = q if isinstance(q, np.ndarray) and q.dtype == np.float64 else None
            if q64 is None:
                q64 = np.asarray(q, dtype=np.float64)
            diff = self._vectors[arr] - q64.reshape(self.dim)
            dists = np.einsum("ij,ij->i", diff, diff)
        else:
            dists = self._metric_fn(q, self._vectors[arr])
        self._count_distance_computations(int(arr.size))
        return np.asarray(dists, dtype=np.float64)

    def _pairwise_nodes(self, nodes: list[int]) -> np.ndarray:
        """Compute the pairwise distances between graph nodes.

        Neighbour selection of algorithm 4 needs the distance between a
        candidate and every already selected neighbour.  Computing the whole
        ``(len(nodes), len(nodes))`` matrix in one go is far cheaper than scoring
        tiny batches one candidate at a time, because the numpy call overhead
        dominates for ``dim``-sized batches.  All ``len(nodes) ** 2`` distances
        are added to the ``distance_computations`` counter.

        Args:
            nodes: Node indices, all of them valid graph nodes.

        Returns:
            A symmetric ``float64`` matrix whose ``(i, j)`` entry is the distance
            between node ``nodes[i]`` and node ``nodes[j]`` according to the
            index metric; the diagonal is exact zero.

        Raises:
            ValueError: If ``nodes`` is empty.
        """
        if not nodes:
            raise ValueError("nodes must not be empty")
        idx = np.asarray(nodes, dtype=np.int64)
        vectors = np.asarray(self._vectors[idx], dtype=np.float64)
        count = int(idx.size)
        self._count_distance_computations(count * count)
        if self.metric == "ip":
            return -(vectors @ vectors.T)
        dots = vectors @ vectors.T
        if self.metric == "l2":
            sq = np.einsum("ij,ij->i", vectors, vectors)
            out = sq[:, None] + sq[None, :] - 2.0 * dots
            np.maximum(out, 0.0, out=out)
        else:  # cosine
            norms = np.linalg.norm(vectors, axis=1)
            denom = np.outer(norms, norms)
            sim = np.zeros_like(dots)
            np.divide(dots, denom, out=sim, where=denom > 0)
            out = 1.0 - sim
        np.fill_diagonal(out, 0.0)
        return out

    # ------------------------------------------------------------------
    # graph search primitives
    # ------------------------------------------------------------------
    def _search_layer(
        self,
        q: np.ndarray,
        entry_points: list[int],
        ef: int,
        layer: int,
    ) -> list[tuple[float, int]]:
        """Beam search on one layer (algorithm 2 of the HNSW paper).

        A min-heap of candidates to expand and a max-heap holding the current
        best ``ef`` nodes are maintained.  The unvisited neighbours of an
        expanded node are scored in one batched call to :meth:`_dist`.

        Args:
            q: Query vector of shape ``(dim,)``.
            entry_points: Node indices used as starting points.
            ef: Beam width (at least 1).
            layer: Layer to search on.

        Returns:
            Up to ``ef`` pairs ``(distance, node)`` sorted by ascending
            distance, ties broken by the smaller node index.
        """
        ef = int(ef)
        if ef < 1:
            ef = 1
        n = self._n
        links_all = self._links
        heappush = heapq.heappush
        heappop = heapq.heappop
        # A bytearray is markedly faster than a set for the very many
        # "has this node been scored already" probes of a beam search.
        visited = bytearray(n)
        batch: list[int] = []
        for ep in entry_points:
            node = int(ep)
            if node < 0 or node >= n or visited[node]:
                continue
            visited[node] = 1
            batch.append(node)
        if not batch:
            return []

        candidates: list[tuple[float, int]] = []
        results: list[tuple[float, int]] = []
        dists = self._dist(q, batch)
        for node, dist in zip(batch, dists.tolist()):
            heappush(candidates, (dist, node))
            heappush(results, (-dist, -node))
        held = len(results)
        while held > ef:
            heappop(results)
            held -= 1

        while candidates:
            c_dist, c_node = heappop(candidates)
            if held >= ef and c_dist > -results[0][0]:
                break
            links = links_all[c_node]
            if layer >= len(links):
                continue
            neighbour_list = links[layer]
            if not neighbour_list:
                continue
            fresh: list[int] = []
            for nb in neighbour_list:
                if not visited[nb]:
                    visited[nb] = 1
                    fresh.append(nb)
            if not fresh:
                continue
            nd = self._dist(q, fresh)
            worst = -results[0][0] if held >= ef else math.inf
            for node, dist in zip(fresh, nd.tolist()):
                if held < ef or dist < worst:
                    heappush(candidates, (dist, node))
                    heappush(results, (-dist, -node))
                    held += 1
                    if held > ef:
                        heappop(results)
                        held -= 1
                    if held >= ef:
                        worst = -results[0][0]

        out = [(-neg_dist, -neg_node) for neg_dist, neg_node in results]
        out.sort()
        return out

    def _descend(self, q: np.ndarray, entry: int, from_level: int) -> int:
        """Greedily descend from ``from_level`` down to layer 1.

        Args:
            q: Query vector of shape ``(dim,)``.
            entry: Starting node.
            from_level: Layer the descent starts at.

        Returns:
            The node reached at layer 1 (or the entry point itself when the
            graph has a single layer).
        """
        cur = int(entry)
        if from_level <= 0:
            return cur
        cur_dist = float(self._dist(q, np.asarray([cur], dtype=np.int64))[0])
        for layer in range(int(from_level), 0, -1):
            changed = True
            while changed:
                changed = False
                links = self._links[cur]
                if layer >= len(links):
                    break
                neighbour_list = links[layer]
                if not neighbour_list:
                    break
                dists = self._dist(q, neighbour_list)
                best = int(np.argmin(dists))
                best_dist = float(dists[best])
                if best_dist < cur_dist:
                    cur_dist = best_dist
                    cur = int(neighbour_list[best])
                    changed = True
        return cur

    def _select_neighbors(
        self, candidates: list[tuple[float, int]], M: int
    ) -> list[int]:
        """Select neighbours with the heuristic of algorithm 4.

        Candidates are visited from the closest to the farthest.  A candidate
        ``e`` is only kept when it is closer to the query point than to every
        already selected neighbour, which keeps the selected neighbourhood
        diverse instead of simply taking the ``M`` closest points.

        Args:
            candidates: Pairs ``(distance to the query, node)``.
            M: Maximum number of neighbours to keep.

        Returns:
            The selected node indices, closest first.

        Raises:
            ValueError: If ``M`` is not a positive integer.
        """
        max_m = _int_param("M", M, 0)
        if max_m == 0:
            return []
        ordered = [(float(dist), int(node)) for dist, node in candidates]
        ordered.sort()
        # Drop repeated nodes, keeping the first (closest) occurrence: a node
        # that is tested twice would be rejected the second time anyway.
        nodes: list[int] = []
        query_dists: list[float] = []
        seen: set[int] = set()
        for dist, node in ordered:
            if node in seen:
                continue
            seen.add(node)
            nodes.append(node)
            query_dists.append(dist)
        if not nodes:
            return []
        if max_m == 1 or len(nodes) == 1:
            return nodes[:max_m]
        # ``best[i]`` tracks the smallest distance between candidate ``i`` and
        # the candidates selected so far, so the heuristic test of algorithm 4
        # ("closer to the query than to every selected neighbour") is a single
        # comparison against it.
        pairwise = self._pairwise_nodes(nodes)
        best = np.full(len(nodes), np.inf, dtype=np.float64)
        selected: list[int] = []
        for i, node in enumerate(nodes):
            if len(selected) >= max_m:
                break
            if query_dists[i] < best[i]:
                selected.append(node)
                np.minimum(best, pairwise[i], out=best)
        return selected

    def _connect(self, node: int, neighbors: list[int], layer: int) -> None:
        """Create bidirectional links between ``node`` and ``neighbors``.

        Every neighbour gets ``node`` appended to its link list; when that list
        exceeds the layer limit (``2 * M`` on layer 0, ``M`` above) it is pruned
        again with :meth:`_select_neighbors`.

        Args:
            node: Node receiving the links.
            neighbors: Nodes to link to.
            layer: Layer the links belong to.
        """
        max_m = self.M0 if layer == 0 else self.M
        node_links = self._links[node]
        while len(node_links) <= layer:
            node_links.append([])
        own = node_links[layer]
        for nb in neighbors:
            nb_i = int(nb)
            if nb_i == node or nb_i in own:
                continue
            own.append(nb_i)
        for nb in own:
            nb_links = self._links[nb]
            if layer >= len(nb_links):
                continue
            lst = nb_links[layer]
            if node in lst:
                continue
            lst.append(node)
            if len(lst) > max_m:
                dists = self._dist(self._vectors[nb], np.asarray(lst, dtype=np.int64))
                cand = list(zip(dists.tolist(), [int(x) for x in lst]))
                kept = self._select_neighbors(cand, max_m)
                nb_links[layer] = [int(x) for x in kept]

    def _insert_one(self, vector: np.ndarray, id_: int) -> None:
        """Insert a single vector into the graph (algorithm 1).

        Args:
            vector: ``float32`` vector of shape ``(dim,)``.
            id_: Internal id of the new record.
        """
        vec = np.asarray(vector, dtype=np.float32).reshape(self.dim)
        level = self._random_level()
        node = self._new_node(vec, int(id_), level)
        entry = self._entry_point
        if entry < 0:
            self._entry_point = node
            self._max_level = level
            return

        # Greedy descent through the layers above the new node's level.
        cur = int(entry)
        cur_dist = float(self._dist(vec, np.asarray([cur], dtype=np.int64))[0])
        for layer in range(self._max_level, level, -1):
            changed = True
            while changed:
                changed = False
                links = self._links[cur]
                if layer >= len(links):
                    break
                neighbour_list = links[layer]
                if not neighbour_list:
                    break
                dists = self._dist(vec, neighbour_list)
                best = int(np.argmin(dists))
                best_dist = float(dists[best])
                if best_dist < cur_dist:
                    cur_dist = best_dist
                    cur = int(neighbour_list[best])
                    changed = True

        entry_points = [cur]
        top = min(level, self._max_level)
        for layer in range(top, -1, -1):
            found = self._search_layer(vec, entry_points, self.ef_construction, layer)
            candidates = [(dist, n) for dist, n in found if n != node]
            chosen = self._select_neighbors(candidates, self.M)
            self._connect(node, chosen, layer)
            if candidates:
                entry_points = [n for _, n in candidates]
            else:
                entry_points = [cur]

        if level > self._max_level:
            self._entry_point = node
            self._max_level = level

    # ------------------------------------------------------------------
    # mutation
    # ------------------------------------------------------------------
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """Insert a batch of vectors into the graph.

        The batch is atomic: if any id already exists (or is duplicated inside
        the batch) a ``ValueError`` is raised and nothing is inserted.  The
        result is identical to inserting the same vectors one at a time.

        Args:
            vectors: Array of shape ``(n, dim)``.
            ids: Array of shape ``(n,)`` holding unique ``int64`` ids.

        Raises:
            ValueError: If the shapes are wrong or an id already exists.
        """
        vec, id_arr = self._check_add_inputs(vectors, ids)
        n = int(vec.shape[0])
        if n == 0:
            return
        seen: set[int] = set()
        for raw in id_arr.tolist():
            id_ = int(raw)
            if id_ in seen:
                raise ValueError(f"duplicate id: {id_}")
            node = self._id_to_node.get(id_)
            if node is not None and not bool(self._deleted[node]):
                raise ValueError(f"duplicate id: {id_}")
            seen.add(id_)
        for offset in range(n):
            self._insert_one(vec[offset], int(id_arr[offset]))

    def remove(self, ids: np.ndarray) -> int:
        """Delete ids using tombstones.

        The node stays in the graph so that routing keeps working, but it is
        never returned by :meth:`search`.

        Args:
            ids: Array of ids to delete.  Unknown ids are ignored.

        Returns:
            The number of ids that were actually removed.
        """
        id_arr = self._check_ids(ids)
        removed = 0
        for raw in id_arr.tolist():
            id_ = int(raw)
            node = self._id_to_node.get(id_)
            if node is None or bool(self._deleted[node]):
                continue
            self._deleted[node] = True
            self._live -= 1
            self._id_to_node.pop(id_, None)
            removed += 1
        if removed and self._entry_point >= 0 and bool(self._deleted[self._entry_point]):
            self._repair_entry_point()
        return removed

    def _repair_entry_point(self) -> None:
        """Pick a live node as the new entry point.

        The live node with the highest level is chosen, so the entry point
        stays as high in the hierarchy as possible.
        """
        live = np.nonzero(~self._deleted[: self._n])[0]
        if live.size == 0:
            self._entry_point = -1
            self._max_level = -1
            return
        best = int(live[int(np.argmax(self._levels[live]))])
        self._entry_point = best
        self._max_level = int(self._levels[best])

    def compact(self) -> None:
        """Rebuild the whole graph from the remaining live vectors.

        Intended to be called once the tombstone ratio exceeds 30%, which is
        when routing starts to suffer from the deleted nodes.
        """
        if self._live == self._n:
            return
        n = self._n
        live = np.nonzero(~self._deleted[:n])[0]
        vectors = [self._vectors[int(i)].copy() for i in live.tolist()]
        ids = [int(self._ids[int(i)]) for i in live.tolist()]
        self._capacity = 0
        self._n = 0
        self._live = 0
        self._vectors = np.empty((0, self.dim), dtype=np.float32)
        self._ids = np.empty(0, dtype=np.int64)
        self._deleted = np.empty(0, dtype=bool)
        self._levels = np.empty(0, dtype=np.int32)
        self._links = []
        self._id_to_node = {}
        self._entry_point = -1
        self._max_level = -1
        for vector, id_ in zip(vectors, ids):
            self._insert_one(vector, id_)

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
        """Return the approximate ``k`` nearest neighbours of each query.

        Args:
            queries: Array of shape ``(m, dim)`` (a ``(dim,)`` vector is
                treated as a single query).
            k: Number of neighbours per query.
            allowed: Optional set of internal ids to restrict the result to.
                ``None`` means "no restriction"; an empty set yields a fully
                padded result; unknown ids are ignored.
            **params: ``ef`` overrides :attr:`ef_search`; the beam width really
                used is ``max(ef, k)``.  Other keys are ignored.

        Returns:
            A tuple ``(ids, dists)`` of two ``(m, k)`` arrays ordered by
            ascending distance, padded with ``-1`` / ``np.inf``.

        Raises:
            ValueError: If the queries, ``k`` or ``ef`` are invalid.
        """
        Q = self._check_queries(queries)
        k = self._check_k(k)
        m = int(Q.shape[0])
        ef_param = params.get("ef", None)
        if ef_param is None:
            ef_base = self.ef_search
        else:
            ef_base = _int_param("ef", ef_param, 1)
        ef = max(ef_base, k)

        out_ids = np.full((m, k), -1, dtype=np.int64)
        out_dists = np.full((m, k), np.inf, dtype=np.float64)
        if k == 0:
            return out_ids, out_dists

        allowed_set: set[int] | None
        if allowed is None:
            allowed_set = None
        else:
            try:
                allowed_set = {int(i) for i in allowed}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"allowed must be a set of integers: {exc}") from exc
            if not allowed_set:
                return out_ids, out_dists
        if self._live == 0 or self._entry_point < 0:
            return out_ids, out_dists

        for row in range(m):
            hits = self._search_one(Q[row], k, ef, allowed_set)
            for col, (dist, id_) in enumerate(hits[:k]):
                out_ids[row, col] = id_
                out_dists[row, col] = dist
        return out_ids, out_dists

    def _search_one(
        self,
        q: np.ndarray,
        k: int,
        ef: int,
        allowed: set[int] | None,
    ) -> list[tuple[float, int]]:
        """Search one query and return up to ``k`` ``(distance, id)`` pairs.

        Args:
            q: Query vector of shape ``(dim,)``.
            k: Number of results wanted.
            ef: Effective beam width, already at least ``k``.
            allowed: Optional whitelist of internal ids.

        Returns:
            Pairs ``(distance, id)`` sorted by ascending distance.
        """
        if self._live <= 0 or self._entry_point < 0:
            return []
        entry = self._descend(q, self._entry_point, self._max_level)
        if allowed is None:
            found = self._search_layer(q, [entry], ef, 0)
            hits: list[tuple[float, int]] = []
            for dist, node in found:
                if bool(self._deleted[node]):
                    continue
                hits.append((dist, int(self._ids[node])))
                if len(hits) >= k:
                    break
            return hits
        return self._search_filtered(q, k, ef, allowed, entry=entry)

    def _search_filtered(
        self,
        q: np.ndarray,
        k: int,
        ef: int,
        allowed: set[int],
        entry: int | None = None,
    ) -> list[tuple[float, int]]:
        """Filtered search for a single query.

        When the allowed set holds less than 5% of the live vectors the search
        degenerates to an exact brute-force scan over those vectors.  Otherwise
        the graph is searched normally: nodes outside ``allowed`` (and
        tombstones) still take part in routing but are dropped from the result,
        and ``ef`` is doubled until ``k`` results are found or the whole graph
        has been explored.

        Args:
            q: Query vector of shape ``(dim,)``.
            k: Number of results wanted.
            ef: Initial beam width, already at least ``k``.
            allowed: Whitelist of internal ids.
            entry: Node to start the graph search from; computed when omitted.

        Returns:
            Up to ``k`` pairs ``(distance, id)`` sorted by ascending distance.
        """
        if k <= 0 or not allowed or self._live <= 0:
            return []
        nodes: list[int] = []
        for id_ in allowed:
            node = self._id_to_node.get(int(id_))
            if node is None or bool(self._deleted[node]):
                continue
            nodes.append(node)
        if not nodes:
            return []
        nodes.sort()

        if len(nodes) < _BRUTE_FORCE_RATIO * self._live:
            dists = self._dist(q, np.asarray(nodes, dtype=np.int64))
            take = min(k, len(nodes))
            idx, vals = top_k(dists, take)
            return [
                (float(val), int(self._ids[nodes[int(i)]]))
                for i, val in zip(idx.tolist(), vals.tolist())
            ]

        start = entry
        if start is None or start < 0 or start >= self._n:
            start = self._descend(q, self._entry_point, self._max_level)
        ef_try = max(int(ef), int(k), 1)
        n_nodes = self._n
        while True:
            found = self._search_layer(q, [start], ef_try, 0)
            hits: list[tuple[float, int]] = []
            for dist, node in found:
                if bool(self._deleted[node]):
                    continue
                id_ = int(self._ids[node])
                if id_ not in allowed:
                    continue
                hits.append((dist, id_))
                if len(hits) >= k:
                    break
            if len(hits) >= k or ef_try >= n_nodes:
                return hits
            nxt = ef_try * 2
            if nxt <= ef_try:
                return hits
            ef_try = min(nxt, n_nodes)

    # ------------------------------------------------------------------
    # container protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """Return the number of live (non-deleted) vectors."""
        return self._live

    def __contains__(self, id_: int) -> bool:
        """Return whether ``id_`` is a live id in this index.

        Args:
            id_: Candidate id.

        Returns:
            ``True`` if the id is present and not deleted.
        """
        try:
            key = int(id_)
        except (TypeError, ValueError):
            return False
        node = self._id_to_node.get(key)
        return node is not None and not bool(self._deleted[node])

    # ------------------------------------------------------------------
    # serialization
    # ------------------------------------------------------------------
    def _rng_state_words(self) -> np.ndarray:
        """Serialize the random level generator state into 64-bit words.

        Returns:
            A ``uint64`` array holding the state, the increment and the cached
            ``has_uint32`` / ``uinteger`` entries of the bit generator.
        """
        try:
            state = self._rng.bit_generator.state
            inner = state["state"]
            st = int(inner["state"])
            inc = int(inner["inc"])
        except (AttributeError, KeyError, TypeError):  # pragma: no cover
            return np.zeros(6, dtype=np.uint64)
        words = [
            st & _UINT64_MASK,
            (st >> 64) & _UINT64_MASK,
            inc & _UINT64_MASK,
            (inc >> 64) & _UINT64_MASK,
            int(state.get("has_uint32", 0)) & _UINT64_MASK,
            int(state.get("uinteger", 0)) & _UINT64_MASK,
        ]
        return np.array(words, dtype=np.uint64)

    def _restore_rng_state(self, words: np.ndarray) -> None:
        """Restore a generator state saved by :meth:`_rng_state_words`.

        Args:
            words: ``uint64`` array produced by :meth:`_rng_state_words`.
        """
        arr = np.asarray(words, dtype=np.uint64).reshape(-1)
        if arr.size < 6:
            return
        values = [int(x) for x in arr[:6].tolist()]
        state = values[0] | (values[1] << 64)
        inc = values[2] | (values[3] << 64)
        try:
            bitgen = np.random.PCG64()
            bitgen.state = {
                "bit_generator": "PCG64",
                "state": {"state": state, "inc": inc},
                "has_uint32": int(values[4]),
                "uinteger": int(values[5]),
            }
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return
        self._rng = np.random.Generator(bitgen)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Export the complete graph state.

        Returns:
            A dictionary holding the scalar configuration plus the node
            vectors, ids, tombstone flags, levels, entry point and the edge
            list (edges are stored in a deterministic order so that the
            rebuild returns bit-identical search results).
        """
        state = self._config_state()
        n = self._n
        state["M"] = np.array(self.M, dtype=np.int64)
        state["ef_construction"] = np.array(self.ef_construction, dtype=np.int64)
        state["ef_search"] = np.array(self.ef_search, dtype=np.int64)
        state["seed"] = np.array(self.seed, dtype=np.int64)
        state["vectors"] = self._vectors[:n].copy()
        state["ids"] = self._ids[:n].copy()
        state["deleted"] = self._deleted[:n].copy()
        state["levels"] = self._levels[:n].astype(np.int64).copy()
        state["entry_point"] = np.array(self._entry_point, dtype=np.int64)
        state["max_level"] = np.array(self._max_level, dtype=np.int64)
        state["live"] = np.array(self._live, dtype=np.int64)
        state["rng_state"] = self._rng_state_words()

        flat_links = [lst for node in range(n) for lst in self._links[node]]
        counts = np.fromiter(
            (len(lst) for lst in flat_links), dtype=np.int64, count=len(flat_links)
        )
        total = int(counts.sum())
        srcs = np.repeat(
            np.fromiter(
                (node for node in range(n) for _ in self._links[node]),
                dtype=np.int64,
                count=len(flat_links),
            ),
            counts,
        )
        layers = np.repeat(
            np.fromiter(
                (
                    layer
                    for node in range(n)
                    for layer in range(len(self._links[node]))
                ),
                dtype=np.int32,
                count=len(flat_links),
            ),
            counts,
        )
        state["edge_src"] = srcs
        state["edge_layer"] = layers
        state["edge_dst"] = np.fromiter(
            chain.from_iterable(flat_links), dtype=np.int64, count=total
        )
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "HNSWIndex":
        """Rebuild an :class:`HNSWIndex` from :meth:`state_dict` output.

        Args:
            state: State dictionary previously produced by :meth:`state_dict`.

        Returns:
            A new :class:`HNSWIndex` that answers queries exactly like the
            original.

        Raises:
            ValueError: If required keys are missing or inconsistent.
        """
        dim = cls._scalar_int(state, "dim")
        metric = cls._scalar_str(state, "metric")
        M = cls._scalar_int(state, "M") if "M" in state else 16
        ef_construction = (
            cls._scalar_int(state, "ef_construction")
            if "ef_construction" in state
            else 200
        )
        ef_search = cls._scalar_int(state, "ef_search") if "ef_search" in state else 50
        seed = cls._scalar_int(state, "seed") if "seed" in state else 0
        index = cls(
            dim=dim,
            metric=metric,
            M=M,
            ef_construction=ef_construction,
            ef_search=ef_search,
            seed=seed,
        )
        for key in ("vectors", "ids", "deleted", "levels"):
            if key not in state:
                raise ValueError(f"index state is missing {key!r}")
        vectors = np.asarray(state["vectors"], dtype=np.float32)
        if vectors.ndim == 1:
            vectors = (
                vectors.reshape(-1, dim)
                if vectors.size == 0
                else vectors.reshape(1, dim)
            )
        if vectors.ndim != 2 or vectors.shape[1] != dim:
            raise ValueError(
                f"index state vectors must have shape (n, {dim}), got {vectors.shape}"
            )
        n = int(vectors.shape[0])
        ids = np.asarray(state["ids"], dtype=np.int64).reshape(-1)
        deleted = np.asarray(state["deleted"], dtype=bool).reshape(-1)
        levels = np.asarray(state["levels"], dtype=np.int64).reshape(-1)
        if ids.shape[0] != n or deleted.shape[0] != n or levels.shape[0] != n:
            raise ValueError("index state arrays have inconsistent lengths")
        if n and int(levels.min()) < 0:
            raise ValueError("index state levels must be non-negative")

        index._grow(n)
        if n:
            index._vectors[:n] = vectors
            index._ids[:n] = ids
            index._deleted[:n] = deleted
            index._levels[:n] = levels.astype(np.int32)
        index._n = n
        index._live = int(np.count_nonzero(~deleted)) if n else 0
        index._links = [
            [[] for _ in range(int(level) + 1)] for level in levels.tolist()
        ]

        srcs = np.asarray(state.get("edge_src", np.empty(0)), dtype=np.int64).reshape(-1)
        layers = np.asarray(state.get("edge_layer", np.empty(0)), dtype=np.int64).reshape(-1)
        dsts = np.asarray(state.get("edge_dst", np.empty(0)), dtype=np.int64).reshape(-1)
        if not (srcs.shape[0] == layers.shape[0] == dsts.shape[0]):
            raise ValueError("index state edge arrays have inconsistent lengths")
        for src, layer, dst in zip(srcs.tolist(), layers.tolist(), dsts.tolist()):
            if not (0 <= src < n) or not (0 <= dst < n):
                raise ValueError("index state contains an out-of-range edge")
            if layer < 0 or layer >= len(index._links[src]):
                raise ValueError("index state contains an out-of-range edge layer")
            index._links[src][layer].append(int(dst))

        index._entry_point = (
            cls._scalar_int(state, "entry_point") if "entry_point" in state else -1
        )
        if index._entry_point >= n or index._entry_point < -1:
            raise ValueError("index state has an invalid entry point")
        index._max_level = (
            cls._scalar_int(state, "max_level") if "max_level" in state else -1
        )
        index._id_to_node = {
            int(id_): node
            for node, id_ in enumerate(ids.tolist())
            if not bool(deleted[node])
        }
        if index._entry_point < 0 or bool(deleted[index._entry_point]):
            index._repair_entry_point()
        elif index._max_level > int(index._levels[index._entry_point]):
            index._max_level = int(index._levels[index._entry_point])
        elif index._max_level < 0:
            index._max_level = int(index._levels[index._entry_point])
        if "rng_state" in state:
            index._restore_rng_state(np.asarray(state["rng_state"]))
        return index

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def memory_bytes(self) -> dict[str, int]:
        """Return the number of bytes used by the index buffers.

        Returns:
            A dictionary with the keys ``"vectors"``, ``"ids"``, ``"levels"``
            and ``"edges"``.
        """
        edges = sum(
            len(lst) for node in range(self._n) for lst in self._links[node]
        )
        return {
            "vectors": int(self._vectors.nbytes),
            "ids": int(self._ids.nbytes),
            "levels": int(self._levels.nbytes),
            "edges": int(edges * 8),
        }
