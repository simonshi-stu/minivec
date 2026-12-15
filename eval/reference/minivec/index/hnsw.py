"""HNSW graph index (Malkov & Yashunin, 2018)."""
from __future__ import annotations

import heapq
import math

import numpy as np

from ..topk import top_k
from .base import BaseIndex


class HNSWIndex(BaseIndex):
    """Hierarchical navigable small world graph with tombstone deletes."""

    def __init__(self, dim: int, metric: str = "l2", M: int = 16, ef_construction: int = 200,
                 ef_search: int = 50, seed: int = 0) -> None:
        super().__init__(dim, metric)
        if M < 2 or ef_construction < 1 or ef_search < 1:
            raise ValueError("M must be >= 2 and ef values must be >= 1")
        self.M = int(M)
        self.M0 = 2 * int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.seed = int(seed)
        self._mL = 1.0 / math.log(self.M)
        self._rng = np.random.default_rng(seed)
        self._vecs = np.empty((0, self.dim), dtype=np.float32)
        self._node_ids: list[int] = []
        self._levels: list[int] = []
        self._nbrs: list[list[list[int]]] = []
        self._deleted: list[bool] = []
        self._id2node: dict[int, int] = {}
        self._entry = -1
        self._n_live = 0

    # ---- helpers -----------------------------------------------------
    def _random_level(self) -> int:
        u = 1.0 - float(self._rng.random())
        return int(math.floor(-math.log(u) * self._mL))

    def _dist(self, q: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        nodes = np.asarray(nodes, dtype=np.int64)
        self._stats["distance_computations"] += int(nodes.shape[0])
        return self._metric_fn(q, self._vecs[nodes])

    def _search_layer(self, q: np.ndarray, entry_points: list[int], ef: int,
                      layer: int) -> list[tuple[float, int]]:
        visited = set(entry_points)
        d0 = self._dist(q, np.array(entry_points))
        cand = [(float(d), e) for d, e in zip(d0, entry_points)]
        heapq.heapify(cand)
        res = [(-d, e) for d, e in cand]
        heapq.heapify(res)
        while len(res) > ef:
            heapq.heappop(res)
        while cand:
            dc, c = heapq.heappop(cand)
            if len(res) >= ef and dc > -res[0][0]:
                break
            nbrs = [n for n in self._nbrs[c][layer] if n not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            ds = self._dist(q, np.array(nbrs))
            for dn, n in zip(ds.tolist(), nbrs):
                if len(res) < ef or dn < -res[0][0]:
                    heapq.heappush(cand, (dn, n))
                    heapq.heappush(res, (-dn, n))
                    if len(res) > ef:
                        heapq.heappop(res)
        return sorted((-d, n) for d, n in res)

    def _select_neighbors(self, candidates: list[tuple[float, int]], M: int) -> list[int]:
        selected: list[int] = []
        for d, e in sorted(candidates):
            if len(selected) >= M:
                break
            if not selected:
                selected.append(e)
                continue
            to_sel = self._dist(self._vecs[e], np.array(selected))
            if bool(np.all(to_sel > d)):
                selected.append(e)
        return selected

    def _connect(self, node: int, neighbors: list[int], layer: int) -> None:
        self._nbrs[node][layer] = list(neighbors)
        cap = self.M0 if layer == 0 else self.M
        for nb in neighbors:
            lst = self._nbrs[nb][layer]
            if node in lst:
                continue
            lst.append(node)
            if len(lst) > cap:
                ds = self._dist(self._vecs[nb], np.array(lst))
                self._nbrs[nb][layer] = self._select_neighbors(list(zip(ds.tolist(), lst)), cap)

    def _insert_one(self, vector: np.ndarray, id_: int) -> None:
        node = len(self._node_ids)
        if node >= self._vecs.shape[0]:
            grown = np.empty((max(16, self._vecs.shape[0] * 2), self.dim), dtype=np.float32)
            grown[:node] = self._vecs[:node]
            self._vecs = grown
        self._vecs[node] = vector
        level = self._random_level()
        self._node_ids.append(id_)
        self._levels.append(level)
        self._nbrs.append([[] for _ in range(level + 1)])
        self._deleted.append(False)
        self._id2node[id_] = node
        self._n_live += 1
        if self._entry < 0:
            self._entry = node
            return
        top = self._levels[self._entry]
        eps = [self._entry]
        for layer in range(top, level, -1):
            eps = [self._search_layer(vector, eps, 1, layer)[0][1]]
        for layer in range(min(top, level), -1, -1):
            found = self._search_layer(vector, eps, self.ef_construction, layer)
            self._connect(node, self._select_neighbors(found, self.M), layer)
            eps = [n for _, n in found]
        if level > top:
            self._entry = node

    # ---- public API ---------------------------------------------------
    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors, ids = self._check_batch(vectors, ids)
        for v, i in zip(vectors, ids.tolist()):
            self._insert_one(v, i)

    def remove(self, ids: np.ndarray) -> int:
        removed = 0
        for i in np.asarray(ids, dtype=np.int64).reshape(-1).tolist():
            node = self._id2node.pop(i, None)
            if node is None:
                continue
            self._deleted[node] = True
            self._n_live -= 1
            removed += 1
        if removed and self._entry >= 0 and self._deleted[self._entry]:
            live = [n for n in range(len(self._node_ids)) if not self._deleted[n]]
            if live:
                self._entry = max(live, key=lambda n: self._levels[n])
        return removed

    def _brute(self, q: np.ndarray, k: int, nodes: list[int]) -> list[tuple[float, int]]:
        if not nodes:
            return []
        d = self._dist(q, np.array(nodes))
        idx, dd = top_k(d, k)
        return [(float(x), nodes[int(j)]) for j, x in zip(idx, dd)]

    def _search_filtered(self, q: np.ndarray, k: int, ef: int,
                         allowed: set[int] | None) -> list[tuple[float, int]]:
        total = len(self._node_ids)
        if allowed is not None:
            nodes = [self._id2node[i] for i in allowed if i in self._id2node]
            if len(nodes) < 0.05 * self._n_live or len(nodes) <= k:
                return self._brute(q, k, nodes)
            target = min(k, len(nodes))
        else:
            target = min(k, self._n_live)
        ep = self._entry
        for layer in range(self._levels[ep], 0, -1):
            ep = self._search_layer(q, [ep], 1, layer)[0][1]
        while True:
            found = self._search_layer(q, [ep], ef, 0)
            res = [(d, n) for d, n in found if not self._deleted[n]
                   and (allowed is None or self._node_ids[n] in allowed)]
            if len(res) >= target or ef >= total:
                return res[:k]
            ef = min(ef * 2, total)

    def search(self, queries: np.ndarray, k: int, allowed: set[int] | None = None,
               **params: object) -> tuple[np.ndarray, np.ndarray]:
        queries = self._check_queries(queries)
        if k <= 0:
            raise ValueError("k must be positive")
        ef = max(int(params.get("ef", self.ef_search)), k)  # type: ignore[arg-type]
        m = queries.shape[0]
        out_ids = np.full((m, k), -1, dtype=np.int64)
        out_d = np.full((m, k), np.inf, dtype=np.float32)
        if self._n_live == 0:
            return out_ids, out_d
        for r in range(m):
            res = self._search_filtered(queries[r], k, ef, allowed)
            for c, (d, n) in enumerate(res):
                out_ids[r, c] = self._node_ids[n]
                out_d[r, c] = d
        return out_ids, out_d

    def compact(self) -> None:
        """Rebuild the graph from live vectors, dropping tombstones."""
        live = [n for n in range(len(self._node_ids)) if not self._deleted[n]]
        vecs = self._vecs[live].copy()
        ids = np.array([self._node_ids[n] for n in live], dtype=np.int64)
        fresh = HNSWIndex(self.dim, self.metric, self.M, self.ef_construction, self.ef_search, self.seed)
        if ids.shape[0]:
            fresh.add(vecs, ids)
        stats = self._stats
        self.__dict__.update(fresh.__dict__)
        self._stats = stats

    def __len__(self) -> int:
        return self._n_live

    def __contains__(self, id_: int) -> bool:
        return int(id_) in self._id2node

    def state_dict(self) -> dict[str, np.ndarray]:
        n = len(self._node_ids)
        flat: list[int] = []
        offsets = [0]
        for node in range(n):
            for layer in self._nbrs[node]:
                flat.extend(layer)
                offsets.append(len(flat))
        return {
            "dim": np.array(self.dim), "metric": np.array(self.metric), "M": np.array(self.M),
            "ef_construction": np.array(self.ef_construction), "ef_search": np.array(self.ef_search),
            "seed": np.array(self.seed), "entry": np.array(self._entry),
            "vectors": self._vecs[:n].copy(),
            "node_ids": np.array(self._node_ids, dtype=np.int64),
            "levels": np.array(self._levels, dtype=np.int64),
            "deleted": np.array(self._deleted, dtype=bool),
            "nbr_data": np.array(flat, dtype=np.int64),
            "nbr_offsets": np.array(offsets, dtype=np.int64),
            "n_inserted": np.array(n),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "HNSWIndex":
        idx = cls(int(state["dim"]), str(state["metric"]), int(state["M"]),
                  int(state["ef_construction"]), int(state["ef_search"]), int(state["seed"]))
        n = int(state["n_inserted"])
        idx._vecs = np.array(state["vectors"], dtype=np.float32).reshape(n, idx.dim)
        idx._node_ids = state["node_ids"].tolist()
        idx._levels = state["levels"].tolist()
        idx._deleted = state["deleted"].tolist()
        data, offs = state["nbr_data"].tolist(), state["nbr_offsets"].tolist()
        pos = 0
        for node in range(n):
            layers = []
            for _ in range(idx._levels[node] + 1):
                layers.append(data[offs[pos]: offs[pos + 1]])
                pos += 1
            idx._nbrs.append(layers)
        idx._id2node = {i: n_ for n_, i in enumerate(idx._node_ids) if not idx._deleted[n_]}
        idx._n_live = len(idx._id2node)
        idx._entry = int(state["entry"])
        for _ in range(n):  # advance the rng so later inserts match an uninterrupted build
            idx._random_level()
        return idx
