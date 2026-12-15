"""IVF-PQ index: coarse k-means partitioning plus product-quantized residuals."""
from __future__ import annotations

import numpy as np

from ..distance import l2_squared, normalize
from ..topk import top_k
from .base import BaseIndex
from .kmeans import assign, kmeans
from .pq import ProductQuantizer


class IVFPQIndex(BaseIndex):
    """Inverted file with PQ-compressed residuals and optional exact re-ranking."""

    def __init__(self, dim: int, metric: str = "l2", nlist: int = 64, m: int = 8, nbits: int = 8,
                 nprobe: int = 8, keep_raw: bool = True, seed: int = 0) -> None:
        super().__init__(dim, metric)
        if metric == "ip":
            raise ValueError("IVFPQIndex does not support the 'ip' metric")
        if nlist <= 0 or nprobe <= 0:
            raise ValueError("nlist and nprobe must be positive")
        self.nlist, self.nprobe = int(nlist), int(nprobe)
        self.keep_raw, self.seed = bool(keep_raw), int(seed)
        self.pq = ProductQuantizer(dim, m, nbits)
        self.centroids: np.ndarray | None = None
        self._list_ids = [np.empty(0, dtype=np.int64) for _ in range(self.nlist)]
        self._list_codes = [np.empty((0, self.pq.m), dtype=np.uint8) for _ in range(self.nlist)]
        self._where: dict[int, int] = {}
        self._raw: dict[int, np.ndarray] = {}

    @property
    def is_trained(self) -> bool:
        """Whether train() has been called."""
        return self.centroids is not None

    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return normalize(X) if self.metric == "cosine" else X

    def train(self, X: np.ndarray) -> None:
        """Fit coarse centroids, then fit the PQ on residuals."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim})")
        if X.shape[0] < max(self.nlist, self.pq.ksub):
            raise ValueError("not enough training vectors")
        X = self._prep(X)
        self.centroids, labels = kmeans(X, self.nlist, seed=self.seed)
        self.pq.train(X - self.centroids[labels], seed=self.seed)

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        if self.centroids is None:
            raise RuntimeError("index is not trained")
        vectors, ids = self._check_batch(vectors, ids)
        X = self._prep(vectors)
        labels = assign(X, self.centroids)
        codes = self.pq.encode(X - self.centroids[labels])
        for lst in np.unique(labels).tolist():
            sel = labels == lst
            self._list_ids[lst] = np.concatenate([self._list_ids[lst], ids[sel]])
            self._list_codes[lst] = np.concatenate([self._list_codes[lst], codes[sel]])
        for j, i in enumerate(ids.tolist()):
            self._where[i] = int(labels[j])
            if self.keep_raw:
                self._raw[i] = X[j].copy()

    def remove(self, ids: np.ndarray) -> int:
        by_list: dict[int, list[int]] = {}
        for i in np.asarray(ids, dtype=np.int64).reshape(-1).tolist():
            lst = self._where.pop(i, None)
            if lst is None:
                continue
            by_list.setdefault(lst, []).append(i)
            self._raw.pop(i, None)
        for lst, gone in by_list.items():
            keep = ~np.isin(self._list_ids[lst], gone)
            self._list_ids[lst] = self._list_ids[lst][keep]
            self._list_codes[lst] = self._list_codes[lst][keep]
        return sum(len(v) for v in by_list.values())

    def _probe(self, q: np.ndarray, nprobe: int) -> np.ndarray:
        assert self.centroids is not None
        d = l2_squared(q, self.centroids)
        self._stats["distance_computations"] += self.nlist
        return top_k(d, min(nprobe, self.nlist))[0]

    def _search_one(self, q: np.ndarray, k: int, nprobe: int, rerank: int,
                    allowed: set[int] | None) -> tuple[np.ndarray, np.ndarray]:
        assert self.centroids is not None
        all_ids, all_d = [], []
        for lst in self._probe(q, nprobe).tolist():
            ids = self._list_ids[lst]
            codes = self._list_codes[lst]
            if allowed is not None and ids.shape[0]:
                mask = np.fromiter((i in allowed for i in ids.tolist()), dtype=bool, count=ids.shape[0])
                ids, codes = ids[mask], codes[mask]
            if ids.shape[0] == 0:
                continue
            table = self.pq.adc_table(q - self.centroids[lst])
            all_d.append(self.pq.adc_distances(table, codes))
            all_ids.append(ids)
            self._stats["distance_computations"] += int(ids.shape[0])
        if not all_ids:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        ids = np.concatenate(all_ids)
        d = np.concatenate(all_d)
        take = k * rerank if rerank > 0 else k
        idx, dd = top_k(d, take)
        ids = ids[idx]
        if rerank > 0:
            raw = np.stack([self._raw[int(i)] for i in ids])
            exact = l2_squared(q, raw)
            self._stats["distance_computations"] += int(ids.shape[0])
            idx, dd = top_k(exact, k)
            ids = ids[idx]
        if self.metric == "cosine":
            dd = dd / 2.0
        return ids, dd.astype(np.float32)

    def search(self, queries: np.ndarray, k: int, allowed: set[int] | None = None,
               **params: object) -> tuple[np.ndarray, np.ndarray]:
        if self.centroids is None:
            raise RuntimeError("index is not trained")
        queries = self._prep(self._check_queries(queries))
        if k <= 0:
            raise ValueError("k must be positive")
        nprobe = int(params.get("nprobe", self.nprobe))  # type: ignore[arg-type]
        rerank = int(params.get("rerank", 0))  # type: ignore[arg-type]
        if rerank > 0 and not self.keep_raw:
            raise ValueError("rerank requires keep_raw=True")
        m = queries.shape[0]
        out_ids = np.full((m, k), -1, dtype=np.int64)
        out_d = np.full((m, k), np.inf, dtype=np.float32)
        for r in range(m):
            ids, d = self._search_one(queries[r], k, nprobe, rerank, allowed)
            out_ids[r, : ids.shape[0]] = ids
            out_d[r, : ids.shape[0]] = d
        return out_ids, out_d

    def memory_bytes(self) -> dict[str, int]:
        """Bytes used by PQ codes, raw vectors and centroids/codebooks."""
        cent = 0 if self.centroids is None else int(self.centroids.nbytes)
        if self.pq.codebooks is not None:
            cent += int(self.pq.codebooks.nbytes)
        return {
            "codes": int(sum(c.nbytes for c in self._list_codes)),
            "raw": int(sum(v.nbytes for v in self._raw.values())),
            "centroids": cent,
        }

    def __len__(self) -> int:
        return len(self._where)

    def __contains__(self, id_: int) -> bool:
        return int(id_) in self._where

    def state_dict(self) -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {
            "dim": np.array(self.dim), "metric": np.array(self.metric), "nlist": np.array(self.nlist),
            "m": np.array(self.pq.m), "nbits": np.array(self.pq.nbits), "nprobe": np.array(self.nprobe),
            "keep_raw": np.array(self.keep_raw), "seed": np.array(self.seed),
            "trained": np.array(self.is_trained),
        }
        if self.centroids is not None and self.pq.codebooks is not None:
            state["centroids"] = self.centroids
            state["codebooks"] = self.pq.codebooks
            state["list_sizes"] = np.array([a.shape[0] for a in self._list_ids], dtype=np.int64)
            state["list_ids"] = np.concatenate(self._list_ids)
            state["list_codes"] = np.concatenate(self._list_codes)
            raw_ids = np.array(list(self._raw.keys()), dtype=np.int64)
            state["raw_ids"] = raw_ids
            state["raw"] = (np.stack(list(self._raw.values())) if raw_ids.shape[0]
                            else np.empty((0, self.dim), dtype=np.float32))
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "IVFPQIndex":
        idx = cls(int(state["dim"]), str(state["metric"]), int(state["nlist"]), int(state["m"]),
                  int(state["nbits"]), int(state["nprobe"]), bool(state["keep_raw"]), int(state["seed"]))
        if bool(state["trained"]):
            idx.centroids = np.array(state["centroids"], dtype=np.float32)
            idx.pq.codebooks = np.array(state["codebooks"], dtype=np.float32)
            pos = 0
            for lst, size in enumerate(state["list_sizes"].tolist()):
                idx._list_ids[lst] = np.array(state["list_ids"][pos: pos + size], dtype=np.int64)
                idx._list_codes[lst] = np.array(state["list_codes"][pos: pos + size], dtype=np.uint8)
                for i in idx._list_ids[lst].tolist():
                    idx._where[i] = lst
                pos += size
            for i, v in zip(state["raw_ids"].tolist(), state["raw"]):
                idx._raw[i] = np.array(v, dtype=np.float32)
        return idx
