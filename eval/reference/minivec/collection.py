"""Collection: string ids, metadata, filtering and durability on top of an index."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .filter import compile_filter
from .index import BaseIndex, FlatIndex, create_index, index_class
from .storage import WriteAheadLog, load_snapshot, save_snapshot


@dataclass(frozen=True)
class Hit:
    """One search result."""

    id: str
    distance: float
    metadata: dict | None
    vector: np.ndarray | None = None


class Collection:
    """A named set of vectors with metadata."""

    def __init__(self, name: str, dim: int, metric: str = "l2", index_type: str = "flat",
                 index_params: dict | None = None, path: str | Path | None = None) -> None:
        self._setup(name, dim, metric, index_type, index_params, path)
        if self.path is not None:
            if (self.path / "config.json").exists():
                raise ValueError(f"a collection already exists at {self.path}")
            self.path.mkdir(parents=True, exist_ok=True)
            (self.path / "config.json").write_text(json.dumps(self._config()), encoding="utf-8")
            self._wal = WriteAheadLog(self.path / "wal.log")

    def _setup(self, name: str, dim: int, metric: str, index_type: str,
               index_params: dict | None, path: str | Path | None) -> None:
        self.name = name
        self.dim = int(dim)
        self.metric = metric
        self.index_type = index_type
        self.index_params = dict(index_params or {})
        self.path = Path(path) if path is not None else None
        index_class(index_type)
        self._final = create_index(index_type, self.dim, metric, **self.index_params)
        self._trained = index_type != "ivfpq"
        self._index: BaseIndex = self._final if self._trained else FlatIndex(self.dim, "l2" if metric == "l2" else metric)
        self._str2int: dict[str, int] = {}
        self._int2str: dict[int, str] = {}
        self._meta: dict[int, dict | None] = {}
        self._vecs: dict[int, np.ndarray] = {}
        self._next_id = 0
        self._wal: WriteAheadLog | None = None
        self._closed = False

    def _config(self) -> dict:
        return {"name": self.name, "dim": self.dim, "metric": self.metric,
                "index_type": self.index_type, "index_params": self.index_params}

    @classmethod
    def open(cls, path: str | Path) -> "Collection":
        """Restore a collection from its directory (snapshot + WAL replay)."""
        path = Path(path)
        cfg_file = path / "config.json"
        if not cfg_file.exists():
            raise KeyError(f"no collection at {path}")
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        self = cls.__new__(cls)
        self._setup(cfg["name"], cfg["dim"], cfg["metric"], cfg["index_type"], cfg["index_params"], path)
        snap_seq = 0
        snap = load_snapshot(path)
        if snap is not None:
            arrays, meta = snap
            snap_seq = int(meta["wal_seq"])
            state = {k[len("index."):]: v for k, v in arrays.items() if k.startswith("index.")}
            self._trained = bool(meta["trained"])
            if self._trained:
                self._final = index_class(self.index_type).from_state_dict(state)
                self._index = self._final
            else:
                self._index = FlatIndex.from_state_dict(state)
            int_ids = arrays["int_ids"].tolist()
            for i, s, m, v in zip(int_ids, meta["str_ids"], meta["metadatas"], arrays["vectors"]):
                self._str2int[s] = i
                self._int2str[i] = s
                self._meta[i] = m
                self._vecs[i] = np.array(v, dtype=np.float32)
            self._next_id = int(meta["next_id"])
        self._wal = WriteAheadLog(path / "wal.log")
        for _, op in self._wal.replay(after_seq=snap_seq):
            self._apply(op)
        self._wal.set_floor(snap_seq)
        return self

    # ---- write path ---------------------------------------------------
    def _next_internal_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1

    def _validate(self, ids: list[str], vectors: np.ndarray,
                  metadatas: list[dict | None] | None) -> tuple[list[str], np.ndarray, list[dict | None]]:
        ids = list(ids)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1 and len(ids) == 1:
            vectors = vectors[None, :]
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (n, {self.dim})")
        if vectors.shape[0] != len(ids):
            raise ValueError("ids and vectors length mismatch")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must be finite")
        if any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("ids must be non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in batch")
        if metadatas is None:
            metadatas = [None] * len(ids)
        metadatas = list(metadatas)
        if len(metadatas) != len(ids):
            raise ValueError("ids and metadatas length mismatch")
        for m in metadatas:
            if m is not None and not isinstance(m, dict):
                raise ValueError("metadata must be a dict or None")
        try:
            metadatas = json.loads(json.dumps(metadatas))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata must be JSON-serializable: {exc}") from exc
        return ids, vectors, metadatas

    def _log(self, op: dict) -> None:
        if self._wal is not None:
            self._wal.append(op)

    def _apply(self, op: dict) -> None:
        kind = op["op"]
        if kind in ("delete", "upsert"):
            gone = [self._str2int[s] for s in op["ids"] if s in self._str2int]
            if gone:
                self._index.remove(np.array(gone, dtype=np.int64))
                for i in gone:
                    del self._str2int[self._int2str.pop(i)]
                    del self._meta[i]
                    del self._vecs[i]
        if kind in ("add", "upsert") and op["ids"]:
            vectors = np.asarray(op["vectors"], dtype=np.float32)
            new = [self._next_internal_id() for _ in op["ids"]]
            self._index.add(vectors, np.array(new, dtype=np.int64))
            for i, s, m, v in zip(new, op["ids"], op["metadatas"], vectors):
                self._str2int[s] = i
                self._int2str[i] = s
                self._meta[i] = m
                self._vecs[i] = v.copy()

    def add(self, ids: list[str], vectors: np.ndarray,
            metadatas: list[dict | None] | None = None) -> None:
        """Insert new records; the whole batch is rejected if any id exists."""
        ids, vectors, metadatas = self._validate(ids, vectors, metadatas)
        for s in ids:
            if s in self._str2int:
                raise ValueError(f"id already exists: {s}")
        op = {"op": "add", "ids": ids, "vectors": vectors, "metadatas": metadatas}
        self._log(op)
        self._apply(op)

    def upsert(self, ids: list[str], vectors: np.ndarray,
               metadatas: list[dict | None] | None = None) -> None:
        """Insert records, replacing any that already exist."""
        ids, vectors, metadatas = self._validate(ids, vectors, metadatas)
        op = {"op": "upsert", "ids": ids, "vectors": vectors, "metadatas": metadatas}
        self._log(op)
        self._apply(op)

    def delete(self, ids: list[str] | None = None, filter: dict | None = None) -> int:
        """Delete by ids or by filter (exactly one must be given); returns the count."""
        if (ids is None) == (filter is None):
            raise ValueError("give exactly one of ids or filter")
        if ids is None:
            targets = [self._int2str[i] for i in sorted(self._allowed_ids(filter or {}))]
        else:
            targets = list(dict.fromkeys(s for s in ids if s in self._str2int))
        if targets:
            op = {"op": "delete", "ids": targets}
            self._log(op)
            self._apply(op)
        return len(targets)

    # ---- read path ----------------------------------------------------
    def _allowed_ids(self, filter: dict) -> set[int]:
        pred = compile_filter(filter)
        return {i for i, m in self._meta.items() if pred(m if m is not None else {})}

    def get(self, ids: list[str], include_vectors: bool = False) -> list[Hit | None]:
        """Fetch records by id; missing ids give None."""
        out: list[Hit | None] = []
        for s in ids:
            i = self._str2int.get(s)
            if i is None:
                out.append(None)
            else:
                out.append(Hit(s, 0.0, copy.deepcopy(self._meta[i]),
                               self._vecs[i].copy() if include_vectors else None))
        return out

    def query(self, vectors: np.ndarray, k: int = 10, filter: dict | None = None,
              include_vectors: bool = False, **search_params: object) -> list[list[Hit]]:
        """Nearest-neighbour search, optionally restricted by a metadata filter."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"query vectors must have dimension {self.dim}")
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        allowed = self._allowed_ids(filter) if filter else None
        if allowed is not None and not allowed:
            return [[] for _ in range(vectors.shape[0])]
        if not self._trained:
            search_params = {}
        ids, dists = self._index.search(vectors, k, allowed, **search_params)
        results: list[list[Hit]] = []
        for row_ids, row_d in zip(ids.tolist(), dists.tolist()):
            hits = []
            for i, d in zip(row_ids, row_d):
                if i < 0:
                    continue
                hits.append(Hit(self._int2str[i], float(d), copy.deepcopy(self._meta[i]),
                                self._vecs[i].copy() if include_vectors else None))
            results.append(hits)
        return results

    def count(self, filter: dict | None = None) -> int:
        """Number of records matching the filter (all when omitted)."""
        return len(self._allowed_ids(filter)) if filter else len(self._str2int)

    def train(self, sample: np.ndarray | None = None) -> None:
        """Train an IVF-PQ index (no-op for other index types)."""
        if self.index_type != "ivfpq":
            return
        ids = np.array(sorted(self._vecs), dtype=np.int64)
        data = (np.stack([self._vecs[int(i)] for i in ids]) if ids.shape[0]
                else np.empty((0, self.dim), dtype=np.float32))
        fresh = create_index("ivfpq", self.dim, self.metric, **self.index_params)
        fresh.train(np.asarray(sample, dtype=np.float32) if sample is not None else data)  # type: ignore[attr-defined]
        if ids.shape[0]:
            fresh.add(data, ids)
        self._final = fresh
        self._index = fresh
        self._trained = True
        if self.path is not None:
            self.flush()

    def info(self) -> dict:
        """Describe the collection."""
        return {**self._config(), "count": len(self._str2int)}

    # ---- durability ---------------------------------------------------
    def flush(self) -> None:
        """Write a snapshot and clear the WAL."""
        if self.path is None or self._wal is None:
            return
        int_ids = sorted(self._vecs)
        arrays = {f"index.{k}": v for k, v in self._index.state_dict().items()}
        arrays["int_ids"] = np.array(int_ids, dtype=np.int64)
        arrays["vectors"] = (np.stack([self._vecs[i] for i in int_ids]) if int_ids
                             else np.empty((0, self.dim), dtype=np.float32))
        meta = {
            "wal_seq": self._wal.last_seq,
            "str_ids": [self._int2str[i] for i in int_ids],
            "metadatas": [self._meta[i] for i in int_ids],
            "next_id": self._next_id,
            "trained": self._trained,
        }
        save_snapshot(self.path, arrays, meta)
        self._wal.reset()

    def close(self) -> None:
        """Flush and release file handles."""
        if self._closed:
            return
        self.flush()
        if self._wal is not None:
            self._wal.close()
        self._closed = True
