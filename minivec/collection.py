"""Collections: string ids, metadata, CRUD and filtered search.

A :class:`Collection` owns one index (which only ever sees ``int64`` internal
ids and ``float32`` vectors) plus the mapping between user visible string ids,
internal ids and metadata dictionaries.  Filtering is resolved here: the set of
allowed internal ids is computed by scanning metadata and handed to the index.

Every mutation goes through :meth:`Collection._apply`, so the live write path
and the WAL replay path behave identically.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .filter import compile_filter, validate_filter
from .index import create_index, index_class
from .index.base import BaseIndex
from .index.flat import FlatIndex
from .storage.snapshot import _atomic_write, load_snapshot, save_snapshot
from .storage.wal import WriteAheadLog

__all__ = ["Collection", "Hit", "NAME_PATTERN", "validate_collection_name"]

#: Allowed collection names: ASCII letters, digits, underscore and hyphen.
NAME_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Name of the per-collection configuration file.
CONFIG_FILENAME = "config.json"

#: Name of the write-ahead log file inside a collection directory.
WAL_FILENAME = "wal.log"

#: Prefix of the index state arrays inside a snapshot.
_INDEX_PREFIX = "index:"

#: Prefix of the brute-force buffer state arrays inside a snapshot.
_BUFFER_PREFIX = "buffer:"

#: Version tag written into the collection configuration and snapshot metadata.
_FORMAT_VERSION = 1


def validate_collection_name(name: str) -> str:
    """Validate a collection name.

    Args:
        name: Candidate name.

    Returns:
        The validated name.

    Raises:
        ValueError: If ``name`` is not a string matching
            ``^[A-Za-z0-9_-]{1,64}$``.
    """
    if not isinstance(name, str):
        raise ValueError(
            f"collection name must be a string, got {type(name).__name__}"
        )
    if NAME_PATTERN.fullmatch(name) is None:
        raise ValueError(
            f"invalid collection name {name!r}: must match "
            "^[A-Za-z0-9_-]{1,64}$"
        )
    return name


@dataclass(frozen=True)
class Hit:
    """A single record returned by :meth:`Collection.get` or ``query``.

    Attributes:
        id: User visible string id.
        distance: Distance to the query (``0.0`` for :meth:`Collection.get`).
        metadata: Copy of the metadata dictionary, or ``None`` when the record
            was stored without metadata.
        vector: Copy of the stored vector when vectors were requested,
            otherwise ``None``.
    """

    id: str
    distance: float
    metadata: dict | None
    vector: np.ndarray | None = None


class Collection:
    """A named collection of vectors with string ids and metadata.

    Args:
        name: Collection name, ``^[A-Za-z0-9_-]{1,64}$``.
        dim: Vector dimensionality.
        metric: Distance metric (``"l2"``, ``"ip"`` or ``"cosine"``).
        index_type: One of ``"flat"``, ``"hnsw"``, ``"ivfpq"``.
        index_params: Extra keyword arguments forwarded to the index.
        path: Optional directory used for persistence.  ``None`` means the
            collection lives purely in memory and never touches the disk.

    Raises:
        ValueError: If any constructor argument is invalid.
    """

    def __init__(
        self,
        name: str,
        dim: int,
        metric: str = "l2",
        index_type: str = "flat",
        index_params: dict | None = None,
        path: str | Path | None = None,
    ) -> None:
        """Create a collection (see the class docstring)."""
        self.name: str = validate_collection_name(name)
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
            raise ValueError(f"dim must be an integer, got {dim!r}")
        if int(dim) <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if index_params is not None and not isinstance(index_params, Mapping):
            raise ValueError(
                f"index_params must be a dict or None, "
                f"got {type(index_params).__name__}"
            )
        params: dict[str, Any] = dict(index_params) if index_params else {}
        if not isinstance(index_type, str):
            raise ValueError(f"unknown index type: {index_type!r}")
        try:
            index = create_index(index_type, int(dim), metric, **params)
        except TypeError as exc:
            raise ValueError(
                f"invalid index_params for index type {index_type!r}: {exc}"
            ) from exc

        self._index: BaseIndex = index
        self.dim: int = index.dim
        self.metric: str = index.metric
        self.index_type: str = index_type
        self._index_params: dict[str, Any] = copy.deepcopy(params)
        self.path: Path | None = Path(path) if path is not None else None

        # IVF-PQ indexes have to be trained before they can hold vectors.
        # Until then every record lives in a brute-force buffer which answers
        # queries exactly; :meth:`train` migrates the buffer into the index.
        self._buffer: FlatIndex | None = None
        if index_type == "ivfpq":
            self._buffer = FlatIndex(self.dim, self.metric)

        self._str_to_int: dict[str, int] = {}
        self._int_to_str: dict[int, str] = {}
        self._metadata: dict[int, dict | None] = {}
        self._vectors: dict[int, np.ndarray] = {}
        self._next_id: int = 0
        self._wal: WriteAheadLog | None = None
        self._closed: bool = False

    # ------------------------------------------------------------------
    # identification
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"Collection(name={self.name!r}, dim={self.dim}, "
            f"metric={self.metric!r}, index_type={self.index_type!r}, "
            f"count={self.count()})"
        )

    # ------------------------------------------------------------------
    # validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _check_id_list(ids: object, what: str = "ids") -> list[str]:
        """Validate a sequence of string ids.

        Args:
            ids: Candidate sequence of ids.
            what: Name used in error messages.

        Returns:
            The ids as a list of ``str``.

        Raises:
            ValueError: If ``ids`` is a bare string or contains non-strings.
        """
        if isinstance(ids, (str, bytes)) or not isinstance(ids, Iterable):
            raise ValueError(f"{what} must be a sequence of strings")
        id_list = list(ids)
        for id_ in id_list:
            if not isinstance(id_, str):
                raise ValueError(
                    f"{what} must contain strings, got {type(id_).__name__}"
                )
        return id_list

    @staticmethod
    def _check_metadata(metadata: object) -> dict | None:
        """Validate and deep copy a metadata dictionary.

        Args:
            metadata: Metadata to validate (``None`` is allowed).

        Returns:
            A deep copy of the metadata, or ``None``.

        Raises:
            ValueError: If the metadata is not a ``dict`` or cannot be
                serialised to JSON.
        """
        if metadata is None:
            return None
        if not isinstance(metadata, dict):
            raise ValueError(
                f"metadata must be a dict or None, got {type(metadata).__name__}"
            )
        try:
            json.dumps(metadata)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata is not JSON serialisable: {exc}") from exc
        return copy.deepcopy(metadata)

    def _prepare_batch(
        self,
        ids: object,
        vectors: object,
        metadatas: object,
    ) -> tuple[list[str], np.ndarray, list[dict | None]]:
        """Validate a batch of records before writing.

        Args:
            ids: Sequence of string ids.
            vectors: Array-like of shape ``(n, dim)``; a single ``(dim,)``
                vector is accepted when exactly one id is given.
            metadatas: Sequence of metadata dicts (or ``None``) or ``None``.

        Returns:
            A tuple ``(ids, vectors, metadatas)`` with ``vectors`` a
            ``float32`` array of shape ``(n, dim)`` and ``metadatas`` deep
            copied.

        Raises:
            ValueError: If any argument is invalid or the lengths disagree.
        """
        id_list = self._check_id_list(ids)
        n = len(id_list)

        vec = np.asarray(vectors)
        if vec.dtype != np.float32:
            if not (
                np.issubdtype(vec.dtype, np.floating)
                or np.issubdtype(vec.dtype, np.integer)
            ):
                raise ValueError(
                    f"vectors must be numeric, got dtype {vec.dtype}"
                )
        if vec.ndim == 1:
            if vec.size == 0:
                vec = vec.reshape(0, self.dim)
            elif vec.shape[0] == self.dim and n == 1:
                vec = vec.reshape(1, self.dim)
            else:
                raise ValueError(
                    f"expected vectors with shape (n, {self.dim}), "
                    f"got {vec.shape} for {n} ids"
                )
        if vec.ndim != 2:
            raise ValueError(
                f"vectors must have shape (n, {self.dim}), got {vec.shape}"
            )
        if vec.shape[1] != self.dim:
            raise ValueError(
                f"expected vectors with dimension {self.dim}, got {vec.shape[1]}"
            )
        if vec.shape[0] != n:
            raise ValueError(
                f"ids length {n} does not match vectors length {vec.shape[0]}"
            )
        vec = np.array(vec, dtype=np.float32, copy=True).reshape(n, self.dim)

        if metadatas is None:
            md_list: list[dict | None] = [None] * n
        else:
            if isinstance(metadatas, (str, bytes, Mapping)) or not isinstance(
                metadatas, Iterable
            ):
                raise ValueError("metadatas must be a sequence of dicts or None")
            raw = list(metadatas)
            if len(raw) != n:
                raise ValueError(
                    f"metadatas length {len(raw)} does not match ids length {n}"
                )
            md_list = [self._check_metadata(md) for md in raw]
        return id_list, vec, md_list

    # ------------------------------------------------------------------
    # internal id allocation
    # ------------------------------------------------------------------
    def _target_index(self) -> BaseIndex:
        """Return the index that currently stores the records.

        For an IVF-PQ collection that has not been trained yet this is the
        internal brute-force buffer; otherwise it is the collection's own
        index.

        Returns:
            The :class:`~minivec.index.base.BaseIndex` holding the vectors.
        """
        if self._buffer is not None:
            return self._buffer
        return self._index

    def _next_internal_id(self) -> int:
        """Allocate the next internal id.

        Internal ids are monotonically increasing and never reused after a
        deletion, so a re-added string id becomes a brand new record.

        Returns:
            A fresh ``int`` internal id.
        """
        internal = self._next_id
        self._next_id += 1
        return internal

    # ------------------------------------------------------------------
    # write path
    # ------------------------------------------------------------------
    def _log_operation(self, op: dict) -> None:
        """Persist an operation before it is applied to memory.

        The record is appended to the write-ahead log and fsync-ed before the
        in-memory state is touched, so a crash can never acknowledge a write
        that is missing from disk.  Pure in-memory collections (``path=None``)
        have nothing to log, so this is a no-op for them.

        Args:
            op: Operation dictionary, see :meth:`_apply`.

        Raises:
            ValueError: If the operation cannot be serialised.
        """
        wal = self._ensure_wal()
        if wal is None:
            return None
        wal.append(op)
        return None

    def _ensure_wal(self) -> WriteAheadLog | None:
        """Return the write-ahead log, creating the files on first use.

        Nothing is written to disk until the first write (or :meth:`flush`), so
        a collection that is created but never used leaves no trace on disk.

        Returns:
            The :class:`~minivec.storage.wal.WriteAheadLog` of this collection,
            or ``None`` for a pure in-memory collection.

        Raises:
            ValueError: If the collection has been closed.
        """
        if self.path is None:
            return None
        if self._wal is None:
            if self._closed:
                raise ValueError("collection is closed")
            self.path.mkdir(parents=True, exist_ok=True)
            self._write_config()
            self._wal = WriteAheadLog(self.path / WAL_FILENAME)
        return self._wal

    def _write_config(self) -> None:
        """Write ``config.json`` describing this collection.

        The file is written atomically so that :class:`~minivec.db.Database`
        can discover the collection directory even after a crash.  An already
        up to date file is left alone so that reopening a collection does not
        force a rewrite.
        """
        if self.path is None:
            return
        config = {
            "version": _FORMAT_VERSION,
            "name": self.name,
            "dim": self.dim,
            "metric": self.metric,
            "index_type": self.index_type,
            "index_params": copy.deepcopy(self._index_params),
        }
        target = self.path / CONFIG_FILENAME
        if target.is_file():
            try:
                if json.loads(target.read_text(encoding="utf-8")) == config:
                    return
            except (OSError, ValueError):
                pass
        data = json.dumps(config, ensure_ascii=False, indent=2).encode("utf-8")
        _atomic_write(target, data)

    def add(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict | None] | None = None,
    ) -> None:
        """Insert new records.

        The batch is atomic: if any id already exists or is duplicated inside
        the batch, a ``ValueError`` is raised and nothing is inserted.

        Args:
            ids: String ids of the new records.
            vectors: Array of shape ``(n, dim)`` (``float32``).
            metadatas: Optional per-record metadata dictionaries.

        Raises:
            ValueError: If the arguments are invalid or an id already exists.
        """
        id_list, vec, md_list = self._prepare_batch(ids, vectors, metadatas)
        if not id_list:
            return
        seen: set[str] = set()
        for id_ in id_list:
            if id_ in self._str_to_int or id_ in seen:
                raise ValueError(f"id already exists: {id_!r}")
            seen.add(id_)
        op = {"op": "add", "ids": id_list, "vectors": vec, "metadatas": md_list}
        self._log_operation(op)
        self._apply(op)

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict | None] | None = None,
    ) -> None:
        """Insert new records and replace existing ones.

        Existing ids keep their internal id, their vector and metadata are
        replaced.

        Args:
            ids: String ids.
            vectors: Array of shape ``(n, dim)`` (``float32``).
            metadatas: Optional per-record metadata dictionaries.

        Raises:
            ValueError: If the arguments are invalid.
        """
        id_list, vec, md_list = self._prepare_batch(ids, vectors, metadatas)
        if not id_list:
            return
        op = {
            "op": "upsert",
            "ids": id_list,
            "vectors": vec,
            "metadatas": md_list,
        }
        self._log_operation(op)
        self._apply(op)

    def delete(
        self,
        ids: list[str] | None = None,
        filter: dict | None = None,
    ) -> int:
        """Delete records by id or by metadata filter.

        Exactly one of ``ids`` and ``filter`` must be given.

        Args:
            ids: String ids to delete; unknown ids are ignored.
            filter: Metadata filter expression selecting the records to delete.

        Returns:
            The number of records that were deleted.

        Raises:
            ValueError: If both or neither argument is given, or the filter is
                syntactically invalid.
        """
        if (ids is None) == (filter is None):
            raise ValueError("exactly one of 'ids' or 'filter' must be given")
        if ids is not None:
            id_list = self._check_id_list(ids)
            distinct = set(id_list)
            count = sum(1 for id_ in distinct if id_ in self._str_to_int)
            op: dict[str, Any] = {"op": "delete", "ids": id_list}
        else:
            validate_filter(filter)
            count = len(self._allowed_ids(filter))
            op = {"op": "delete", "filter": copy.deepcopy(filter)}
        self._log_operation(op)
        self._apply(op)
        return count

    # ------------------------------------------------------------------
    # read path
    # ------------------------------------------------------------------
    def get(
        self,
        ids: list[str],
        include_vectors: bool = False,
    ) -> list[Hit | None]:
        """Fetch records by id.

        Args:
            ids: String ids to look up.
            include_vectors: Also return the stored vector.

        Returns:
            A list with one entry per requested id; ``None`` where the id does
            not exist.  ``distance`` is ``0.0`` for all returned hits.

        Raises:
            ValueError: If ``ids`` is not a sequence of strings.
        """
        id_list = self._check_id_list(ids)
        out: list[Hit | None] = []
        for id_ in id_list:
            internal = self._str_to_int.get(id_)
            if internal is None:
                out.append(None)
                continue
            out.append(
                Hit(
                    id=id_,
                    distance=0.0,
                    metadata=self._export_metadata(internal),
                    vector=(
                        self._vectors[internal].copy()
                        if include_vectors and internal in self._vectors
                        else None
                    ),
                )
            )
        return out

    def _export_metadata(self, internal: int) -> dict | None:
        """Return a deep copy of the metadata of an internal record.

        Args:
            internal: Internal id.

        Returns:
            A copy of the metadata dict, or ``None`` when the record has none.
        """
        metadata = self._metadata.get(internal)
        if metadata is None:
            return None
        return copy.deepcopy(metadata)

    def query(
        self,
        vectors: np.ndarray,
        k: int = 10,
        filter: dict | None = None,
        include_vectors: bool = False,
        **search_params: Any,
    ) -> list[list[Hit]]:
        """Search for the nearest neighbours of one or more query vectors.

        Args:
            vectors: A single query of shape ``(dim,)`` or a batch of shape
                ``(m, dim)``.
            k: Maximum number of results per query.
            filter: Optional metadata filter expression.
            include_vectors: Also return the stored vectors.
            **search_params: Index specific search parameters, forwarded
                unchanged to :meth:`~minivec.index.base.BaseIndex.search`
                (``ef`` for HNSW, ``nprobe`` / ``rerank`` for IVF-PQ).

        Returns:
            A list with one list of :class:`Hit` per query.  When fewer than
            ``k`` records match, the inner list is simply shorter.

        Raises:
            ValueError: If the queries, ``k`` or the filter are invalid.
        """
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise ValueError(f"k must be an integer, got {k!r}")
        k = int(k)
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")

        Q = np.asarray(vectors)
        if Q.dtype != np.float32:
            if not (
                np.issubdtype(Q.dtype, np.floating)
                or np.issubdtype(Q.dtype, np.integer)
            ):
                raise ValueError(f"queries must be numeric, got dtype {Q.dtype}")
        if Q.size == 0:
            return []
        if Q.ndim == 1:
            if Q.shape[0] != self.dim:
                raise ValueError(
                    f"expected queries with dimension {self.dim}, got {Q.shape[0]}"
                )
            Q = Q.reshape(1, self.dim)
        if Q.ndim != 2:
            raise ValueError(
                f"queries must have shape (m, {self.dim}), got {Q.shape}"
            )
        if Q.shape[1] != self.dim:
            raise ValueError(
                f"expected queries with dimension {self.dim}, got {Q.shape[1]}"
            )
        Q = np.ascontiguousarray(Q, dtype=np.float32)

        allowed: set[int] | None = None
        if filter:
            allowed = self._allowed_ids(filter)

        ids_arr, dists_arr = self._target_index().search(
            Q, k, allowed=allowed, **search_params
        )
        m = int(ids_arr.shape[0])
        results: list[list[Hit]] = []
        for row in range(m):
            hits: list[Hit] = []
            for col in range(ids_arr.shape[1]):
                internal = int(ids_arr[row, col])
                if internal < 0:
                    continue
                id_ = self._int_to_str.get(internal)
                if id_ is None:
                    continue
                hits.append(
                    Hit(
                        id=id_,
                        distance=float(dists_arr[row, col]),
                        metadata=self._export_metadata(internal),
                        vector=(
                            self._vectors[internal].copy()
                            if include_vectors and internal in self._vectors
                            else None
                        ),
                    )
                )
            results.append(hits)
        return results

    def count(self, filter: dict | None = None) -> int:
        """Count records, optionally restricted by a metadata filter.

        Args:
            filter: Optional metadata filter expression.

        Returns:
            The number of matching records.

        Raises:
            ValueError: If the filter is syntactically invalid.
        """
        if filter is None:
            return len(self._target_index())
        return len(self._allowed_ids(filter))

    # ------------------------------------------------------------------
    # training / persistence
    # ------------------------------------------------------------------
    def train(self, sample: np.ndarray | None = None) -> None:
        """Train the index on sample data.

        Only IVF-PQ needs training; for every other index type this is a
        no-op.

        Records written before training live in an internal brute-force buffer
        which answers queries exactly; they are migrated into the IVF-PQ index
        as soon as the training finishes.  Records written afterwards go
        straight into the trained index.

        Args:
            sample: Optional training sample of shape ``(n, dim)``.  When
                ``None`` the vectors already stored in the collection are used.

        Raises:
            ValueError: If the sample is malformed or too small for the
                configured index parameters.
        """
        if self.index_type != "ivfpq":
            return None

        if sample is None:
            sample_arr = self._training_sample()
        else:
            sample_arr = self._normalise_sample(sample)

        index = self._index
        if bool(getattr(index, "is_trained", False)):
            # Retraining replaces the quantisers, so build a fresh index and
            # replay the current records into it.
            fresh = create_index(
                "ivfpq", self.dim, self.metric, **self._index_params
            )
            fresh.train(sample_arr)
            self._index = fresh
            self._buffer = None
            self._migrate_records(fresh)
            return None

        index.train(sample_arr)
        buffer = self._buffer
        self._buffer = None
        if buffer is not None and len(buffer) > 0:
            state = buffer.state_dict()
            index.add(state["vectors"], state["ids"])
        return None

    def _training_sample(self) -> np.ndarray:
        """Collect the stored vectors as a training sample.

        Returns:
            A ``float32`` array of shape ``(count, dim)`` ordered by internal
            id.
        """
        if not self._vectors:
            return np.empty((0, self.dim), dtype=np.float32)
        ids = sorted(self._vectors)
        return np.ascontiguousarray(
            np.stack([self._vectors[i] for i in ids]), dtype=np.float32
        )

    def _normalise_sample(self, sample: np.ndarray) -> np.ndarray:
        """Validate a user supplied training sample.

        Args:
            sample: Array-like of shape ``(n, dim)``.

        Returns:
            A contiguous ``float32`` array of shape ``(n, dim)``.

        Raises:
            ValueError: If the sample is not a numeric matrix of the right
                dimensionality.
        """
        arr = np.asarray(sample)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"sample must be numeric, got dtype {arr.dtype}")
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(
                    f"expected sample with dimension {self.dim}, got {arr.shape[0]}"
                )
            arr = arr.reshape(1, self.dim)
        if arr.ndim != 2:
            raise ValueError(
                f"sample must have shape (n, {self.dim}), got {arr.shape}"
            )
        if arr.shape[1] != self.dim:
            raise ValueError(
                f"expected sample with dimension {self.dim}, got {arr.shape[1]}"
            )
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _migrate_records(self, index: BaseIndex) -> None:
        """Insert every stored record into ``index``.

        Args:
            index: A freshly created, already trained index.
        """
        if not self._vectors:
            return
        ids = sorted(self._vectors)
        vectors = np.ascontiguousarray(
            np.stack([self._vectors[i] for i in ids]), dtype=np.float32
        )
        index.add(vectors, np.asarray(ids, dtype=np.int64))

    def flush(self) -> None:
        """Persist the collection (snapshot) and reset the write-ahead log.

        The snapshot records the last write-ahead log sequence number it
        contains; the log is emptied afterwards so that recovery only has to
        replay the writes that happened since.  Pure in-memory collections
        have nothing to persist, so this is a no-op for them.

        Raises:
            ValueError: If the snapshot cannot be serialised.
            OSError: If the snapshot cannot be written.
        """
        if self.path is None:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        self._write_config()
        wal_seq = self._wal.last_seq if self._wal is not None else 0
        arrays, meta = self._snapshot_state(wal_seq)
        save_snapshot(self.path, arrays, meta)
        if self._wal is not None:
            self._wal.reset()
        return

    def _snapshot_state(self, wal_seq: int) -> tuple[dict[str, np.ndarray], dict]:
        """Collect everything that has to be persisted.

        Args:
            wal_seq: Sequence number of the last write-ahead log record that
                is already reflected in the returned state.

        Returns:
            A tuple ``(arrays, meta)`` ready for
            :func:`~minivec.storage.snapshot.save_snapshot`.
        """
        arrays: dict[str, np.ndarray] = {}
        for key, value in self._index.state_dict().items():
            arrays[_INDEX_PREFIX + str(key)] = value
        if self._buffer is not None:
            for key, value in self._buffer.state_dict().items():
                arrays[_BUFFER_PREFIX + str(key)] = value

        internals = sorted(self._int_to_str)
        ids = [self._int_to_str[i] for i in internals]
        arrays["records.internal"] = np.asarray(internals, dtype=np.int64)
        arrays["records.ids"] = (
            np.asarray(ids, dtype=np.str_) if ids else np.empty(0, dtype="<U1")
        )
        if internals:
            vectors = np.stack([self._vectors[i] for i in internals])
            arrays["records.vectors"] = np.ascontiguousarray(
                vectors, dtype=np.float32
            )
        else:
            arrays["records.vectors"] = np.empty((0, self.dim), dtype=np.float32)
        arrays["records.next_id"] = np.asarray(self._next_id, dtype=np.int64)
        meta = {
            "version": _FORMAT_VERSION,
            "name": self.name,
            "dim": self.dim,
            "metric": self.metric,
            "index_type": self.index_type,
            "index_params": copy.deepcopy(self._index_params),
            "has_buffer": self._buffer is not None,
            "records.metadata": {
                str(i): self._metadata.get(i) for i in internals
            },
            "wal_seq": int(wal_seq),
        }
        return arrays, meta

    def _restore_state(
        self, arrays: dict[str, np.ndarray], meta: Mapping
    ) -> None:
        """Restore the in-memory state from a snapshot.

        Args:
            arrays: Arrays returned by
                :func:`~minivec.storage.snapshot.load_snapshot`.
            meta: Metadata returned by
                :func:`~minivec.storage.snapshot.load_snapshot`.

        Raises:
            ValueError: If the snapshot is inconsistent with the configuration
                of the collection.
        """
        index_state = {
            key[len(_INDEX_PREFIX) :]: value
            for key, value in arrays.items()
            if key.startswith(_INDEX_PREFIX)
        }
        if index_state:
            self._index = index_class(self.index_type).from_state_dict(
                index_state
            )
            self.dim = self._index.dim
            self.metric = self._index.metric

        if self.index_type == "ivfpq" and not bool(
            getattr(self._index, "is_trained", True)
        ):
            buffer_state = {
                key[len(_BUFFER_PREFIX) :]: value
                for key, value in arrays.items()
                if key.startswith(_BUFFER_PREFIX)
            }
            if buffer_state:
                self._buffer = FlatIndex.from_state_dict(buffer_state)
            else:  # pragma: no cover - defensive
                self._buffer = FlatIndex(self.dim, self.metric)
        else:
            self._buffer = None

        ids = arrays.get("records.ids")
        internals = arrays.get("records.internal")
        vectors = arrays.get("records.vectors")
        metadata = meta.get("records.metadata") or {}
        if not isinstance(metadata, Mapping):  # pragma: no cover - defensive
            metadata = {}

        self._str_to_int = {}
        self._int_to_str = {}
        self._metadata = {}
        self._vectors = {}
        if ids is not None and internals is not None:
            for offset in range(min(len(ids), len(internals))):
                id_ = str(ids[offset])
                internal = int(internals[offset])
                self._str_to_int[id_] = internal
                self._int_to_str[internal] = id_
                self._metadata[internal] = metadata.get(str(internal))
                if vectors is not None and offset < len(vectors):
                    self._vectors[internal] = np.array(
                        vectors[offset], dtype=np.float32, copy=True
                    )
        next_id = 0
        if "records.next_id" in arrays:
            next_id = int(np.asarray(arrays["records.next_id"]).reshape(-1)[0])
        if self._int_to_str:
            next_id = max(next_id, max(self._int_to_str) + 1)
        self._next_id = next_id

    def close(self) -> None:
        """Flush the collection and release any file handles.

        Calling ``close`` more than once is harmless.
        """
        try:
            self.flush()
        finally:
            if self._wal is not None:
                self._wal.close()
                self._wal = None
            self._closed = True
        return

    @classmethod
    def open(cls, path: str | Path) -> "Collection":
        """Reopen a persisted collection from a directory.

        The configuration file is read first, then the latest snapshot is
        loaded and finally every write-ahead log record newer than the one
        contained in the snapshot is replayed.

        Args:
            path: Directory previously used as the collection's ``path``.

        Returns:
            The restored :class:`Collection`.

        Raises:
            FileNotFoundError: If the directory holds no collection
                configuration.
            ValueError: If the configuration or the snapshot is malformed.
        """
        directory = Path(path)
        config_path = directory / CONFIG_FILENAME
        if not config_path.is_file():
            raise FileNotFoundError(
                f"no collection configuration found in {str(directory)!r}"
            )
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"invalid collection configuration in {str(directory)!r}: {exc}"
            ) from exc
        if not isinstance(config, dict):
            raise ValueError(
                f"invalid collection configuration in {str(directory)!r}"
            )
        for key in ("name", "dim"):
            if key not in config:
                raise ValueError(
                    f"collection configuration in {str(directory)!r} is "
                    f"missing {key!r}"
                )
        index_params = config.get("index_params") or {}
        collection = cls(
            name=config["name"],
            dim=config["dim"],
            metric=config.get("metric", "l2"),
            index_type=config.get("index_type", "flat"),
            index_params=index_params if index_params else None,
            path=directory,
        )

        snapshot = load_snapshot(directory)
        wal_seq = 0
        if snapshot is not None:
            arrays, meta = snapshot
            collection._restore_state(arrays, meta)
            wal_seq = int(meta.get("wal_seq") or 0)

        wal = collection._ensure_wal()
        if wal is not None:
            # The snapshot covers everything up to ``wal_seq``; the log only
            # holds the writes that happened later.  Advancing the counter
            # keeps new records from reusing a sequence number that the
            # snapshot already accounts for.
            wal.advance_to(wal_seq)
            for _seq, op in wal.replay(after_seq=wal_seq):
                try:
                    collection._apply(op)
                except ValueError:
                    # A record that cannot be applied means the tail of the
                    # log is not a valid continuation; everything applied so
                    # far is a consistent prefix of the operation history.
                    break
        return collection

    # ------------------------------------------------------------------
    # filtering helpers
    # ------------------------------------------------------------------
    def _allowed_ids(self, filter: dict) -> set[int]:
        """Return the internal ids whose metadata matches ``filter``.

        Records stored without metadata are matched as if their metadata were
        the empty dictionary.

        Args:
            filter: Metadata filter expression (``None`` matches everything).

        Returns:
            The set of matching internal ids.

        Raises:
            ValueError: If the filter is syntactically invalid.
        """
        if filter is None:
            return set(self._metadata)
        predicate = compile_filter(filter)
        allowed: set[int] = set()
        for internal, metadata in self._metadata.items():
            doc = metadata if metadata is not None else {}
            if predicate(doc):
                allowed.add(internal)
        return allowed

    # ------------------------------------------------------------------
    # state transitions
    # ------------------------------------------------------------------
    def _apply(self, op: dict) -> None:
        """Apply one operation to the in-memory state.

        Both the normal write path and (from M5 on) WAL replay go through this
        method, which guarantees that the two paths behave identically.

        Args:
            op: Operation dictionary.  Supported shapes::

                {"op": "add", "ids": [...], "vectors": (n, dim), "metadatas": [...]}
                {"op": "upsert", "ids": [...], "vectors": (n, dim), "metadatas": [...]}
                {"op": "delete", "ids": [...]}
                {"op": "delete", "filter": {...}}

        Raises:
            ValueError: If the operation is malformed.
        """
        if not isinstance(op, Mapping):
            raise ValueError(f"operation must be a dict, got {type(op).__name__}")
        kind = op.get("op")
        if kind == "add":
            self._apply_add(op)
        elif kind == "upsert":
            self._apply_upsert(op)
        elif kind == "delete":
            self._apply_delete(op)
        else:
            raise ValueError(f"unknown operation: {kind!r}")

    def _op_records(
        self, op: Mapping
    ) -> tuple[list[str], np.ndarray, list[dict | None]]:
        """Normalise the payload of an ``add`` / ``upsert`` operation.

        Args:
            op: Operation dictionary.

        Returns:
            A tuple ``(ids, vectors, metadatas)``.

        Raises:
            ValueError: If the payload is inconsistent.
        """
        id_list = [str(i) for i in op["ids"]]
        n = len(id_list)
        vectors = np.asarray(op["vectors"], dtype=np.float32)
        if n == 0:
            vectors = np.empty((0, self.dim), dtype=np.float32)
        else:
            vectors = vectors.reshape(n, self.dim)
        metadatas = op.get("metadatas")
        if metadatas is None:
            md_list: list[dict | None] = [None] * n
        else:
            md_list = list(metadatas)
        return id_list, vectors, md_list

    def _apply_add(self, op: Mapping) -> None:
        """Insert a batch of brand new records.

        Args:
            op: ``{"op": "add", ...}`` operation dictionary.

        Raises:
            ValueError: If an id already exists or the payload is invalid.
        """
        id_list, vectors, md_list = self._op_records(op)
        n = len(id_list)
        if n == 0:
            return
        for id_ in id_list:
            if id_ in self._str_to_int:
                raise ValueError(f"id already exists: {id_!r}")
        internal = np.array(
            [self._next_internal_id() for _ in range(n)], dtype=np.int64
        )
        self._target_index().add(vectors, internal)
        for offset, id_ in enumerate(id_list):
            iid = int(internal[offset])
            metadata = md_list[offset]
            self._str_to_int[id_] = iid
            self._int_to_str[iid] = id_
            self._metadata[iid] = (
                copy.deepcopy(metadata) if metadata is not None else None
            )
            self._vectors[iid] = vectors[offset].copy()

    def _apply_upsert(self, op: Mapping) -> None:
        """Insert or replace records one by one.

        Args:
            op: ``{"op": "upsert", ...}`` operation dictionary.

        Raises:
            ValueError: If the payload is invalid.
        """
        id_list, vectors, md_list = self._op_records(op)
        for offset, id_ in enumerate(id_list):
            vector = vectors[offset].copy()
            metadata = md_list[offset]
            stored = (
                copy.deepcopy(metadata) if metadata is not None else None
            )
            existing = self._str_to_int.get(id_)
            target = self._target_index()
            if existing is None:
                iid = self._next_internal_id()
                self._str_to_int[id_] = iid
                self._int_to_str[iid] = id_
            else:
                iid = existing
                target.remove(np.array([iid], dtype=np.int64))
            target.add(
                vector.reshape(1, self.dim), np.array([iid], dtype=np.int64)
            )
            self._metadata[iid] = stored
            self._vectors[iid] = vector

    def _apply_delete(self, op: Mapping) -> None:
        """Delete records selected by id or by metadata filter.

        Args:
            op: ``{"op": "delete", ...}`` operation dictionary.

        Raises:
            ValueError: If neither ``ids`` nor ``filter`` is present.
        """
        filter_ = op.get("filter")
        if filter_ is not None:
            targets = self._allowed_ids(filter_)
        elif op.get("ids") is not None:
            targets = {
                self._str_to_int[id_]
                for id_ in op["ids"]
                if id_ in self._str_to_int
            }
        else:
            raise ValueError("delete operation needs 'ids' or 'filter'")
        self._delete_internal(targets)

    def _delete_internal(self, internal_ids: Iterable[int]) -> int:
        """Remove records by internal id.

        Args:
            internal_ids: Internal ids to drop; unknown ids are ignored.

        Returns:
            The number of records actually removed.
        """
        targets = sorted(
            {int(i) for i in internal_ids if int(i) in self._int_to_str}
        )
        if not targets:
            return 0
        self._target_index().remove(np.array(targets, dtype=np.int64))
        for iid in targets:
            id_ = self._int_to_str.pop(iid, None)
            if id_ is not None:
                self._str_to_int.pop(id_, None)
            self._metadata.pop(iid, None)
            self._vectors.pop(iid, None)
        return len(targets)

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def info(self) -> dict:
        """Return a summary of the collection.

        Returns:
            A dictionary with the keys ``name``, ``dim``, ``metric``,
            ``index_type``, ``index_params`` and ``count``.
        """
        return {
            "name": self.name,
            "dim": self.dim,
            "metric": self.metric,
            "index_type": self.index_type,
            "index_params": copy.deepcopy(self._index_params),
            "count": self.count(),
        }

    @property
    def index(self) -> BaseIndex:
        """Return the underlying :class:`~minivec.index.base.BaseIndex`."""
        return self._index
