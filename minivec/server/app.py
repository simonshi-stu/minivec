"""FastAPI application exposing a :class:`~minivec.db.Database` over HTTP.

The server layer contains no business logic: every endpoint validates its
request body, takes the read or write lock of the target collection and
forwards the call to :class:`~minivec.collection.Collection`.  Errors are
mapped to HTTP status codes in one place:

=====================  ======
Exception              Status
=====================  ======
``ValueError``         400
``KeyError``           404
``RuntimeError``       409
=====================  ======
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from ..collection import Collection, Hit
from ..db import Database
from .rwlock import RWLock
from .schemas import (
    AddRequest,
    CollectionInfo,
    CollectionsResponse,
    CountResponse,
    CreateCollectionRequest,
    DeleteRequest,
    DeleteResponse,
    ErrorResponse,
    GetRequest,
    GetResponse,
    HitModel,
    QueryRequest,
    QueryResponse,
    StatusResponse,
    TrainRequest,
)

__all__ = ["create_app"]

#: Status code used for every mapped exception.
_STATUS_FOR: dict[type, int] = {
    ValueError: 400,
    KeyError: 404,
    RuntimeError: 409,
}


def _message(exc: BaseException) -> str:
    """Return a readable message for an exception.

    Args:
        exc: The exception to describe.  ``KeyError`` adds quotes around its
            argument, which is stripped here.

    Returns:
        The message as a plain string.
    """
    if isinstance(exc, KeyError):
        if exc.args:
            return str(exc.args[0])
        return "not found"
    text = str(exc)
    return text if text else type(exc).__name__


def _hit_model(hit: Hit) -> HitModel:
    """Convert a :class:`~minivec.collection.Hit` into its wire format.

    Args:
        hit: Hit returned by the collection.

    Returns:
        The equivalent :class:`HitModel`.
    """
    vector = hit.vector.tolist() if hit.vector is not None else None
    return HitModel(
        id=hit.id,
        distance=float(hit.distance),
        metadata=hit.metadata,
        vector=vector,
    )


def _to_matrix(vectors: Any) -> np.ndarray:
    """Convert a list of vectors from a request body into a ``float32`` array.

    Args:
        vectors: ``list[list[float]]`` or a single ``list[float]``.

    Returns:
        A ``float32`` array, either ``(m, dim)`` or ``(dim,)``.

    Raises:
        ValueError: If the value is not a rectangular numeric array.
    """
    try:
        arr = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"vectors must be numeric: {exc}") from exc
    return arr


def create_app(db_path: str | None = None) -> FastAPI:
    """Build the MiniVec HTTP application.

    Args:
        db_path: Optional directory holding the collections.  ``None`` keeps
            every collection in memory.

    Returns:
        A configured :class:`fastapi.FastAPI` instance.  Every collection gets
        its own :class:`~minivec.server.rwlock.RWLock`; read-only endpoints take
        the read lock, everything that mutates takes the write lock.
    """
    database = Database(db_path)
    db_lock = RWLock()
    locks: dict[str, RWLock] = {}
    locks_guard = threading.Lock()

    def lock_for(name: str) -> RWLock:
        """Return the lock guarding a collection.

        Args:
            name: Collection name.

        Returns:
            The :class:`~minivec.server.rwlock.RWLock` of that collection.
        """
        with locks_guard:
            lock = locks.get(name)
            if lock is None:
                lock = RWLock()
                locks[name] = lock
            return lock

    def collection_and_lock(name: str) -> tuple[Collection, RWLock]:
        """Return a collection together with its lock.

        Args:
            name: Collection name.

        Returns:
            A tuple ``(collection, lock)``.

        The registry lock is only taken here and never nested inside another
        registry lock acquisition, which keeps the lock order acyclic.

        Raises:
            KeyError: If the collection does not exist.
        """
        with db_lock.read():
            collection = database.get_collection(name)
        return collection, lock_for(name)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Close the database when the application shuts down.

        Args:
            app: The application being started.

        Yields:
            ``None`` for the lifetime of the application.
        """
        try:
            yield
        finally:
            database.close()

    app = FastAPI(title="MiniVec", version="0.2.0", lifespan=lifespan)
    app.state.db = database
    app.state.locks = locks

    # ------------------------------------------------------------------
    # error mapping
    # ------------------------------------------------------------------
    def _register_error_handlers() -> None:
        """Install the exception handlers mapping errors to status codes."""

        @app.exception_handler(ValueError)
        async def _on_value_error(request: Request, exc: ValueError) -> JSONResponse:
            return JSONResponse(
                status_code=_STATUS_FOR[ValueError],
                content={"error": _message(exc)},
            )

        @app.exception_handler(KeyError)
        async def _on_key_error(request: Request, exc: KeyError) -> JSONResponse:
            return JSONResponse(
                status_code=_STATUS_FOR[KeyError],
                content={"error": _message(exc)},
            )

        @app.exception_handler(RuntimeError)
        async def _on_runtime_error(
            request: Request, exc: RuntimeError
        ) -> JSONResponse:
            return JSONResponse(
                status_code=_STATUS_FOR[RuntimeError],
                content={"error": _message(exc)},
            )

    _register_error_handlers()

    # ------------------------------------------------------------------
    # meta endpoints
    # ------------------------------------------------------------------
    @app.get("/health", response_model=StatusResponse)
    def health() -> dict[str, str]:
        """Return a liveness probe.

        Returns:
            ``{"status": "ok"}``.
        """
        return {"status": "ok"}

    @app.get("/collections", response_model=CollectionsResponse)
    def list_collections() -> dict[str, list[str]]:
        """List the collection names in alphabetical order.

        Returns:
            ``{"collections": [...]}``.
        """
        with db_lock.read():
            return {"collections": database.list_collections()}

    @app.post("/collections", status_code=201, response_model=CollectionInfo)
    def create_collection(request: CreateCollectionRequest) -> dict:
        """Create a collection.

        Args:
            request: Creation parameters.

        Returns:
            The collection description (see :meth:`Collection.info`).

        Raises:
            ValueError: If the name is taken or any argument is invalid.
        """
        with db_lock.write():
            collection = database.create_collection(
                name=request.name,
                dim=request.dim,
                metric=request.metric,
                index_type=request.index_type,
                index_params=request.index_params,
            )
            lock_for(collection.name)
            return collection.info()

    @app.get("/collections/{name}", response_model=CollectionInfo)
    def collection_info(name: str) -> dict:
        """Return the description of one collection.

        Args:
            name: Collection name.

        Returns:
            The collection description.

        Raises:
            KeyError: If the collection does not exist.
        """
        collection, lock = collection_and_lock(name)
        with lock.read():
            return collection.info()

    @app.delete("/collections/{name}", status_code=204)
    def drop_collection(name: str) -> Response:
        """Drop a collection and delete its directory.

        Args:
            name: Collection name.

        Returns:
            An empty ``204`` response.

        Raises:
            KeyError: If the collection does not exist.
        """
        with db_lock.write():
            collection = database.get_collection(name)
            with lock_for(name).write():
                database.drop_collection(collection.name)
            with locks_guard:
                locks.pop(name, None)
        return Response(status_code=204)

    # ------------------------------------------------------------------
    # write endpoints
    # ------------------------------------------------------------------
    @app.post("/collections/{name}/add", response_model=CountResponse)
    def add(name: str, request: AddRequest) -> dict[str, int]:
        """Insert new records.

        Args:
            name: Collection name.
            request: Ids, vectors and optional metadata.

        Returns:
            ``{"count": n}``.

        Raises:
            KeyError: If the collection does not exist.
            ValueError: If the payload is invalid or an id already exists.
        """
        collection, lock = collection_and_lock(name)
        vectors = _to_matrix(request.vectors)
        with lock.write():
            collection.add(
                ids=request.ids, vectors=vectors, metadatas=request.metadatas
            )
        return {"count": len(request.ids)}

    @app.post("/collections/{name}/upsert", response_model=CountResponse)
    def upsert(name: str, request: AddRequest) -> dict[str, int]:
        """Insert new records and replace existing ones.

        Args:
            name: Collection name.
            request: Ids, vectors and optional metadata.

        Returns:
            ``{"count": n}``.

        Raises:
            KeyError: If the collection does not exist.
            ValueError: If the payload is invalid.
        """
        collection, lock = collection_and_lock(name)
        vectors = _to_matrix(request.vectors)
        with lock.write():
            collection.upsert(
                ids=request.ids, vectors=vectors, metadatas=request.metadatas
            )
        return {"count": len(request.ids)}

    @app.post("/collections/{name}/delete", response_model=DeleteResponse)
    def delete(name: str, request: DeleteRequest) -> dict[str, int]:
        """Delete records by id or by metadata filter.

        Args:
            name: Collection name.
            request: Either ``ids`` or ``filter``.

        Returns:
            ``{"deleted": n}``.

        Raises:
            KeyError: If the collection does not exist.
            ValueError: If both or neither selector is given.
        """
        collection, lock = collection_and_lock(name)
        with lock.write():
            deleted = collection.delete(ids=request.ids, filter=request.filter)
        return {"deleted": int(deleted)}

    @app.post("/collections/{name}/train", response_model=StatusResponse)
    def train(name: str, request: TrainRequest | None = None) -> dict[str, str]:
        """Train the index of a collection (only IVF-PQ needs it).

        Args:
            name: Collection name.
            request: Optional training sample.

        Returns:
            ``{"status": "ok"}``.

        Raises:
            KeyError: If the collection does not exist.
            ValueError: If the sample is malformed or too small.
        """
        collection, lock = collection_and_lock(name)
        sample = None
        if request is not None and request.sample is not None:
            sample = _to_matrix(request.sample)
        with lock.write():
            collection.train(sample)
        return {"status": "ok"}

    @app.post("/collections/{name}/flush", response_model=StatusResponse)
    def flush(name: str) -> dict[str, str]:
        """Write a snapshot of the collection and empty its write-ahead log.

        Args:
            name: Collection name.

        Returns:
            ``{"status": "ok"}``.

        Raises:
            KeyError: If the collection does not exist.
        """
        collection, lock = collection_and_lock(name)
        with lock.write():
            collection.flush()
        return {"status": "ok"}

    # ------------------------------------------------------------------
    # read endpoints
    # ------------------------------------------------------------------
    @app.post("/collections/{name}/query", response_model=QueryResponse)
    def query(name: str, request: QueryRequest) -> dict[str, list[list[HitModel]]]:
        """Search for the nearest neighbours of one or more query vectors.

        Args:
            name: Collection name.
            request: Queries, ``k``, optional filter and search parameters.

        Returns:
            ``{"results": [[hit, ...], ...]}``.

        Raises:
            KeyError: If the collection does not exist.
            ValueError: If the request is invalid.
        """
        collection, lock = collection_and_lock(name)
        queries = _to_matrix(request.vectors)
        if queries.ndim == 2 and queries.shape[0] == 0:
            return {"results": []}
        params = dict(request.params or {})
        with lock.read():
            try:
                rows = collection.query(
                    queries,
                    k=request.k,
                    filter=request.filter,
                    include_vectors=request.include_vectors,
                    **params,
                )
            except TypeError as exc:
                raise ValueError(f"invalid search parameters: {exc}") from exc
        results = [[_hit_model(hit) for hit in row] for row in rows]
        return {"results": results}

    @app.post("/collections/{name}/get", response_model=GetResponse)
    def get(name: str, request: GetRequest) -> dict[str, list[HitModel | None]]:
        """Fetch records by id.

        Args:
            name: Collection name.
            request: Ids to look up.

        Returns:
            ``{"items": [hit or null, ...]}``.

        Raises:
            KeyError: If the collection does not exist.
            ValueError: If the request is invalid.
        """
        collection, lock = collection_and_lock(name)
        with lock.read():
            hits = collection.get(
                request.ids, include_vectors=request.include_vectors
            )
        items: list[HitModel | None] = [
            _hit_model(hit) if hit is not None else None for hit in hits
        ]
        return {"items": items}

    # ``ErrorResponse`` documents the shape of every error body.
    app.state.error_model = ErrorResponse
    return app
