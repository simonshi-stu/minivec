"""FastAPI application."""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from typing import AsyncIterator

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..collection import Collection, Hit
from ..db import Database
from .rwlock import RWLock
from .schemas import (AddRequest, CollectionInfo, CreateCollectionRequest, DeleteRequest,
                      GetRequest, HitModel, QueryRequest, QueryResponse, TrainRequest)


def _hit(h: Hit) -> HitModel:
    return HitModel(id=h.id, distance=h.distance, metadata=h.metadata,
                    vector=None if h.vector is None else h.vector.tolist())


def create_app(db_path: str | None = None) -> FastAPI:
    """Build the HTTP app around a Database."""
    db = Database(db_path)
    locks: dict[str, RWLock] = {}
    registry = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        db.close()

    app = FastAPI(title="MiniVec", lifespan=lifespan)
    app.state.db = db

    def lock_for(name: str) -> RWLock:
        with registry:
            return locks.setdefault(name, RWLock())

    def col(name: str) -> Collection:
        with registry:
            return db.get_collection(name)

    @app.exception_handler(ValueError)
    async def _value_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.exception_handler(KeyError)
    async def _key_error(_: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse({"error": str(exc.args[0]) if exc.args else "not found"}, status_code=404)

    @app.exception_handler(RuntimeError)
    async def _runtime_error(_: Request, exc: RuntimeError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=409)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/collections")
    def list_collections() -> dict:
        with registry:
            return {"collections": db.list_collections()}

    @app.post("/collections", status_code=201, response_model=CollectionInfo)
    def create_collection(req: CreateCollectionRequest) -> dict:
        with registry:
            return db.create_collection(req.name, req.dim, req.metric, req.index_type, req.index_params).info()

    @app.get("/collections/{name}", response_model=CollectionInfo)
    def collection_info(name: str) -> dict:
        c = col(name)
        with lock_for(name).read():
            return c.info()

    @app.delete("/collections/{name}", status_code=204)
    def drop_collection(name: str) -> Response:
        col(name)
        with lock_for(name).write():
            with registry:
                db.drop_collection(name)
                locks.pop(name, None)
        return Response(status_code=204)

    @app.post("/collections/{name}/add")
    def add(name: str, req: AddRequest) -> dict:
        c = col(name)
        with lock_for(name).write():
            c.add(req.ids, _matrix(req.vectors, c.dim), req.metadatas)
        return {"count": len(req.ids)}

    @app.post("/collections/{name}/upsert")
    def upsert(name: str, req: AddRequest) -> dict:
        c = col(name)
        with lock_for(name).write():
            c.upsert(req.ids, _matrix(req.vectors, c.dim), req.metadatas)
        return {"count": len(req.ids)}

    @app.post("/collections/{name}/query", response_model=QueryResponse)
    def query(name: str, req: QueryRequest) -> QueryResponse:
        c = col(name)
        with lock_for(name).read():
            res = c.query(_matrix(req.vectors, c.dim), req.k, req.filter, req.include_vectors, **req.params)
        return QueryResponse(results=[[_hit(h) for h in row] for row in res])

    @app.post("/collections/{name}/delete")
    def delete(name: str, req: DeleteRequest) -> dict:
        c = col(name)
        with lock_for(name).write():
            return {"deleted": c.delete(req.ids, req.filter)}

    @app.post("/collections/{name}/get")
    def get(name: str, req: GetRequest) -> dict:
        c = col(name)
        with lock_for(name).read():
            items = c.get(req.ids, req.include_vectors)
        return {"items": [None if h is None else _hit(h).model_dump() for h in items]}

    @app.post("/collections/{name}/train")
    def train(name: str, req: TrainRequest | None = None) -> dict:
        c = col(name)
        sample = None if req is None or req.sample is None else _matrix(req.sample, c.dim)
        with lock_for(name).write():
            c.train(sample)
        return {"status": "ok"}

    @app.post("/collections/{name}/flush")
    def flush(name: str) -> dict:
        c = col(name)
        with lock_for(name).write():
            c.flush()
        return {"status": "ok"}

    return app


def _matrix(rows: list[list[float]], dim: int) -> np.ndarray:
    if any(len(r) != dim for r in rows):
        raise ValueError(f"every vector must have dimension {dim}")
    return np.asarray(rows, dtype=np.float32).reshape(len(rows), dim)
