"""HTTP service layer for MiniVec.

The service layer contains no business logic: it validates requests, takes the
read or write lock of the target collection and forwards the call to the
database.  :func:`~minivec.server.app.create_app` is the application factory.
"""

from __future__ import annotations

from .app import create_app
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
    UpsertRequest,
)

__all__ = [
    "create_app",
    "RWLock",
    "AddRequest",
    "CollectionInfo",
    "CollectionsResponse",
    "CountResponse",
    "CreateCollectionRequest",
    "DeleteRequest",
    "DeleteResponse",
    "ErrorResponse",
    "GetRequest",
    "GetResponse",
    "HitModel",
    "QueryRequest",
    "QueryResponse",
    "StatusResponse",
    "TrainRequest",
    "UpsertRequest",
]
