"""Pydantic request and response models for the MiniVec HTTP API.

The field names mirror the arguments of the corresponding
:class:`~minivec.collection.Collection` methods; vectors travel as
``list[list[float]]``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

__all__ = [
    "CreateCollectionRequest",
    "AddRequest",
    "UpsertRequest",
    "QueryRequest",
    "DeleteRequest",
    "GetRequest",
    "TrainRequest",
    "HitModel",
    "QueryResponse",
    "GetResponse",
    "CollectionInfo",
    "CollectionsResponse",
    "CountResponse",
    "DeleteResponse",
    "StatusResponse",
    "ErrorResponse",
]


class CreateCollectionRequest(BaseModel):
    """Body of ``POST /collections``.

    Attributes:
        name: Collection name, ``^[A-Za-z0-9_-]{1,64}$``.
        dim: Vector dimensionality.
        metric: Distance metric, ``"l2"`` (default), ``"ip"`` or ``"cosine"``.
        index_type: One of ``"flat"`` (default), ``"hnsw"`` or ``"ivfpq"``.
        index_params: Extra keyword arguments forwarded to the index.
    """

    name: str
    dim: int
    metric: str = "l2"
    index_type: str = "flat"
    index_params: dict[str, Any] | None = None


class AddRequest(BaseModel):
    """Body of ``POST /collections/{name}/add`` and ``.../upsert``.

    Attributes:
        ids: String ids of the records.
        vectors: One vector per id.
        metadatas: Optional per-record metadata dictionaries.
    """

    ids: list[str]
    vectors: list[list[float]]
    metadatas: list[dict[str, Any] | None] | None = None


class UpsertRequest(AddRequest):
    """Body of ``POST /collections/{name}/upsert`` (same shape as add)."""


class QueryRequest(BaseModel):
    """Body of ``POST /collections/{name}/query``.

    Attributes:
        vectors: Query vectors, ``(m, dim)`` as a list of lists (a single flat
            vector is accepted as well).
        k: Maximum number of results per query.
        filter: Optional metadata filter expression.
        include_vectors: Also return the stored vectors.
        params: Index specific search parameters forwarded to the index
            (``ef`` for HNSW, ``nprobe`` / ``rerank`` for IVF-PQ).
    """

    vectors: list[list[float]] | list[float]
    k: int = 10
    filter: dict[str, Any] | None = None
    include_vectors: bool = False
    params: dict[str, Any] | None = None


class DeleteRequest(BaseModel):
    """Body of ``POST /collections/{name}/delete``.

    Attributes:
        ids: String ids to delete.
        filter: Metadata filter selecting the records to delete.
    """

    ids: list[str] | None = None
    filter: dict[str, Any] | None = None


class GetRequest(BaseModel):
    """Body of ``POST /collections/{name}/get``.

    Attributes:
        ids: String ids to look up.
        include_vectors: Also return the stored vectors.
    """

    ids: list[str]
    include_vectors: bool = False


class TrainRequest(BaseModel):
    """Body of ``POST /collections/{name}/train``.

    Attributes:
        sample: Optional training sample of shape ``(n, dim)``.  When omitted
            the vectors already stored in the collection are used.
    """

    sample: list[list[float]] | None = None


class HitModel(BaseModel):
    """A single record returned by ``query`` or ``get``.

    Attributes:
        id: User visible string id.
        distance: Distance to the query (``0.0`` for ``get``).
        metadata: Copy of the metadata, or ``None``.
        vector: Copy of the stored vector, or ``None`` when vectors were not
            requested.
    """

    id: str
    distance: float
    metadata: dict[str, Any] | None = None
    vector: list[float] | None = None


class QueryResponse(BaseModel):
    """Response of ``POST /collections/{name}/query``.

    Attributes:
        results: One list of hits per query vector.
    """

    results: list[list[HitModel]]


class GetResponse(BaseModel):
    """Response of ``POST /collections/{name}/get``.

    Attributes:
        items: One entry per requested id, ``None`` for unknown ids.
    """

    items: list[HitModel | None]


class CollectionInfo(BaseModel):
    """Description of a collection.

    Attributes:
        name: Collection name.
        dim: Vector dimensionality.
        metric: Distance metric.
        index_type: Index type name.
        index_params: Index parameters.
        count: Number of stored records.
    """

    name: str
    dim: int
    metric: str
    index_type: str
    index_params: dict[str, Any] = Field(default_factory=dict)
    count: int


class CollectionsResponse(BaseModel):
    """Response of ``GET /collections``.

    Attributes:
        collections: Collection names in alphabetical order.
    """

    collections: list[str]


class CountResponse(BaseModel):
    """Response of ``POST /collections/{name}/add`` and ``.../upsert``.

    Attributes:
        count: Number of records written.
    """

    count: int


class DeleteResponse(BaseModel):
    """Response of ``POST /collections/{name}/delete``.

    Attributes:
        deleted: Number of records deleted.
    """

    deleted: int


class StatusResponse(BaseModel):
    """Generic acknowledgement response.

    Attributes:
        status: Always ``"ok"``.
    """

    status: str


class ErrorResponse(BaseModel):
    """Error body returned for every failed request.

    Attributes:
        error: Human readable error message.
    """

    error: str
