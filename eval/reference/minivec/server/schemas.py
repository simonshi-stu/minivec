"""Request and response models."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateCollectionRequest(BaseModel):
    name: str
    dim: int
    metric: str = "l2"
    index_type: str = "flat"
    index_params: dict[str, Any] | None = None


class AddRequest(BaseModel):
    ids: list[str]
    vectors: list[list[float]]
    metadatas: list[dict[str, Any] | None] | None = None


class QueryRequest(BaseModel):
    vectors: list[list[float]]
    k: int = 10
    filter: dict[str, Any] | None = None
    include_vectors: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class DeleteRequest(BaseModel):
    ids: list[str] | None = None
    filter: dict[str, Any] | None = None


class GetRequest(BaseModel):
    ids: list[str]
    include_vectors: bool = False


class TrainRequest(BaseModel):
    sample: list[list[float]] | None = None


class HitModel(BaseModel):
    id: str
    distance: float
    metadata: dict[str, Any] | None = None
    vector: list[float] | None = None


class QueryResponse(BaseModel):
    results: list[list[HitModel]]


class CollectionInfo(BaseModel):
    name: str
    dim: int
    metric: str
    index_type: str
    index_params: dict[str, Any]
    count: int


class ErrorResponse(BaseModel):
    error: str
