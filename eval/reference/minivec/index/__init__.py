"""Index registry."""
from __future__ import annotations

from .base import BaseIndex
from .flat import FlatIndex
from .hnsw import HNSWIndex
from .ivfpq import IVFPQIndex

_REGISTRY: dict[str, type[BaseIndex]] = {"flat": FlatIndex, "hnsw": HNSWIndex, "ivfpq": IVFPQIndex}


def index_class(index_type: str) -> type[BaseIndex]:
    """Return the index class registered under a name."""
    if index_type not in _REGISTRY:
        raise ValueError(f"unknown index type: {index_type!r}")
    return _REGISTRY[index_type]


def create_index(index_type: str, dim: int, metric: str, **params: object) -> BaseIndex:
    """Instantiate an index by type name."""
    try:
        return index_class(index_type)(dim, metric, **params)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


__all__ = ["BaseIndex", "FlatIndex", "HNSWIndex", "IVFPQIndex", "create_index", "index_class"]
