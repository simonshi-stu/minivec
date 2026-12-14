"""MiniVec index package.

At milestone M1 only the brute-force :class:`~minivec.index.flat.FlatIndex` is
available; the factory helpers below will grow with the later milestones.
"""

from __future__ import annotations

from .base import BaseIndex
from .flat import FlatIndex

__all__ = ["BaseIndex", "FlatIndex", "index_class", "create_index", "INDEX_REGISTRY"]

#: Mapping of index type name to implementing class.
INDEX_REGISTRY: dict[str, type[BaseIndex]] = {
    "flat": FlatIndex,
}


def index_class(index_type: str) -> type[BaseIndex]:
    """Return the index class registered for ``index_type``.

    Args:
        index_type: One of the registered index type names.

    Returns:
        The corresponding :class:`BaseIndex` subclass.

    Raises:
        ValueError: If ``index_type`` is unknown.
    """
    if not isinstance(index_type, str) or index_type not in INDEX_REGISTRY:
        raise ValueError(f"unknown index type: {index_type!r}")
    return INDEX_REGISTRY[index_type]


def create_index(index_type: str, dim: int, metric: str = "l2", **params: object) -> BaseIndex:
    """Create an index instance by name.

    Args:
        index_type: One of ``"flat"``, ``"hnsw"`` or ``"ivfpq"``.
        dim: Vector dimensionality.
        metric: Distance metric name.
        **params: Extra keyword arguments forwarded to the index constructor.

    Returns:
        A freshly constructed :class:`BaseIndex`.

    Raises:
        ValueError: If ``index_type`` is unknown.
    """
    cls = index_class(index_type)
    return cls(dim, metric, **params)  # type: ignore[arg-type]
