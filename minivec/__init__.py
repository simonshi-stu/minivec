"""MiniVec: a small from-scratch vector database.

Milestones M1 and M2 expose the distance helpers, top-k selection, the
brute-force index, metadata filters, collections and the database registry.
Graph and quantised indexes are added in later milestones.
"""

from __future__ import annotations

from minivec.collection import Collection, Hit
from minivec.db import Database
from minivec.distance import (
    cosine_distance,
    get_metric,
    l2_squared,
    neg_inner_product,
    normalize,
    pairwise,
)
from minivec.filter import compile_filter, validate_filter
from minivec.index import INDEX_REGISTRY, create_index, index_class
from minivec.index.base import BaseIndex
from minivec.index.flat import FlatIndex
from minivec.topk import top_k, top_k_batch

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BaseIndex",
    "Collection",
    "Database",
    "FlatIndex",
    "Hit",
    "INDEX_REGISTRY",
    "compile_filter",
    "create_index",
    "index_class",
    "normalize",
    "l2_squared",
    "neg_inner_product",
    "cosine_distance",
    "pairwise",
    "get_metric",
    "top_k",
    "top_k_batch",
    "validate_filter",
]
