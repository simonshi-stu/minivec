"""MiniVec: a small from-scratch vector database.

Milestone M1 exposes the distance helpers, top-k selection and the
brute-force index.  Higher level objects (``Collection``, ``Database``) are
added in later milestones.
"""

from __future__ import annotations

from minivec.distance import (
    cosine_distance,
    get_metric,
    l2_squared,
    neg_inner_product,
    normalize,
    pairwise,
)
from minivec.index import INDEX_REGISTRY, create_index, index_class
from minivec.index.base import BaseIndex
from minivec.index.flat import FlatIndex
from minivec.topk import top_k, top_k_batch

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BaseIndex",
    "FlatIndex",
    "INDEX_REGISTRY",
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
]
