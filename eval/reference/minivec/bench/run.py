"""Benchmark runner."""
from __future__ import annotations

import itertools
import time

import numpy as np

from ..index import create_index
from .datasets import ground_truth, make_clustered
from .metrics import latency_percentiles, recall_at_k


def _build(index_type: str, base: np.ndarray, index_params: dict | None):
    index = create_index(index_type, base.shape[1], "l2", **(index_params or {}))
    start = time.perf_counter()
    if index_type == "ivfpq":
        index.train(base)  # type: ignore[attr-defined]
    index.add(base, np.arange(base.shape[0], dtype=np.int64))
    return index, time.perf_counter() - start


def _measure(index, queries: np.ndarray, truth: np.ndarray, k: int, search_params: dict | None) -> dict:
    index.reset_stats()
    pred = np.empty((queries.shape[0], k), dtype=np.int64)
    lat = []
    for i in range(queries.shape[0]):
        t0 = time.perf_counter()
        ids, _ = index.search(queries[i: i + 1], k, **(search_params or {}))
        lat.append(time.perf_counter() - t0)
        pred[i] = ids[0]
    total = sum(lat)
    return {
        "recall": recall_at_k(pred, truth),
        "avg_distance_computations": index.stats["distance_computations"] / queries.shape[0],
        "qps": queries.shape[0] / total if total > 0 else 0.0,
        "latency_ms": latency_percentiles(lat),
    }


def run_benchmark(index_type: str, n: int, dim: int, n_queries: int = 200, k: int = 10,
                  index_params: dict | None = None, search_params: dict | None = None,
                  seed: int = 0) -> dict:
    """Build an index on synthetic data and measure recall, cost and latency."""
    data = make_clustered(n + n_queries, dim, seed=seed)
    base, queries = data[:n], data[n:]
    truth = ground_truth(base, queries, k, "l2")
    index, build_s = _build(index_type, base, index_params)
    return {
        "index_type": index_type, "n": n, "dim": dim, "n_queries": n_queries, "k": k,
        "index_params": index_params or {}, "search_params": search_params or {},
        "build_seconds": build_s,
        **_measure(index, queries, truth, k, search_params),
    }


def sweep(index_type: str, n: int, dim: int, grid: dict[str, list]) -> list[dict]:
    """Grid-search over search parameters on one built index."""
    n_queries, k = 100, 10
    data = make_clustered(n + n_queries, dim, seed=0)
    base, queries = data[:n], data[n:]
    truth = ground_truth(base, queries, k, "l2")
    index, build_s = _build(index_type, base, None)
    keys = list(grid)
    rows = []
    for combo in itertools.product(*(grid[key] for key in keys)):
        params = dict(zip(keys, combo))
        rows.append({"search_params": params, "build_seconds": build_s,
                     **_measure(index, queries, truth, k, params)})
    return rows
