"""Benchmark driver: build an index, query it and report the numbers.

Everything runs on the ``"l2"`` metric with the clustered synthetic data set
from :mod:`minivec.bench.datasets`, so reports of the three index types are
directly comparable.
"""

from __future__ import annotations

import time
from itertools import product
from typing import Any, Iterable

import numpy as np

from ..index import create_index
from ..index.ivfpq import IVFPQIndex
from .datasets import ground_truth, make_clustered
from .metrics import latency_percentiles, recall_at_k

__all__ = ["run_benchmark", "sweep"]

#: Metric used by every benchmark (see SPEC 5.20).
BENCH_METRIC = "l2"


def _int_arg(name: str, value: object, minimum: int) -> int:
    """Validate an integer argument.

    Args:
        name: Argument name used in error messages.
        value: Value supplied by the caller.
        minimum: Smallest accepted value.

    Returns:
        The value as a plain ``int``.

    Raises:
        ValueError: If ``value`` is not an integer or is below ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def _jsonable(value: object) -> object:
    """Convert numpy scalars and containers into JSON-serialisable objects.

    Args:
        value: Value to convert.

    Returns:
        A ``str`` / ``int`` / ``float`` / ``bool`` / ``None`` / ``list`` /
        ``dict`` structure that :func:`json.dumps` accepts.
    """
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _ivfpq_defaults(n: int, dim: int) -> dict[str, int]:
    """Pick IVF-PQ parameters that can be trained on ``n`` vectors.

    The production defaults (``nlist=64``, ``m=8``, ``nbits=8``) need at least
    ``max(nlist, 2 ** nbits) = 256`` training vectors and a dimensionality that
    is divisible by ``m``.  For smaller data sets the parameters are reduced so
    that a benchmark never fails for lack of training data.

    Args:
        n: Number of vectors that will be indexed.
        dim: Vector dimensionality.

    Returns:
        A dictionary with the keys ``nlist``, ``m`` and ``nbits``.
    """
    m = min(8, dim)
    while m > 1 and dim % m != 0:
        m -= 1
    nbits = 8
    while nbits > 1 and (2**nbits) > n:
        nbits -= 1
    nlist = min(64, max(1, n // 2))
    return {"nlist": int(nlist), "m": int(m), "nbits": int(nbits)}


def _build_index(
    index_type: str,
    n: int,
    dim: int,
    base: np.ndarray,
    index_params: dict | None,
) -> tuple[Any, float, dict[str, Any]]:
    """Create, train and fill an index.

    Args:
        index_type: Index type name passed to :func:`create_index`.
        n: Number of vectors in ``base``.
        dim: Vector dimensionality.
        base: Matrix of shape ``(n, dim)``.
        index_params: Extra constructor arguments, or ``None``.

    Returns:
        A tuple ``(index, build_seconds, params)`` where ``params`` are the
        constructor arguments that were really used; the training time of an
        IVF-PQ index is included in ``build_seconds``.

    Raises:
        ValueError: If the index type or the parameters are invalid.
    """
    params: dict[str, Any]
    if index_params is None:
        params = _ivfpq_defaults(n, dim) if index_type == "ivfpq" else {}
    else:
        if not isinstance(index_params, dict):
            raise ValueError(f"index_params must be a dict, got {index_params!r}")
        params = dict(index_params)
    index = create_index(index_type, dim, BENCH_METRIC, **params)
    ids = np.arange(int(base.shape[0]), dtype=np.int64)
    started = time.perf_counter()
    if isinstance(index, IVFPQIndex) and len(base) > 0:
        index.train(base)
    index.add(base, ids)
    elapsed = time.perf_counter() - started
    return index, float(elapsed), params


def _measure(
    index: Any,
    queries: np.ndarray,
    k: int,
    search_params: dict | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run one query at a time and collect ids, latencies and counters.

    Args:
        index: Trained and filled index.
        queries: Matrix of shape ``(m, dim)``.
        k: Number of neighbours per query.
        search_params: Keyword arguments forwarded to ``index.search``.

    Returns:
        A tuple ``(ids, latencies, total_seconds)`` where ``ids`` has shape
        ``(m, k)``, ``latencies`` holds one duration in seconds per query and
        ``total_seconds`` is the wall clock time of the whole query loop.
    """
    params = dict(search_params) if search_params else {}
    m = int(queries.shape[0])
    ids = np.full((m, k), -1, dtype=np.int64)
    latencies: list[float] = []
    started = time.perf_counter()
    for row in range(m):
        query = queries[row : row + 1]
        tick = time.perf_counter()
        found, _ = index.search(query, k, **params)
        latencies.append(time.perf_counter() - tick)
        if found.shape[0] and k:
            ids[row] = found[0][:k]
    total = time.perf_counter() - started
    return ids, np.asarray(latencies, dtype=np.float64), float(total)


def _score_run(
    index: Any,
    queries: np.ndarray,
    truth: np.ndarray,
    k: int,
    search_params: dict | None,
) -> dict[str, Any]:
    """Run the query loop and turn the raw measurements into report fields.

    Args:
        index: Trained and filled index.
        queries: Matrix of shape ``(m, dim)``.
        truth: Ground truth ids of shape ``(m, k)``.
        k: Number of neighbours per query.
        search_params: Keyword arguments forwarded to ``index.search``.

    Returns:
        A JSON-serialisable dictionary with the keys ``recall``,
        ``avg_distance_computations``, ``qps``, ``latency_ms`` and
        ``search_seconds``.
    """
    m = int(queries.shape[0])
    index.reset_stats()
    ids, latencies, total = _measure(index, queries, k, search_params)
    total_computations = int(index.stats.get("distance_computations", 0))
    return {
        "recall": float(recall_at_k(ids, truth)) if m > 0 else 0.0,
        "avg_distance_computations": (
            float(total_computations) / float(m) if m > 0 else 0.0
        ),
        "qps": float(m) / total if total > 0 else 0.0,
        "latency_ms": latency_percentiles(latencies),
        "search_seconds": float(total),
    }


def _prepare(
    index_type: str,
    n: int,
    dim: int,
    n_queries: int,
    k: int,
    index_params: dict | None,
    seed: int,
) -> tuple[Any, float, np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate the data, build the index and compute the ground truth.

    Args:
        index_type: Index type name.
        n: Number of vectors to index.
        dim: Vector dimensionality.
        n_queries: Number of query vectors.
        k: Number of neighbours per query.
        index_params: Extra constructor arguments, or ``None``.
        seed: Seed of the data generator.

    Returns:
        A tuple ``(index, build_seconds, queries, truth, params)`` with the
        effective index parameters as the last element.
    """
    data = make_clustered(n + n_queries, dim, seed=seed)
    base = np.ascontiguousarray(data[:n])
    queries = np.ascontiguousarray(data[n:])
    truth = ground_truth(base, queries, k, BENCH_METRIC)
    index, build_seconds, params = _build_index(
        index_type, n, dim, base, index_params
    )
    return index, build_seconds, queries, truth, params


def run_benchmark(
    index_type: str,
    n: int,
    dim: int,
    n_queries: int = 200,
    k: int = 10,
    index_params: dict | None = None,
    search_params: dict | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Build an index, query it and report quality and cost metrics.

    ``n + n_queries`` clustered vectors are generated; the first ``n`` are
    indexed and the rest are used as queries.  The exact neighbours of every
    query are computed by brute force and compared with the index results.

    Args:
        index_type: ``"flat"``, ``"hnsw"`` or ``"ivfpq"``.
        n: Number of vectors to index.
        dim: Vector dimensionality.
        n_queries: Number of query vectors.
        k: Number of neighbours per query.
        index_params: Keyword arguments for the index constructor.  ``None``
            uses the index defaults (for IVF-PQ the parameters are reduced when
            the data set is too small to train the defaults).
        search_params: Keyword arguments forwarded to ``index.search`` (``ef``
            for HNSW, ``nprobe`` / ``rerank`` for IVF-PQ).
        seed: Seed of the data generator.

    Returns:
        A JSON-serialisable dictionary with at least the keys
        ``build_seconds``, ``recall``, ``avg_distance_computations``, ``qps``
        and ``latency_ms``.

    Raises:
        ValueError: If an argument or the index type is invalid.
    """
    n = _int_arg("n", n, 0)
    dim = _int_arg("dim", dim, 1)
    n_queries = _int_arg("n_queries", n_queries, 0)
    k = _int_arg("k", k, 0)
    seed = _int_arg("seed", seed, 0)
    index, build_seconds, queries, truth, params = _prepare(
        index_type, n, dim, n_queries, k, index_params, seed
    )
    fields = _score_run(index, queries, truth, k, search_params)
    report = {
        "index_type": str(index_type),
        "n": n,
        "dim": dim,
        "n_queries": n_queries,
        "k": k,
        "metric": BENCH_METRIC,
        "seed": seed,
        "index_params": _jsonable(dict(index_params or {})),
        "effective_index_params": _jsonable(params),
        "search_params": _jsonable(dict(search_params or {})),
        "build_seconds": float(build_seconds),
    }
    report.update(fields)
    return _jsonable(report)  # type: ignore[return-value]


def sweep(
    index_type: str,
    n: int,
    dim: int,
    grid: dict[str, list],
    n_queries: int = 200,
    k: int = 10,
    index_params: dict | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Sweep search parameters and report recall against distance work.

    The data set, the ground truth and the index are built exactly once; only
    the search parameters vary.  The combinations are visited in the order of
    :func:`itertools.product` over ``grid``'s values.

    Args:
        index_type: ``"flat"``, ``"hnsw"`` or ``"ivfpq"``.
        n: Number of vectors to index.
        dim: Vector dimensionality.
        grid: Mapping of search parameter name to the values to try, e.g.
            ``{"ef": [10, 50, 100]}``.  An empty mapping yields a single run
            with no extra search parameters.
        n_queries: Number of query vectors.
        k: Number of neighbours per query.
        index_params: Keyword arguments for the index constructor.
        seed: Seed of the data generator.

    Returns:
        A list of dictionaries, one per parameter combination, each with at
        least the keys ``search_params``, ``recall`` and
        ``avg_distance_computations``.

    Raises:
        ValueError: If an argument or the index type is invalid.
    """
    n = _int_arg("n", n, 0)
    dim = _int_arg("dim", dim, 1)
    n_queries = _int_arg("n_queries", n_queries, 0)
    k = _int_arg("k", k, 0)
    seed = _int_arg("seed", seed, 0)
    if not isinstance(grid, dict):
        raise ValueError(f"grid must be a dict, got {grid!r}")
    keys = list(grid.keys())
    value_lists: list[Iterable] = []
    for key in keys:
        values = grid[key]
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            raise ValueError(f"grid[{key!r}] must be a sequence of values")
        value_lists.append(list(values))
    index, _, queries, truth, _ = _prepare(
        index_type, n, dim, n_queries, k, index_params, seed
    )
    results: list[dict[str, Any]] = []
    for combo in product(*value_lists):
        params = dict(zip(keys, combo))
        fields = _score_run(index, queries, truth, k, params)
        entry = {"search_params": _jsonable(params)}
        entry.update(fields)
        results.append(_jsonable(entry))  # type: ignore[arg-type]
    return results
