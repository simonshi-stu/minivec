"""M6: benchmarks, CLI bench, packaging, performance budget, end-to-end."""
import inspect
import json
import re
import time
from pathlib import Path

import numpy as np
import pytest

from _util import brute, clustered, recall

import minivec

PKG = Path(minivec.__file__).resolve().parent
ROOT = PKG.parent


def run_cli(argv):
    from minivec.cli import main
    try:
        return main(argv)
    except SystemExit as exc:
        return exc.code


# ---- bench helpers ---------------------------------------------------
def test_make_clustered():
    from minivec.bench.datasets import make_clustered
    a = make_clustered(500, 16, n_clusters=10, seed=3)
    assert a.shape == (500, 16) and a.dtype == np.float32
    assert np.array_equal(a, make_clustered(500, 16, n_clusters=10, seed=3))
    assert not np.array_equal(a, make_clustered(500, 16, n_clusters=10, seed=4))
    assert np.isfinite(a).all()


def test_make_clustered_has_cluster_structure():
    from minivec.bench.datasets import make_clustered
    a = make_clustered(2000, 16, n_clusters=5, seed=0)
    idx, d = brute(a[:50], a, 2)
    nearest = d[:, 1].mean()
    overall = ((a[:50, None, :] - a[None, :200, :]) ** 2).sum(-1).mean()
    assert nearest < 0.5 * overall


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_ground_truth(metric):
    from minivec.bench.datasets import ground_truth
    data = clustered(600, 12, seed=1)
    got = ground_truth(data[:500], data[500:], 7, metric)
    assert got.shape == (100, 7)
    assert np.array_equal(got, brute(data[500:], data[:500], 7, metric)[0])


def test_recall_at_k():
    from minivec.bench.metrics import recall_at_k
    truth = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    assert recall_at_k(truth, truth) == 1.0
    assert recall_at_k(np.array([[4, 3, 2, 1], [8, 7, 6, 5]]), truth) == 1.0
    assert recall_at_k(np.array([[1, 2, 9, 9], [0, 0, 0, 0]]), truth) == pytest.approx(0.25)
    assert recall_at_k(np.array([[1, -1, -1, -1], [5, 6, -1, -1]]), truth) == pytest.approx(3 / 8)
    assert recall_at_k(np.full((2, 4), -1), np.array([[-1, 2, 3, 4], [5, 6, 7, 8]])) == 0.0


def test_latency_percentiles():
    from minivec.bench.metrics import latency_percentiles
    out = latency_percentiles([0.002] * 50)
    assert set(out) >= {"p50", "p95", "p99"}
    assert out["p50"] == pytest.approx(2.0) and out["p99"] == pytest.approx(2.0)
    out = latency_percentiles([i / 1000 for i in range(1, 101)])
    assert out["p50"] <= out["p95"] <= out["p99"]
    assert 45 <= out["p50"] <= 55 and 94 <= out["p95"] <= 96.5 and 98 <= out["p99"] <= 100


REPORT_KEYS = {"build_seconds", "recall", "avg_distance_computations", "qps", "latency_ms"}


def test_run_benchmark_flat():
    from minivec.bench.run import run_benchmark
    rep = run_benchmark("flat", 800, 16, n_queries=40, k=5)
    assert REPORT_KEYS <= set(rep)
    assert rep["recall"] == pytest.approx(1.0)
    assert rep["avg_distance_computations"] == pytest.approx(800)
    assert rep["qps"] > 0 and rep["build_seconds"] >= 0
    assert {"p50", "p95", "p99"} <= set(rep["latency_ms"])
    json.dumps(rep)


def test_run_benchmark_hnsw():
    from minivec.bench.run import run_benchmark
    rep = run_benchmark("hnsw", 1500, 16, n_queries=50, k=10,
                        index_params={"M": 12, "ef_construction": 80}, search_params={"ef": 80})
    assert rep["recall"] >= 0.9
    assert 0 < rep["avg_distance_computations"] < 0.5 * 1500
    json.dumps(rep)


def test_run_benchmark_ivfpq():
    from minivec.bench.run import run_benchmark
    rep = run_benchmark("ivfpq", 2000, 16, n_queries=50, k=10,
                        index_params={"nlist": 16, "m": 4}, search_params={"nprobe": 8, "rerank": 5})
    assert rep["recall"] >= 0.85
    json.dumps(rep)


def test_run_benchmark_search_params_matter():
    from minivec.bench.run import run_benchmark
    lo = run_benchmark("hnsw", 1500, 16, n_queries=30, search_params={"ef": 10})
    hi = run_benchmark("hnsw", 1500, 16, n_queries=30, search_params={"ef": 200})
    assert hi["avg_distance_computations"] > lo["avg_distance_computations"]


def test_sweep():
    from minivec.bench.run import sweep
    rows = sweep("hnsw", 1200, 16, {"ef": [10, 40, 160]})
    assert len(rows) == 3
    assert [r["search_params"] for r in rows] == [{"ef": 10}, {"ef": 40}, {"ef": 160}]
    assert all("recall" in r and "avg_distance_computations" in r for r in rows)
    costs = [r["avg_distance_computations"] for r in rows]
    assert costs == sorted(costs) and costs[0] < costs[-1]
    assert rows[-1]["recall"] >= rows[0]["recall"]
    assert len(sweep("ivfpq", 1500, 16, {"nprobe": [1, 4], "rerank": [0, 4]})) == 4


def test_cli_bench_writes_json(tmp_path):
    out = tmp_path / "report.json"
    assert run_cli(["bench", "--n", "600", "--dim", "16", "--index", "hnsw", "--out", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert REPORT_KEYS <= set(rep)
    assert rep["recall"] >= 0.8


def test_cli_bench_flat(tmp_path):
    out = tmp_path / "flat.json"
    assert run_cli(["bench", "--n", "300", "--dim", "8", "--index", "flat", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["recall"] == pytest.approx(1.0)


# ---- packaging and hygiene ------------------------------------------
def test_top_level_exports():
    from minivec import (Collection, Database, FlatIndex, Hit, HNSWIndex,  # noqa: F401
                         IVFPQIndex)


EXPECTED_FILES = [
    "__init__.py", "distance.py", "topk.py", "filter.py", "collection.py", "db.py", "cli.py",
    "index/__init__.py", "index/base.py", "index/flat.py", "index/hnsw.py", "index/kmeans.py",
    "index/pq.py", "index/ivfpq.py", "storage/wal.py", "storage/snapshot.py",
    "server/app.py", "server/schemas.py", "server/rwlock.py",
    "bench/datasets.py", "bench/metrics.py", "bench/run.py",
]


@pytest.mark.parametrize("rel", EXPECTED_FILES)
def test_layout(rel):
    assert (PKG / rel).is_file()


def test_no_forbidden_dependencies():
    banned = re.compile(r"^\s*(?:from|import)\s+(faiss|hnswlib|annoy|sklearn|scipy|nmslib|pynndescent)\b", re.M)
    hits = [str(p.relative_to(PKG)) for p in PKG.rglob("*.py") if banned.search(p.read_text(encoding="utf-8"))]
    assert not hits, hits


def test_readme():
    readme = ROOT / "README.md"
    assert readme.is_file()
    text = readme.read_text(encoding="utf-8")
    assert len(text) >= 1500
    lowered = text.lower()
    assert "hnsw" in lowered and "ivf" in lowered and "wal" in lowered
    assert "recall" in lowered or "召回" in text


def test_pyproject_declares_entry_point():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "minivec.cli:main" in text


PUBLIC_MODULES = ["minivec.distance", "minivec.topk", "minivec.filter", "minivec.index.kmeans",
                  "minivec.bench.datasets", "minivec.bench.metrics", "minivec.bench.run",
                  "minivec.storage.snapshot"]


@pytest.mark.parametrize("modname", PUBLIC_MODULES)
def test_public_functions_documented_and_annotated(modname):
    import importlib
    mod = importlib.import_module(modname)
    funcs = [f for n, f in vars(mod).items()
             if inspect.isfunction(f) and f.__module__ == modname and not n.startswith("_")]
    assert funcs
    for f in funcs:
        assert f.__doc__ and f.__doc__.strip(), f"{modname}.{f.__name__} has no docstring"
        sig = inspect.signature(f)
        assert sig.return_annotation is not inspect.Signature.empty, f"{modname}.{f.__name__} lacks a return annotation"
        for p in sig.parameters.values():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            assert p.annotation is not inspect.Parameter.empty, f"{modname}.{f.__name__}({p.name}) is not annotated"


@pytest.mark.parametrize("modname,clsname", [
    ("minivec.index.flat", "FlatIndex"), ("minivec.index.hnsw", "HNSWIndex"), ("minivec.index.ivfpq", "IVFPQIndex"),
    ("minivec.index.pq", "ProductQuantizer"), ("minivec.collection", "Collection"), ("minivec.db", "Database"),
    ("minivec.storage.wal", "WriteAheadLog"), ("minivec.server.rwlock", "RWLock"),
])
def test_public_classes_documented(modname, clsname):
    import importlib
    cls = getattr(importlib.import_module(modname), clsname)
    assert cls.__doc__ and cls.__doc__.strip()


# ---- performance budget ---------------------------------------------
def test_hnsw_build_budget_and_quality():
    from minivec.index.hnsw import HNSWIndex
    n, d = 5000, 32
    data = clustered(n + 100, d, seed=7)
    idx = HNSWIndex(d, "l2", M=16, ef_construction=200, seed=0)
    start = time.perf_counter()
    idx.add(data[:n], np.arange(n, dtype=np.int64))
    elapsed = time.perf_counter() - start
    assert elapsed <= 120, f"build took {elapsed:.1f}s"
    idx.reset_stats()
    ids, _ = idx.search(data[n:], 10, ef=100)
    assert recall(ids, brute(data[n:], data[:n], 10)[0]) >= 0.95
    assert idx.stats["distance_computations"] / 100 <= 0.25 * n


def test_flat_batch_search_is_vectorised():
    from minivec.index.flat import FlatIndex
    data = clustered(20500, 64, seed=8)
    idx = FlatIndex(64)
    idx.add(data[:20000], np.arange(20000, dtype=np.int64))
    start = time.perf_counter()
    ids, _ = idx.search(data[20000:], 10)
    assert time.perf_counter() - start <= 10
    assert np.array_equal(ids[:20], brute(data[20000:20020], data[:20000], 10)[0])


# ---- end to end ------------------------------------------------------
def test_end_to_end(tmp_path):
    from minivec import Database
    data = clustered(2100, 16, seed=9)
    base, q = data[:2000], data[2000:]
    ids = [f"item-{i}" for i in range(2000)]
    metas = [{"shard": i % 4, "even": i % 2 == 0} for i in range(2000)]
    configs = {
        "flat": ("flat", {}, {}),
        "graph": ("hnsw", {"M": 12, "ef_construction": 80}, {"ef": 100}),
        "quant": ("ivfpq", {"nlist": 16, "m": 4}, {"nprobe": 16, "rerank": 8}),
    }
    with Database(tmp_path / "db") as db:
        for name, (kind, params, _) in configs.items():
            col = db.create_collection(name, 16, index_type=kind, index_params=params)
            col.add(ids, base, metas)
            col.train()
            col.delete(filter={"shard": 3})
    keep = np.array([i for i in range(2000) if i % 4 != 3])
    even = np.array([i for i in keep if i % 2 == 0])
    with Database(tmp_path / "db") as db:
        assert db.list_collections() == ["flat", "graph", "quant"]
        for name, (_, _, search) in configs.items():
            col = db.get_collection(name)
            assert col.count() == 1500
            got = np.array([[int(h.id[5:]) for h in row] for row in col.query(q, k=10, **search)])
            assert recall(got, keep[brute(q, base[keep], 10)[0]]) >= 0.9, name
            got = np.array([[int(h.id[5:]) for h in row] for row in col.query(q, k=5, filter={"even": True}, **search)])
            assert (got % 2 == 0).all() and (got % 4 != 3).all()
            assert recall(got, even[brute(q, base[even], 5)[0]]) >= 0.85, name
