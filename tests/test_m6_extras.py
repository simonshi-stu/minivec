"""Extra tests for milestone M6: benchmarks, CLI bench command and packaging."""

from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from minivec.bench import (
    ground_truth,
    latency_percentiles,
    make_clustered,
    recall_at_k,
    run_benchmark,
    sweep,
)
from minivec.cli import main

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------
# datasets
# ----------------------------------------------------------------------


def test_make_clustered_shape_and_dtype():
    data = make_clustered(120, 8, seed=3)
    assert data.shape == (120, 8)
    assert data.dtype == np.float32
    assert np.isfinite(data).all()


def test_make_clustered_is_reproducible():
    a = make_clustered(50, 6, seed=11)
    b = make_clustered(50, 6, seed=11)
    c = make_clustered(50, 6, seed=12)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_make_clustered_noise_scale_and_centres():
    # a single cluster in one dimension is exactly ``centre + N(0, 0.3)``
    single = make_clustered(20000, 1, n_clusters=1, seed=0)
    assert abs(float(single.std()) - 0.3) < 0.02
    # many clusters: the spread is dominated by the N(0, 1) centres
    many = make_clustered(20000, 1, n_clusters=500, seed=0)
    assert 0.9 < float(many.std()) < 1.2
    # the generator really clusters: the same cluster parameters on a fixed seed
    # give points that are far closer to each other than uniform noise would be
    clustered = make_clustered(2000, 8, n_clusters=2, seed=0)
    pair = np.linalg.norm(clustered[:, None, :] - clustered[None, :, :], axis=2)
    np.fill_diagonal(pair, np.inf)
    assert float(np.median(pair.min(axis=1))) < 1.0


def test_make_clustered_edge_cases():
    empty = make_clustered(0, 4)
    assert empty.shape == (0, 4)
    assert empty.dtype == np.float32
    assert make_clustered(5, 3, n_clusters=50).shape == (5, 3)
    for kwargs in ({"n": -1}, {"dim": 0}, {"n_clusters": 0}, {"seed": -1}):
        args = {"n": 4, "dim": 3, **kwargs}
        with pytest.raises(ValueError):
            make_clustered(**args)


def test_ground_truth_matches_brute_force():
    rng = np.random.default_rng(0)
    base = rng.standard_normal((80, 6)).astype(np.float32)
    queries = rng.standard_normal((5, 6)).astype(np.float32)
    for metric in ("l2", "ip", "cosine"):
        truth = ground_truth(base, queries, 4, metric)
        assert truth.shape == (5, 4)
        assert truth.dtype == np.int64
        for row, query in enumerate(queries):
            if metric == "l2":
                d = ((base - query) ** 2).sum(axis=1)
            elif metric == "ip":
                d = -(base @ query)
            else:
                bn = base / np.linalg.norm(base, axis=1, keepdims=True)
                q = query / np.linalg.norm(query)
                d = 1.0 - bn @ q
            expected = np.argsort(d, kind="stable")[:4]
            assert truth[row].tolist() == [int(x) for x in expected]


def test_ground_truth_padding_and_errors():
    base = np.arange(6, dtype=np.float32).reshape(3, 2)
    queries = np.array([[0.0, 0.0]], dtype=np.float32)
    truth = ground_truth(base, queries, 5, "l2")
    assert truth.shape == (1, 5)
    assert -1 in truth[0].tolist()
    assert ground_truth(base, queries[0], 2, "l2").shape == (1, 2)
    with pytest.raises(ValueError):
        ground_truth(base, np.zeros((2, 5), dtype=np.float32), 2, "l2")
    with pytest.raises(ValueError):
        ground_truth(base, queries, 2, "nope")
    with pytest.raises(ValueError):
        ground_truth(base, queries, -1, "l2")


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------


def test_recall_at_k_public_example():
    pred = np.array([[1, 2], [3, 9]])
    truth = np.array([[2, 1], [3, 4]])
    assert recall_at_k(pred, truth) == pytest.approx(0.75)


def test_recall_at_k_padding_is_ignored():
    pred = np.array([[1, 2, -1], [4, 5, -1]])
    truth = np.array([[1, 2, -1], [4, 5, -1]])
    assert recall_at_k(pred, truth) == pytest.approx(2.0 / 3.0)
    # a full hit is exactly 1.0
    assert recall_at_k(np.array([[1, 2]]), np.array([[2, 1]])) == 1.0
    assert recall_at_k(np.array([[1, 2]]), np.array([[3, 4]])) == 0.0


def test_recall_at_k_errors_and_empty():
    with pytest.raises(ValueError):
        recall_at_k(np.array([1, 2]), np.array([[1, 2]]))
    with pytest.raises(ValueError):
        recall_at_k(np.array([[1, 2], [3, 4]]), np.array([[1, 2]]))
    assert recall_at_k(np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)) == 0.0


def test_latency_percentiles_units_and_keys():
    out = latency_percentiles([0.001, 0.002, 0.003, 0.004])
    assert set(out) == {"p50", "95" and "p95", "p99"}
    assert out["p50"] == pytest.approx(2.5)
    assert out["p95"] == pytest.approx(3.85, abs=1e-6)
    assert out["p99"] >= out["p95"] >= out["p50"]
    single = latency_percentiles([0.5])
    assert single == {"p50": 500.0, "p95": 500.0, "p99": 500.0}
    assert latency_percentiles([]) == {"p50": 0.0, "p95": 0.0, "p99": 0.0}


# ----------------------------------------------------------------------
# run_benchmark / sweep
# ----------------------------------------------------------------------


def test_run_benchmark_flat_is_exact():
    report = run_benchmark("flat", 250, 8, n_queries=20, k=5, seed=1)
    assert report["recall"] == 1.0
    assert report["avg_distance_computations"] == pytest.approx(250.0)
    assert report["build_seconds"] > 0.0
    assert report["qps"] > 0.0
    assert set(report["latency_ms"]) == {"p50", "p95", "p99"}
    text = json.dumps(report)
    assert json.loads(text)["recall"] == 1.0


def test_run_benchmark_hnsw_is_cheaper_than_flat():
    flat = run_benchmark("flat", 400, 8, n_queries=20, k=5, seed=2)
    hnsw = run_benchmark("hnsw", 400, 8, n_queries=20, k=5, seed=2)
    assert hnsw["recall"] >= 0.9
    assert hnsw["avg_distance_computations"] < flat["avg_distance_computations"]
    tuned = run_benchmark(
        "hnsw", 400, 8, n_queries=20, k=5, search_params={"ef": 5}, seed=2
    )
    assert tuned["avg_distance_computations"] <= hnsw["avg_distance_computations"]
    assert json.dumps(tuned)


def test_run_benchmark_ivfpq_small_dataset():
    report = run_benchmark("ivfpq", 400, 8, n_queries=20, k=5, seed=0)
    assert 0.0 <= report["recall"] <= 1.0
    assert report["avg_distance_computations"] > 0.0
    reranked = run_benchmark(
        "ivfpq", 400, 8, n_queries=20, k=5, search_params={"rerank": 4}, seed=0
    )
    assert reranked["recall"] >= report["recall"]
    json.dumps(report)


def test_run_benchmark_rejects_bad_arguments():
    with pytest.raises(ValueError):
        run_benchmark("nope", 10, 4)
    with pytest.raises(ValueError):
        run_benchmark("flat", -1, 4)
    with pytest.raises(ValueError):
        run_benchmark("flat", 10, 0)


def test_run_benchmark_is_deterministic():
    a = run_benchmark("hnsw", 200, 6, n_queries=10, k=3, seed=5)
    b = run_benchmark("hnsw", 200, 6, n_queries=10, k=3, seed=5)
    assert a["recall"] == b["recall"]
    assert a["avg_distance_computations"] == b["avg_distance_computations"]


def test_sweep_order_and_keys():
    grid = {"ef": [8, 32]}
    results = sweep("hnsw", 300, 8, grid, n_queries=10)
    assert [r["search_params"] for r in results] == [{"ef": 8}, {"ef": 32}]
    for entry in results:
        assert {"search_params", "recall", "avg_distance_computations"} <= set(entry)
    json.dumps(results)
    # the larger beam may not be cheaper
    assert (
        results[0]["avg_distance_computations"]
        < results[1]["avg_distance_computations"]
    )
    assert results[1]["recall"] >= results[0]["recall"]


def test_sweep_matches_itertools_product():
    grid = {"nprobe": [2, 4], "rerank": [0, 2]}
    results = sweep("ivfpq", 400, 8, grid, n_queries=10)
    expected = [
        {"nprobe": a, "rerank": b}
        for a, b in itertools.product(grid["nprobe"], grid["rerank"])
    ]
    assert [r["search_params"] for r in results] == expected


def test_sweep_empty_grid_and_errors():
    results = sweep("flat", 50, 4, {}, n_queries=5)
    assert len(results) == 1 and results[0]["search_params"] == {}
    assert results[0]["recall"] == 1.0
    with pytest.raises(ValueError):
        sweep("flat", 50, 4, [], n_queries=5)
    with pytest.raises(ValueError):
        sweep("nope", 50, 4, {"ef": [1]}, n_queries=5)


def test_sweep_builds_the_index_only_once(monkeypatch):
    import minivec.bench.run as bench_run

    calls = []
    original = bench_run.create_index

    def counting(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(bench_run, "create_index", counting)
    sweep("hnsw", 150, 6, {"ef": [4, 8, 16]}, n_queries=5)
    assert len(calls) == 1


def test_run_benchmark_reports_effective_ivfpq_params():
    report = run_benchmark("ivfpq", 20, 6, n_queries=3, k=2)
    effective = report["effective_index_params"]
    assert effective["m"] == 6 and effective["nlist"] >= 1
    assert report["index_params"] == {}
    explicit = run_benchmark(
        "ivfpq", 60, 8, n_queries=3, k=2,
        index_params={"nlist": 4, "m": 4, "nbits": 4},
    )
    assert explicit["effective_index_params"] == {"nlist": 4, "m": 4, "nbits": 4}
    assert explicit["index_params"] == {"nlist": 4, "m": 4, "nbits": 4}


# ----------------------------------------------------------------------
# CLI bench command
# ----------------------------------------------------------------------


def test_cli_bench_writes_file(tmp_path, capsys):
    out = tmp_path / "sub" / "report.json"
    code = main(
        ["bench", "--n", "200", "--dim", "8", "--index", "flat", "--out", str(out),
         "--queries", "10", "--k", "4"]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["recall"] == 1.0
    assert report["n"] == 200 and report["k"] == 4 and report["n_queries"] == 10
    assert capsys.readouterr().out == ""


def test_cli_bench_prints_json(capsys):
    code = main(["bench", "--n", "120", "--dim", "6", "--index", "flat", "--queries", "5"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert {"build_seconds", "recall", "qps", "latency_ms"} <= set(report)


def test_cli_bench_hnsw_and_bad_index(capsys):
    code = main(["bench", "--n", "120", "--dim", "6", "--index", "hnsw", "--queries", "5"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["index_type"] == "hnsw"
    code = main(["bench", "--n", "12", "--dim", "6", "--index", "nope", "--queries", "2"])
    assert code == 1
    assert "nope" in capsys.readouterr().err


# ----------------------------------------------------------------------
# packaging deliverables
# ----------------------------------------------------------------------


def test_pyproject_declares_script_entry_point():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project.scripts]" in text
    assert 'minivec = "minivec.cli:main"' in text
    for forbidden in ("faiss", "hnswlib", "annoy", "scikit-learn", "scipy"):
        assert forbidden not in text


def test_readme_documents_indexes_and_wal():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(text) >= 1500
    for needle in ("HNSW", "IVF-PQ", "Flat", "WAL", "recall"):
        assert needle in text


def test_bench_modules_are_fully_documented_and_annotated():
    """Every public function of the bench package has a docstring and typing."""
    for name in ("datasets.py", "metrics.py", "run.py"):
        path = ROOT / "minivec" / "bench" / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_") and node.name != "__init__":
                continue
            assert ast.get_docstring(node), f"{name}:{node.lineno} {node.name}"
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                assert arg.annotation is not None, f"{name}:{node.name}({arg.arg})"
            assert node.returns is not None, f"{name}:{node.name} return"


def test_bench_helpers_are_importable_from_the_package():
    import minivec.bench as bench

    for attr in (
        "make_clustered",
        "ground_truth",
        "recall_at_k",
        "latency_percentiles",
        "run_benchmark",
        "sweep",
    ):
        assert callable(getattr(bench, attr))
