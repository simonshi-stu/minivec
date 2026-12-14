"""Public sample tests for M6."""
import json

from minivec.bench.metrics import recall_at_k
from minivec.bench.run import run_benchmark


def test_recall_at_k():
    import numpy as np
    assert recall_at_k(np.array([[1, 2], [3, 9]]), np.array([[2, 1], [3, 4]])) == 0.75


def test_run_benchmark_keys():
    rep = run_benchmark("flat", 300, 8, n_queries=20, k=5)
    assert {"build_seconds", "recall", "avg_distance_computations", "qps", "latency_ms"} <= set(rep)
    json.dumps(rep)


def test_cli_bench(tmp_path):
    from minivec.cli import main
    out = tmp_path / "r.json"
    assert main(["bench", "--n", "300", "--dim", "8", "--index", "flat", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["recall"] == 1.0
