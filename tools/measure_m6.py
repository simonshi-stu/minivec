"""Collect the recall / cost numbers quoted in README.md (run with run_python)."""
from __future__ import annotations

import json
import time

import numpy as np

from minivec.bench import ground_truth, make_clustered, recall_at_k, run_benchmark, sweep
from minivec.index.ivfpq import IVFPQIndex


def bench_json(**kwargs: object) -> dict:
    report = run_benchmark(**kwargs)  # type: ignore[arg-type]
    return {
        "index": report["index_type"],
        "n": report["n"],
        "dim": report["dim"],
        "k": report["k"],
        "search_params": report["search_params"],
        "build_seconds": round(report["build_seconds"], 2),
        "recall": round(report["recall"], 4),
        "avg_distance_computations": round(report["avg_distance_computations"], 1),
        "qps": round(report["qps"], 1),
        "latency_ms": {k: round(v, 3) for k, v in report["latency_ms"].items()},
    }


def main() -> int:
    n, dim = 5000, 32
    print(json.dumps(bench_json(index_type="flat", n=n, dim=dim)))
    print(
        json.dumps(
            bench_json(
                index_type="hnsw", n=n, dim=dim, search_params={"ef": 100}
            )
        )
    )
    hnsw_sweep = sweep("hnsw", n, dim, {"ef": [10, 32, 100]})
    print(
        json.dumps(
            [
                {
                    "ef": r["search_params"]["ef"],
                    "recall": round(r["recall"], 4),
                    "dc": round(r["avg_distance_computations"], 1),
                }
                for r in hnsw_sweep
            ]
        )
    )
    ivf_sweep = sweep("ivfpq", n, dim, {"nprobe": [4, 8, 16], "rerank": [0, 4]})
    print(
        json.dumps(
            [
                {
                    "nprobe": r["search_params"]["nprobe"],
                    "rerank": r["search_params"]["rerank"],
                    "recall": round(r["recall"], 4),
                    "dc": round(r["avg_distance_computations"], 1),
                }
                for r in ivf_sweep
            ]
        )
    )

    # memory footprint of the IVF-PQ codes vs the raw vectors
    data = make_clustered(n + 200, dim, seed=0)
    base, queries = data[:n], data[n:]
    truth = ground_truth(base, queries, 10, "l2")
    idx = IVFPQIndex(dim, nlist=64, m=8, nbits=8, nprobe=8, seed=0)
    t0 = time.perf_counter()
    idx.train(base)
    idx.add(base, np.arange(n, dtype=np.int64))
    train_seconds = time.perf_counter() - t0
    mem = idx.memory_bytes()
    print(
        json.dumps(
            {
                "ivfpq_train_seconds": round(train_seconds, 2),
                "memory_bytes": mem,
                "raw_bytes_per_vector": dim * 4,
                "code_bytes_per_vector": mem["codes"] / n,
                "ratio": round(mem["codes"] / (dim * 4 * n), 4),
            }
        )
    )
    for rerank in (0, 4):
        idx.reset_stats()
        ids, _ = idx.search(queries, 10, rerank=rerank)
        print(
            json.dumps(
                {
                    "ivfpq_rerank": rerank,
                    "recall": round(recall_at_k(ids, truth), 4),
                    "dc": round(idx.stats["distance_computations"] / queries.shape[0], 1),
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
