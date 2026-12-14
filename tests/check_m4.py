"""Manual M4 acceptance-style benchmark for k-means / PQ / IVF-PQ.

Run with ``run_python tests/check_m4.py``.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from minivec.index.flat import FlatIndex
from minivec.index.ivfpq import IVFPQIndex
from minivec.index.kmeans import assign, kmeans
from minivec.index.pq import ProductQuantizer


def clustered(n: int, dim: int, n_clusters: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    which = rng.integers(0, n_clusters, size=n)
    return (centers[which] + 0.3 * rng.standard_normal((n, dim))).astype(np.float32)


def gaussian(n: int, dim: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def recall(pred: np.ndarray, truth: np.ndarray) -> float:
    total = 0.0
    for p, t in zip(pred.tolist(), truth.tolist()):
        ps = set(p) - {-1}
        ts = set(t) - {-1}
        if not ts:
            continue
        total += len(ps & ts) / len(ts)
    return total / len(pred)


def kmeans_report() -> None:
    X = clustered(1000, 16, 16, seed=0)
    previous = None
    print("kmeans objective (k=16):")
    for n_iter in [0, 1, 2, 4, 8, 16, 32]:
        C, labels = kmeans(X, 16, n_iter=n_iter, seed=0)
        value = float(((X - C[labels]) ** 2).sum())
        empty = 16 - len(np.unique(labels))
        monotone = "" if previous is None else ("ok" if value <= previous + 1e-9 else "RISING")
        print(f"  n_iter={n_iter:3d} obj={value:12.2f} empty_clusters={empty} {monotone}")
        assert np.array_equal(assign(X, C), labels)
        previous = value


def pq_report() -> None:
    X = clustered(4000, 32, 50, seed=1)
    pq = ProductQuantizer(32, 8)
    t0 = time.perf_counter()
    pq.train(X, seed=0)
    train = time.perf_counter() - t0
    codes = pq.encode(X)
    err = float(((X - pq.decode(codes)) ** 2).sum())
    rng = np.random.default_rng(0)
    rand_pq = ProductQuantizer(32, 8)
    rand_pq._codebooks = rng.standard_normal(pq.codebooks.shape).astype(np.float32) * 0.3
    rand_err = float(
        ((X - rand_pq.decode(rand_pq.encode(X))) ** 2).sum()
    )
    print(
        f"pq 32x8: train={train:5.2f}s err={err:10.1f} random_err={rand_err:10.1f} "
        f"codes/raw=1/{X.nbytes / codes.nbytes:.1f}"
    )
    assert err < rand_err
    assert codes.nbytes * 12 <= X.nbytes


def ivfpq_report(kind: str, n: int = 8000, dim: int = 32, nq: int = 200, k: int = 10) -> None:
    data = clustered(n + nq, dim) if kind == "clustered" else gaussian(n + nq, dim)
    base, queries = data[:n], data[n:]
    flat = FlatIndex(dim)
    flat.add(base, np.arange(n, dtype=np.int64))
    truth, _ = flat.search(queries, k)

    idx = IVFPQIndex(dim, nlist=64, m=8, nbits=8, nprobe=8, seed=0)
    t0 = time.perf_counter()
    idx.train(base)
    train = time.perf_counter() - t0
    t0 = time.perf_counter()
    idx.add(base, np.arange(n, dtype=np.int64))
    add = time.perf_counter() - t0
    mem = idx.memory_bytes()

    idx.reset_stats()
    t0 = time.perf_counter()
    ids, _ = idx.search(queries, k)
    qt = time.perf_counter() - t0
    approx = recall(ids, truth)
    dc = idx.stats["distance_computations"] / nq

    ids_r, _ = idx.search(queries, k, rerank=4)
    reranked = recall(ids_r, truth)

    print(
        f"{kind:9s} n={n} dim={dim} nlist=64 m=8 nprobe=8: train={train:5.2f}s "
        f"add={add:5.2f}s query={qt:5.2f}s recall@{k}={approx:.4f} "
        f"rerank4={reranked:.4f} dist_comp={dc:7.0f} "
        f"codes/raw=1/{base.nbytes / mem['codes']:.1f}"
    )
    assert approx >= 0.55, approx
    assert reranked >= 0.90, reranked
    assert mem["codes"] * 12 <= base.nbytes

    # filtered search
    allowed = set(int(i) for i in np.random.default_rng(3).choice(n, size=n // 20, replace=False))
    ids_f, _ = idx.search(queries[:50], k, allowed=allowed)
    bad = [int(x) for x in ids_f.ravel().tolist() if x >= 0 and int(x) not in allowed]
    assert not bad, f"filtered search returned disallowed ids: {bad[:5]}"
    rows = np.array(sorted(allowed), dtype=np.int64)
    small = FlatIndex(dim)
    small.add(base[rows], rows)
    truth_f, _ = small.search(queries[:50], k)
    print(f"  filtered ({len(allowed)} allowed): recall@{k}={recall(ids_f, truth_f):.4f}")

    # deletions
    victims = np.random.default_rng(1).choice(n, size=n // 10, replace=False)
    idx.remove(victims.astype(np.int64))
    ids_d, _ = idx.search(queries[:50], k, rerank=4)
    assert not np.isin(ids_d, victims).any(), "deleted ids returned!"
    live = np.setdiff1d(np.arange(n, dtype=np.int64), victims.astype(np.int64))
    live_flat = FlatIndex(dim)
    live_flat.add(base[live], live)
    truth_d, _ = live_flat.search(queries[:50], k)
    print(
        f"  after removing {len(victims)}: recall@{k}={recall(ids_d, truth_d):.4f} "
        f"len={len(idx)}"
    )

    # state_dict round trip
    clone = IVFPQIndex.from_state_dict(idx.state_dict())
    a_ids, a_d = idx.search(queries[:20], k, nprobe=4, rerank=2)
    b_ids, b_d = clone.search(queries[:20], k, nprobe=4, rerank=2)
    assert np.array_equal(a_ids, b_ids) and np.allclose(a_d, b_d)
    print("  state_dict round trip: ok")


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "clustered"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    kmeans_report()
    pq_report()
    ivfpq_report(kind, n=n)
