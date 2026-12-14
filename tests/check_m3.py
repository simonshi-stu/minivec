"""Manual M3 acceptance-style benchmark for HNSW (run with run_python)."""

import sys
import time

import numpy as np

from minivec.index.flat import FlatIndex
from minivec.index.hnsw import HNSWIndex


def clustered(n, dim, n_clusters=50, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    which = rng.integers(0, n_clusters, size=n)
    return (centers[which] + 0.3 * rng.standard_normal((n, dim))).astype(np.float32)


def gaussian(n, dim, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def recall(pred, truth):
    total = 0.0
    for p, t in zip(pred.tolist(), truth.tolist()):
        ps = set(p) - {-1}
        ts = set(t) - {-1}
        if not ts:
            continue
        total += len(ps & ts) / len(ts)
    return total / len(pred)


def run(kind, n=5000, dim=32, nq=200, k=10, ef=100, M=16, efc=200):
    data = clustered(n + nq, dim) if kind == "clustered" else gaussian(n + nq, dim)
    base, queries = data[:n], data[n:]
    flat = FlatIndex(dim)
    flat.add(base, np.arange(n, dtype=np.int64))
    truth, _ = flat.search(queries, k)

    idx = HNSWIndex(dim, M=M, ef_construction=efc, seed=0)
    t0 = time.perf_counter()
    idx.add(base, np.arange(n, dtype=np.int64))
    build = time.perf_counter() - t0
    idx.reset_stats()
    t1 = time.perf_counter()
    ids, _ = idx.search(queries, k, ef=ef)
    qt = time.perf_counter() - t1
    r = recall(ids, truth)
    dc = idx.stats["distance_computations"] / nq
    print(
        f"{kind:9s} n={n} dim={dim} M={M} efc={efc} ef={ef}: build={build:6.1f}s "
        f"query={qt:5.2f}s recall@{k}={r:.4f} dist_comp={dc:7.1f} "
        f"({100 * dc / n:5.1f}% of n)"
    )
    return idx, base, queries, flat, truth


def delete_check(idx, base, queries, truth, k=10, ef=100, frac=0.3):
    n = base.shape[0]
    rng = np.random.default_rng(1)
    victims = rng.choice(n, size=int(n * frac), replace=False)
    removed = idx.remove(victims.astype(np.int64))
    live = np.ones(n, dtype=bool)
    live[victims] = False
    live_rows = np.nonzero(live)[0]
    flat = FlatIndex(base.shape[1])
    flat.add(base[live_rows], live_rows.astype(np.int64))
    truth, _ = flat.search(queries, k)
    idx.reset_stats()
    ids, _ = idx.search(queries, k, ef=ef)
    assert not np.isin(ids, victims).any(), "deleted ids returned!"
    r = recall(ids, truth)
    dc = idx.stats["distance_computations"] / queries.shape[0]
    print(
        f"after removing {removed} ({100 * frac:.0f}%): recall@{k}={r:.4f} "
        f"dist_comp={dc:7.1f} ({100 * dc / (n - removed):5.1f}% of live)"
    )


def filter_check(idx, base, queries, k=10, ef=100):
    n = base.shape[0]
    allowed = set(int(i) for i in np.random.default_rng(3).choice(n, size=n // 10, replace=False))
    ids, _ = idx.search(queries[:50], k, ef=ef, allowed=allowed)
    bad = [int(x) for x in ids.ravel().tolist() if x >= 0 and int(x) not in allowed]
    assert not bad, f"filtered search returned disallowed ids: {bad[:5]}"
    rows = np.array(sorted(allowed), dtype=np.int64)
    flat = FlatIndex(base.shape[1])
    flat.add(base[rows], rows)
    truth, _ = flat.search(queries[:50], k)
    print(f"filtered (10% allowed): recall@{k}={recall(ids, truth):.4f}")

    small = set(int(i) for i in list(allowed)[:5])
    ids, _ = idx.search(queries[:5], k, ef=ef, allowed=small)
    print(f"filtered (5 allowed, brute force): {ids[0].tolist()}")


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "clustered"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    idx, base, queries, flat, truth = run(kind, n=n)
    delete_check(idx, base, queries, truth)
    filter_check(idx, base, queries)

    # determinism: same seed twice -> identical results
    a = HNSWIndex(32, seed=7)
    v = gaussian(500, 32, seed=5)
    a.add(v, np.arange(500, dtype=np.int64))
    b = HNSWIndex(32, seed=7)
    b.add(v, np.arange(500, dtype=np.int64))
    q = gaussian(20, 32, seed=9)
    assert np.array_equal(a.search(q, 5)[0], b.search(q, 5)[0])
    print("same-seed determinism: ok")

    # state_dict round trip
    clone = HNSWIndex.from_state_dict(a.state_dict())
    q = gaussian(20, 32, seed=11)
    assert np.array_equal(a.search(q, 5)[0], clone.search(q, 5)[0])
    assert np.array_equal(a.search(q, 5, allowed={1, 2, 3, 400})[0], clone.search(q, 5, allowed={1, 2, 3, 400})[0])
    print("state_dict round trip: ok")

    # batch add == one-by-one add
    c = HNSWIndex(32, seed=3)
    c.add(v, np.arange(500, dtype=np.int64))
    d = HNSWIndex(32, seed=3)
    for i in range(500):
        d.add(v[i : i + 1], np.array([i], dtype=np.int64))
    assert np.array_equal(c.search(q, 5)[0], d.search(q, 5)[0])
    print("batch add == single add: ok")

    # compact
    e = HNSWIndex(32, seed=4)
    e.add(v, np.arange(500, dtype=np.int64))
    e.remove(np.arange(0, 400, dtype=np.int64))
    assert len(e) == 100
    e.compact()
    assert len(e) == 100 and e.nodes == 100
    ids, _ = e.search(v[400:405], 3)
    assert ids[0].tolist()[0] == 400, ids[0]
    print("compact: ok")
