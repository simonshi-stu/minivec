"""Randomised consistency check: Collection vs a naive reference model."""

import numpy as np

from minivec.collection import Collection


def naive_query(store, q, k, metric, expr_pred=None):
    """Brute-force reference: returns list of (id, distance)."""
    items = []
    for id_, (vec, md) in store.items():
        if expr_pred is not None and not expr_pred(md if md is not None else {}):
            continue
        a = q.astype(np.float64)
        b = vec.astype(np.float64)
        if metric == "l2":
            d = float(((a - b) ** 2).sum())
        elif metric == "ip":
            d = float(-(a @ b))
        else:
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            d = 1.0 if na == 0 or nb == 0 else float(1.0 - (a @ b) / (na * nb))
        items.append((id_, d))
    items.sort(key=lambda t: (t[1], t[0]))
    return items[:k]


def main():
    from minivec.filter import compile_filter

    rng = np.random.default_rng(12345)
    for metric in ("l2", "ip", "cosine"):
        col = Collection("s", 6, metric=metric)
        store = {}
        for step in range(400):
            op = rng.integers(0, 4)
            if op == 0:
                n = int(rng.integers(1, 5))
                ids = [f"k{int(rng.integers(0, 40))}" for _ in range(n)]
                if len(set(ids)) != n or any(i in store for i in ids):
                    continue
                vecs = rng.normal(size=(n, 6)).astype(np.float32)
                metas = [{"g": int(j % 2), "v": int(rng.integers(0, 5))} for j in range(n)]
                col.add(ids, vecs, metas)
                for i, v, m in zip(ids, vecs, metas):
                    store[i] = (v.copy(), dict(m))
            elif op == 1:
                n = int(rng.integers(1, 4))
                ids = [f"k{int(rng.integers(0, 40))}" for _ in range(n)]
                vecs = rng.normal(size=(n, 6)).astype(np.float32)
                metas = [{"g": 1, "v": 3} for _ in range(n)]
                col.upsert(ids, vecs, metas)
                for i, v, m in zip(ids, vecs, metas):
                    store[i] = (v.copy(), dict(m))
            elif op == 2 and store:
                ids = list(store)[: int(rng.integers(1, 3))]
                target = ids + ["nonexistent"]
                expected = len(set(i for i in target if i in store))
                assert col.delete(ids=target) == expected
                for i in ids:
                    store.pop(i, None)
            elif op == 3 and store:
                expr = {"v": {"$gte": 2}}
                pred = compile_filter(expr)
                expected = sum(1 for _, md in store.values() if pred(md))
                assert col.delete(filter=expr) == expected
                store = {i: x for i, x in store.items() if not pred(x[1])}

            assert col.count() == len(store), (col.count(), len(store))
            if step % 20 == 0:
                q = rng.normal(size=6).astype(np.float32)
                got = col.query(q, k=5)[0]
                exp = naive_query(store, q, 5, metric)
                assert [h.id for h in got] == [e[0] for e in exp], (
                    metric,
                    [(h.id, round(h.distance, 4)) for h in got],
                    [(e[0], round(e[1], 4)) for e in exp],
                )
                assert np.allclose([h.distance for h in got], [e[1] for e in exp], atol=1e-4)
                # filtered query
                pred = compile_filter({"g": 1})
                got2 = col.query(q, k=4, filter={"g": 1})[0]
                exp2 = naive_query(store, q, 4, metric, pred)
                assert [h.id for h in got2] == [e[0] for e in exp2]
                assert col.count(filter={"g": 1}) == sum(
                    1 for _, md in store.values() if md["g"] == 1
                )
    print("stress ok")


if __name__ == "__main__":
    main()
