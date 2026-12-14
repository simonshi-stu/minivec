"""Additional self-written tests for milestone M1 (distance, topk, base, flat)."""

from __future__ import annotations

import numpy as np
import pytest

from minivec.distance import (
    cosine_distance,
    get_metric,
    l2_squared,
    neg_inner_product,
    normalize,
    pairwise,
)
from minivec.index import create_index, index_class
from minivec.index.base import BaseIndex
from minivec.index.flat import FlatIndex
from minivec.topk import top_k, top_k_batch


def _naive_l2(q, X):
    return ((X.astype(np.float64) - q.astype(np.float64)) ** 2).sum(axis=1)


def _naive_ip(q, X):
    return -(X.astype(np.float64) @ q.astype(np.float64))


def _naive_cosine(q, X):
    q = q.astype(np.float64)
    X = X.astype(np.float64)
    qn = np.linalg.norm(q)
    out = []
    for row in X:
        rn = np.linalg.norm(row)
        if qn == 0 or rn == 0:
            out.append(1.0)
        else:
            out.append(1.0 - float(row @ q) / (rn * qn))
    return np.array(out)


# ----------------------------------------------------------------- distance
@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_single_query_matches_naive(metric):
    rng = np.random.default_rng(0)
    q = rng.standard_normal(7).astype(np.float32)
    X = rng.standard_normal((13, 7)).astype(np.float32)
    naive = {"l2": _naive_l2, "ip": _naive_ip, "cosine": _naive_cosine}[metric]
    got = get_metric(metric)(q, X)
    assert got.shape == (13,)
    assert np.allclose(got, naive(q, X), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_pairwise_matches_single_query(metric):
    rng = np.random.default_rng(1)
    Q = rng.standard_normal((6, 5)).astype(np.float32)
    X = rng.standard_normal((9, 5)).astype(np.float32)
    got = pairwise(Q, X, metric)
    assert got.shape == (6, 9)
    fn = get_metric(metric)
    for i in range(Q.shape[0]):
        assert np.allclose(got[i], fn(Q[i], X), rtol=1e-6, atol=1e-6)


def test_pairwise_empty_and_large_block():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((300, 4)).astype(np.float32)
    Q = np.zeros((0, 4), dtype=np.float32)
    assert pairwise(Q, X, "l2").shape == (0, 300)
    assert pairwise(X, np.zeros((0, 4), dtype=np.float32), "l2").shape == (300, 0)
    big_Q = rng.standard_normal((150, 64)).astype(np.float32)
    big_X = rng.standard_normal((900, 64)).astype(np.float32)
    got = pairwise(big_Q, big_X, "l2")
    assert np.allclose(got[0], _naive_l2(big_Q[0], big_X), rtol=1e-5, atol=1e-5)
    assert np.allclose(got[-1], _naive_l2(big_Q[-1], big_X), rtol=1e-5, atol=1e-5)


def test_l2_identical_vectors_zero():
    X = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    assert l2_squared(X[0], X)[0] == 0.0
    assert pairwise(X, X, "l2")[0, 0] == 0.0


def test_normalize_behaviour():
    x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = normalize(x)
    assert out.dtype == np.float32
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.array_equal(out[1], [0.0, 0.0])
    assert not np.isnan(out).any()
    # input untouched
    assert x[0].tolist() == [3.0, 4.0]
    v = normalize(np.array([0.0, 0.0], dtype=np.float32))
    assert v.tolist() == [0.0, 0.0]


def test_cosine_zero_vector_is_one():
    q = np.zeros(3, dtype=np.float32)
    X = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    assert cosine_distance(q, X).tolist() == [1.0, 1.0]
    assert cosine_distance(X[0], X).tolist() == [0.0, 1.0]


def test_neg_inner_product_sign():
    q = np.array([1.0, 0.0], dtype=np.float32)
    X = np.array([[2.0, 0.0], [-3.0, 0.0]], dtype=np.float32)
    assert neg_inner_product(q, X).tolist() == [-2.0, 3.0]


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        l2_squared(np.zeros(3, dtype=np.float32), np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        pairwise(np.zeros((2, 3), dtype=np.float32), np.zeros((2, 4), dtype=np.float32), "l2")
    with pytest.raises(ValueError):
        pairwise(np.zeros((2, 3), dtype=np.float32), np.zeros((2, 3), dtype=np.float32), "bad")


def test_get_metric_names():
    for name in ("l2", "ip", "cosine"):
        assert callable(get_metric(name))
    with pytest.raises(ValueError):
        get_metric("l1")


# -------------------------------------------------------------------- topk
def test_top_k_matches_full_sort_with_ties():
    rng = np.random.default_rng(3)
    d = rng.integers(0, 5, size=40).astype(np.float64)
    for k in range(0, 45):
        idx, val = top_k(d, k)
        ref = sorted(range(len(d)), key=lambda i: (d[i], i))[:k]
        assert idx.tolist() == ref
        assert val.tolist() == [d[i] for i in ref]


def test_top_k_all_equal():
    d = np.zeros(10, dtype=np.float32)
    idx, val = top_k(d, 3)
    assert idx.tolist() == [0, 1, 2]
    assert val.tolist() == [0.0, 0.0, 0.0]


def test_top_k_empty_and_negative():
    idx, val = top_k(np.empty(0, dtype=np.float32), 3)
    assert idx.shape == (0,) and val.shape == (0,)
    with pytest.raises(ValueError):
        top_k(np.zeros(3, dtype=np.float32), -1)
    with pytest.raises(ValueError):
        top_k(np.zeros((2, 3), dtype=np.float32), 1)


def test_top_k_batch_padding():
    d = np.array([[3.0, 1.0, 2.0], [0.5, 0.1, 0.9]], dtype=np.float32)
    ids, vals = top_k_batch(d, 5)
    assert ids.shape == (2, 5) and vals.shape == (2, 5)
    assert ids[0].tolist() == [1, 2, 0, -1, -1]
    assert np.isinf(vals[0, 3:]).all()
    assert ids[1].tolist() == [1, 0, 2, -1, -1]
    assert np.allclose(vals[1, :3], [0.1, 0.5, 0.9])


def test_top_k_batch_empty_rows():
    ids, vals = top_k_batch(np.zeros((3, 0), dtype=np.float32), 2)
    assert ids.tolist() == [[-1, -1]] * 3
    assert np.isinf(vals).all()


# -------------------------------------------------------------------- base
def test_base_index_validation():
    with pytest.raises(ValueError):
        FlatIndex(0)
    with pytest.raises(ValueError):
        FlatIndex(-3)
    with pytest.raises(ValueError):
        FlatIndex(4, metric="hamming")
    assert issubclass(FlatIndex, BaseIndex)
    assert isinstance(FlatIndex(4), BaseIndex)


def test_factory():
    idx = create_index("flat", 3, "l2")
    assert isinstance(idx, FlatIndex)
    assert index_class("flat") is FlatIndex
    with pytest.raises(ValueError):
        create_index("nope", 3, "l2")
    with pytest.raises(ValueError):
        index_class("nope")


# -------------------------------------------------------------------- flat
def _build(n=60, dim=5, seed=4, metric="l2"):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, dim)).astype(np.float32)
    ids = np.arange(n, dtype=np.int64) * 3 + 1
    idx = FlatIndex(dim, metric)
    idx.add(X, ids)
    return idx, X, ids


def test_flat_add_and_contains():
    idx, X, ids = _build()
    assert len(idx) == 60
    assert 1 in idx and 4 in idx
    assert 2 not in idx
    assert 999 not in idx
    assert "abc" not in idx


def test_flat_dimension_errors():
    idx = FlatIndex(3)
    with pytest.raises(ValueError):
        idx.add(np.zeros((2, 4), dtype=np.float32), np.array([1, 2]))
    with pytest.raises(ValueError):
        idx.add(np.zeros((2, 3), dtype=np.float32), np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        idx.add(np.zeros((2, 3), dtype=np.float32), np.array([1.5, 2.5]))
    with pytest.raises(ValueError):
        idx.search(np.zeros((1, 4), dtype=np.float32), 3)


def test_flat_duplicate_ids_are_atomic():
    idx = FlatIndex(2)
    idx.add(np.array([[1.0, 1.0]], dtype=np.float32), np.array([7]))
    with pytest.raises(ValueError):
        idx.add(np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32), np.array([8, 7]))
    assert len(idx) == 1
    assert 8 not in idx
    with pytest.raises(ValueError):
        idx.add(np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32), np.array([9, 9]))
    assert len(idx) == 1


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_flat_search_matches_brute_force(metric):
    idx, X, ids = _build(seed=5, metric=metric)
    rng = np.random.default_rng(6)
    Q = rng.standard_normal((4, 5)).astype(np.float32)
    got_ids, got_d = idx.search(Q, 7)
    assert got_ids.shape == (4, 7) and got_d.shape == (4, 7)
    for i, q in enumerate(Q):
        ref_d = get_metric(metric)(q, X)
        ref = sorted(range(len(X)), key=lambda j: (ref_d[j], j))[:7]
        assert got_ids[i].tolist() == [int(ids[j]) for j in ref]
        assert np.allclose(got_d[i], [ref_d[j] for j in ref])


def test_flat_search_padding_and_stats():
    idx = FlatIndex(2)
    idx.add(np.array([[0, 0], [1, 1], [5, 5]], dtype=np.float32), np.array([10, 11, 12]))
    ids, d = idx.search(np.array([[0.9, 0.9]], dtype=np.float32), 5)
    assert ids[0].tolist() == [11, 10, 12, -1, -1]
    assert np.isinf(d[0, 3:]).all()
    assert idx.stats["distance_computations"] == 3
    idx.reset_stats()
    assert idx.stats["distance_computations"] == 0


def test_flat_search_allowed():
    idx, X, ids = _build(seed=7)
    q = np.zeros(5, dtype=np.float32)
    allowed = {int(ids[3]), int(ids[20]), 123456, -5}
    got_ids, got_d = idx.search(q[None, :], 2, allowed=allowed)
    assert got_ids.shape == (1, 2)
    assert set(got_ids[0].tolist()) <= {int(ids[3]), int(ids[20])}
    ref_d = get_metric("l2")(q, X)
    cand = sorted([3, 20], key=lambda j: ref_d[j])[:2]
    assert got_ids[0].tolist() == [int(ids[j]) for j in cand]
    empty_ids, empty_d = idx.search(q[None, :], 3, allowed=set())
    assert empty_ids.tolist() == [[-1, -1, -1]]
    assert np.isinf(empty_d).all()


def test_flat_search_single_query_1d():
    idx, X, ids = _build(seed=8)
    q = X[0]
    got_ids, got_d = idx.search(q, 3)
    assert got_ids.shape == (1, 3)
    assert got_ids[0, 0] == int(ids[0])
    assert got_d[0, 0] == pytest.approx(0.0)


def test_flat_remove_keeps_exact_results():
    idx, X, ids = _build(seed=9)
    rng = np.random.default_rng(10)
    drop_rows = rng.choice(len(ids), size=25, replace=False)
    drop = ids[drop_rows]
    assert idx.remove(drop) == 25
    assert idx.remove(drop) == 0
    assert idx.remove(np.array([12345])) == 0
    assert len(idx) == 35
    keep = np.setdiff1d(np.arange(len(ids)), drop_rows)
    q = rng.standard_normal(5).astype(np.float32)
    got_ids, got_d = idx.search(q, 5)
    ref_d = get_metric("l2")(q, X[keep])
    ref = sorted(range(len(keep)), key=lambda j: (ref_d[j], j))[:5]
    assert got_ids[0].tolist() == [int(ids[keep[j]]) for j in ref]
    assert np.allclose(got_d[0], [ref_d[j] for j in ref])
    for gone in drop.tolist():
        assert gone not in idx


def test_flat_readd_after_remove():
    idx = FlatIndex(2)
    idx.add(np.array([[1.0, 1.0]], dtype=np.float32), np.array([5]))
    assert idx.remove(np.array([5])) == 1
    idx.add(np.array([[9.0, 9.0]], dtype=np.float32), np.array([5]))
    assert len(idx) == 1 and 5 in idx
    ids, d = idx.search(np.array([[9.0, 9.0]], dtype=np.float32), 1)
    assert ids[0, 0] == 5 and d[0, 0] == pytest.approx(0.0)


def test_flat_growth_is_geometric():
    idx = FlatIndex(2)
    for i in range(50):
        idx.add(np.array([[float(i), 0.0]], dtype=np.float32), np.array([i]))
    assert len(idx) == 50
    assert idx._capacity >= 50
    # capacity grew by doubling, so it should be well below 4x the needed size
    assert idx._capacity < 50 * 4
    assert idx.remove(np.arange(0, 50, 2)) == 25
    assert len(idx) == 25
    ids, _ = idx.search(np.array([[0.0, 0.0]], dtype=np.float32), 25)
    assert sorted(ids[0].tolist()) == sorted(range(1, 50, 2))


def test_flat_state_dict_roundtrip():
    idx, X, ids = _build(seed=11)
    idx.remove(ids[[0, 5, 9]])
    state = idx.state_dict()
    assert all(isinstance(v, np.ndarray) for v in state.values())
    clone = FlatIndex.from_state_dict(state)
    assert len(clone) == len(idx)
    rng = np.random.default_rng(12)
    Q = rng.standard_normal((3, 5)).astype(np.float32)
    a_ids, a_d = idx.search(Q, 4)
    b_ids, b_d = clone.search(Q, 4)
    assert a_ids.tolist() == b_ids.tolist()
    assert np.array_equal(a_d, b_d)
    # clone is independent of the original
    clone.remove(ids[[10]])
    assert len(clone) == len(idx) - 1


def test_flat_state_dict_empty():
    idx = FlatIndex(3, metric="cosine")
    clone = FlatIndex.from_state_dict(idx.state_dict())
    assert len(clone) == 0
    ids, d = clone.search(np.zeros((2, 3), dtype=np.float32), 2)
    assert ids.tolist() == [[-1, -1], [-1, -1]]


def test_flat_batch_add_equals_sequential_add():
    rng = np.random.default_rng(13)
    X = rng.standard_normal((20, 4)).astype(np.float32)
    ids = np.arange(20, dtype=np.int64)
    batch = FlatIndex(4)
    batch.add(X, ids)
    seq = FlatIndex(4)
    for i in range(20):
        seq.add(X[i : i + 1], ids[i : i + 1])
    q = rng.standard_normal((2, 4)).astype(np.float32)
    assert batch.search(q, 6)[0].tolist() == seq.search(q, 6)[0].tolist()
    assert np.array_equal(batch.search(q, 6)[1], seq.search(q, 6)[1])


def test_flat_empty_add_and_k_zero():
    idx = FlatIndex(2)
    idx.add(np.zeros((0, 2), dtype=np.float32), np.empty(0, dtype=np.int64))
    assert len(idx) == 0
    idx.add(np.array([[1.0, 2.0]], dtype=np.float32), np.array([1]))
    ids, d = idx.search(np.zeros((1, 2), dtype=np.float32), 0)
    assert ids.shape == (1, 0) and d.shape == (1, 0)


def test_base_index_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseIndex(4)


def test_state_dict_survives_npz(tmp_path):
    idx, X, ids = _build(seed=21)
    path = tmp_path / "snap.npz"
    np.savez(path, **idx.state_dict())
    with np.load(path) as data:
        clone = FlatIndex.from_state_dict({k: data[k] for k in data.files})
    q = np.random.default_rng(22).standard_normal((2, 5)).astype(np.float32)
    assert clone.search(q, 5)[0].tolist() == idx.search(q, 5)[0].tolist()
    assert len(clone) == len(idx)


def test_flat_search_empty_index():
    idx = FlatIndex(2)
    ids, d = idx.search(np.zeros((2, 2), dtype=np.float32), 3)
    assert ids.tolist() == [[-1, -1, -1], [-1, -1, -1]]
    assert np.isinf(d).all()
