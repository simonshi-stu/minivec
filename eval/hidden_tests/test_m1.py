"""M1: distance functions, top-k, BaseIndex, FlatIndex."""
import numpy as np
import pytest

from _util import brute, dist_matrix

from minivec.distance import (cosine_distance, get_metric, l2_squared, neg_inner_product,
                              normalize, pairwise)
from minivec.index.base import BaseIndex
from minivec.index.flat import FlatIndex
from minivec.topk import top_k, top_k_batch

RNG = np.random.default_rng(11)
X = RNG.standard_normal((200, 12)).astype(np.float32)
Q = RNG.standard_normal((7, 12)).astype(np.float32)
METRICS = ["l2", "ip", "cosine"]


# ---- distance --------------------------------------------------------
def test_normalize_unit_norm():
    out = normalize(X)
    assert out.shape == X.shape
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_normalize_single_vector():
    out = normalize(X[0])
    assert out.shape == (12,)
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-5


def test_normalize_zero_vector_stays_zero():
    data = np.zeros((3, 4), dtype=np.float32)
    data[1] = [3, 0, 4, 0]
    out = normalize(data)
    assert not np.isnan(out).any()
    assert np.allclose(out[0], 0) and np.allclose(out[2], 0)
    assert np.allclose(out[1], [0.6, 0, 0.8, 0], atol=1e-6)


def test_normalize_returns_new_array():
    data = X.copy()
    normalize(data)
    assert np.array_equal(data, X)


def test_l2_squared_matches_naive():
    got = l2_squared(Q[0], X)
    assert got.shape == (200,)
    assert np.allclose(got, dist_matrix(Q[:1], X, "l2")[0], rtol=1e-4, atol=1e-4)


def test_neg_inner_product_matches_naive():
    assert np.allclose(neg_inner_product(Q[0], X), dist_matrix(Q[:1], X, "ip")[0], rtol=1e-4, atol=1e-4)


def test_cosine_distance_matches_naive():
    assert np.allclose(cosine_distance(Q[0], X), dist_matrix(Q[:1], X, "cosine")[0], atol=1e-5)


def test_cosine_distance_zero_row_is_one():
    data = X[:5].copy()
    data[2] = 0
    out = cosine_distance(Q[0], data)
    assert not np.isnan(out).any()
    assert abs(float(out[2]) - 1.0) < 1e-6


def test_cosine_distance_zero_query_is_one():
    out = cosine_distance(np.zeros(12, dtype=np.float32), X[:5])
    assert not np.isnan(out).any()
    assert np.allclose(out, 1.0)


@pytest.mark.parametrize("metric", METRICS)
def test_pairwise_matches_naive(metric):
    got = pairwise(Q, X, metric)
    assert got.shape == (7, 200)
    assert np.allclose(got, dist_matrix(Q, X, metric), rtol=1e-3, atol=1e-3)


def test_pairwise_cosine_with_zero_vectors():
    data = X[:6].copy()
    data[0] = 0
    queries = Q[:2].copy()
    queries[1] = 0
    got = pairwise(queries, data, "cosine")
    assert not np.isnan(got).any()
    assert np.allclose(got[:, 0], 1.0) and np.allclose(got[1], 1.0)


def test_pairwise_unknown_metric():
    with pytest.raises(ValueError):
        pairwise(Q, X, "manhattan")


@pytest.mark.parametrize("name,fn", [("l2", l2_squared), ("ip", neg_inner_product), ("cosine", cosine_distance)])
def test_get_metric(name, fn):
    assert np.allclose(get_metric(name)(Q[0], X), fn(Q[0], X))


def test_get_metric_unknown():
    with pytest.raises(ValueError):
        get_metric("euclid")


# ---- top-k -----------------------------------------------------------
def test_top_k_basic():
    d = np.array([5.0, 1.0, 4.0, 0.5, 3.0], dtype=np.float32)
    idx, val = top_k(d, 3)
    assert idx.tolist() == [3, 1, 4]
    assert np.allclose(val, [0.5, 1.0, 3.0])


def test_top_k_random_matches_sort():
    d = RNG.standard_normal(500).astype(np.float32)
    idx, val = top_k(d, 17)
    assert idx.tolist() == np.argsort(d, kind="stable")[:17].tolist()
    assert np.allclose(val, np.sort(d)[:17])


def test_top_k_ties_prefer_lower_index():
    d = np.array([2.0, 1.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
    idx, _ = top_k(d, 3)
    assert idx.tolist() == [4, 1, 2]


def test_top_k_all_equal():
    idx, _ = top_k(np.ones(10, dtype=np.float32), 4)
    assert idx.tolist() == [0, 1, 2, 3]


def test_top_k_k_larger_than_length():
    d = np.array([3.0, 1.0, 2.0], dtype=np.float32)
    idx, val = top_k(d, 10)
    assert idx.tolist() == [1, 2, 0]
    assert len(val) == 3


def test_top_k_k_equals_length():
    d = np.array([3.0, 1.0, 2.0], dtype=np.float32)
    assert top_k(d, 3)[0].tolist() == [1, 2, 0]


def test_top_k_batch_shape_and_values():
    d = dist_matrix(Q, X).astype(np.float32)
    ids, val = top_k_batch(d, 5)
    assert ids.shape == (7, 5) and val.shape == (7, 5)
    assert np.array_equal(ids, np.argsort(d, axis=1, kind="stable")[:, :5])


def test_top_k_batch_padding():
    d = np.array([[3.0, 1.0], [0.0, 2.0]], dtype=np.float32)
    ids, val = top_k_batch(d, 4)
    assert ids.shape == (2, 4)
    assert ids[0].tolist() == [1, 0, -1, -1]
    assert np.isinf(val[:, 2:]).all()


# ---- BaseIndex -------------------------------------------------------
def test_base_index_is_abstract():
    with pytest.raises(TypeError):
        BaseIndex(4, "l2")  # type: ignore[abstract]


def test_flat_is_base_index():
    assert isinstance(FlatIndex(4), BaseIndex)


# ---- FlatIndex -------------------------------------------------------
def make(metric="l2", n=200):
    idx = FlatIndex(12, metric)
    idx.add(X[:n], np.arange(100, 100 + n, dtype=np.int64))
    return idx


@pytest.mark.parametrize("dim", [0, -3])
def test_flat_bad_dim(dim):
    with pytest.raises(ValueError):
        FlatIndex(dim)


def test_flat_bad_metric():
    with pytest.raises(ValueError):
        FlatIndex(4, "hamming")


@pytest.mark.parametrize("metric", METRICS)
def test_flat_search_exact(metric):
    idx = make(metric)
    ids, d = idx.search(Q, 10)
    gt_idx, gt_d = brute(Q, X, 10, metric)
    assert ids.shape == (7, 10) and d.shape == (7, 10)
    assert np.array_equal(ids, gt_idx + 100)
    assert np.allclose(d, gt_d, rtol=1e-3, atol=1e-3)


def test_flat_result_dtypes():
    ids, d = make().search(Q, 3)
    assert ids.dtype == np.int64
    assert np.issubdtype(d.dtype, np.floating)


def test_flat_rows_sorted():
    _, d = make().search(Q, 20)
    assert (np.diff(d, axis=1) >= 0).all()


def test_flat_padding_when_k_exceeds_size():
    idx = make(n=3)
    ids, d = idx.search(Q[:2], 5)
    assert ids.shape == (2, 5)
    assert (ids[:, 3:] == -1).all() and np.isinf(d[:, 3:]).all()
    assert (ids[:, :3] >= 100).all()


def test_flat_empty_search():
    ids, d = FlatIndex(12).search(Q[:1], 4)
    assert (ids == -1).all() and np.isinf(d).all()


def test_flat_len_and_contains():
    idx = make(n=5)
    assert len(idx) == 5
    assert 100 in idx and 104 in idx
    assert 105 not in idx and 0 not in idx


def test_flat_add_wrong_dim():
    idx = FlatIndex(12)
    with pytest.raises(ValueError):
        idx.add(np.zeros((2, 5), dtype=np.float32), np.array([1, 2]))
    assert len(idx) == 0


def test_flat_add_length_mismatch():
    with pytest.raises(ValueError):
        FlatIndex(12).add(X[:3], np.array([1, 2]))


def test_flat_duplicate_id_rejects_whole_batch():
    idx = make(n=5)
    with pytest.raises(ValueError):
        idx.add(X[10:13], np.array([500, 102, 501]))
    assert len(idx) == 5
    assert 500 not in idx and 501 not in idx


def test_flat_remove_counts_and_ignores_missing():
    idx = make(n=10)
    assert idx.remove(np.array([101, 103, 9999])) == 2
    assert len(idx) == 8
    assert 101 not in idx and 103 not in idx and 102 in idx
    assert idx.remove(np.array([101])) == 0


def test_flat_exact_after_removals():
    idx = make()
    gone = np.arange(100, 300, 3)
    assert idx.remove(gone) == len(gone)
    keep = np.setdiff1d(np.arange(100, 300), gone)
    ids, d = idx.search(Q, 8)
    gt_idx, gt_d = brute(Q, X[keep - 100], 8)
    assert np.array_equal(ids, keep[gt_idx])
    assert np.allclose(d, gt_d, rtol=1e-3, atol=1e-3)


def test_flat_readd_after_remove():
    idx = make(n=5)
    idx.remove(np.array([102]))
    idx.add(Q[:1], np.array([102]))
    ids, d = idx.search(Q[:1], 1)
    assert ids[0, 0] == 102 and d[0, 0] < 1e-5


def test_flat_incremental_adds():
    idx = FlatIndex(12)
    for i in range(200):
        idx.add(X[i: i + 1], np.array([i]))
    ids, _ = idx.search(Q, 5)
    assert np.array_equal(ids, brute(Q, X, 5)[0])


def test_flat_allowed_filter():
    idx = make()
    allowed = set(range(100, 300, 4))
    ids, _ = idx.search(Q, 6, allowed=allowed)
    sub = np.array(sorted(allowed))
    assert np.array_equal(ids, sub[brute(Q, X[sub - 100], 6)[0]])


def test_flat_allowed_smaller_than_k():
    ids, d = make().search(Q[:1], 5, allowed={150, 151})
    assert set(ids[0, :2].tolist()) == {150, 151}
    assert (ids[0, 2:] == -1).all() and np.isinf(d[0, 2:]).all()


def test_flat_allowed_empty():
    ids, _ = make().search(Q[:1], 3, allowed=set())
    assert (ids == -1).all()


def test_flat_allowed_unknown_ids_ignored():
    ids, _ = make().search(Q[:1], 3, allowed={150, 987654})
    assert ids[0].tolist() == [150, -1, -1]


def test_flat_stats():
    idx = make()
    idx.reset_stats()
    assert idx.stats["distance_computations"] == 0
    idx.search(Q, 5)
    assert idx.stats["distance_computations"] == 7 * 200
    idx.reset_stats()
    assert idx.stats["distance_computations"] == 0


@pytest.mark.parametrize("metric", METRICS)
def test_flat_state_dict_roundtrip(metric):
    idx = make(metric)
    idx.remove(np.array([110, 120]))
    state = idx.state_dict()
    assert all(isinstance(v, np.ndarray) for v in state.values())
    clone = FlatIndex.from_state_dict(state)
    assert len(clone) == len(idx)
    a, da = idx.search(Q, 9)
    b, db = clone.search(Q, 9)
    assert np.array_equal(a, b) and np.allclose(da, db)


def test_flat_state_dict_survives_npz(tmp_path):
    idx = make("cosine")
    np.savez(tmp_path / "s.npz", **idx.state_dict())
    with np.load(tmp_path / "s.npz", allow_pickle=False) as data:
        clone = FlatIndex.from_state_dict({k: data[k] for k in data.files})
    assert np.array_equal(idx.search(Q, 5)[0], clone.search(Q, 5)[0])
