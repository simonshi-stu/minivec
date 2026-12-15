"""M3: HNSW index."""
import numpy as np
import pytest

from _util import brute, clustered, dist_matrix, recall

from minivec.collection import Collection
from minivec.index import create_index
from minivec.index.base import BaseIndex
from minivec.index.hnsw import HNSWIndex

N, D, K = 3000, 32, 10
DATA = clustered(N + 100, D, seed=1)
BASE, Q = DATA[:N], DATA[N:]
GT = brute(Q, BASE, K)[0]


def build(n=N, metric="l2", seed=0, **kw):
    params = {"M": 16, "ef_construction": 100, "seed": seed, **kw}
    idx = HNSWIndex(D, metric, **params)
    idx.add(BASE[:n], np.arange(n, dtype=np.int64))
    return idx


@pytest.fixture(scope="module")
def big():
    return build()


def test_is_base_index(big):
    assert isinstance(big, BaseIndex)
    assert len(big) == N and 0 in big and N - 1 in big and N not in big


def test_factory():
    idx = create_index("hnsw", D, "l2", M=8, ef_construction=40)
    assert isinstance(idx, HNSWIndex)
    with pytest.raises(ValueError):
        create_index("kdtree", D, "l2")


def test_recall_at_ef_50(big):
    ids, _ = big.search(Q, K, ef=50)
    assert recall(ids, GT) >= 0.95


def test_recall_at_ef_100(big):
    ids, _ = big.search(Q, K, ef=100)
    assert recall(ids, GT) >= 0.97


def test_distance_computations_are_sublinear(big):
    big.reset_stats()
    big.search(Q, K, ef=100)
    per_query = big.stats["distance_computations"] / len(Q)
    assert per_query <= 0.25 * N


def test_distance_computations_are_counted(big):
    big.reset_stats()
    assert big.stats["distance_computations"] == 0
    big.search(Q, K, ef=50)
    assert big.stats["distance_computations"] / len(Q) >= 50


def test_larger_ef_costs_more(big):
    big.reset_stats()
    big.search(Q, K, ef=20)
    low = big.stats["distance_computations"]
    big.reset_stats()
    big.search(Q, K, ef=200)
    assert big.stats["distance_computations"] > low


def test_output_shape_order_and_true_distances(big):
    ids, d = big.search(Q, K, ef=50)
    assert ids.shape == (100, K) and d.shape == (100, K)
    assert ids.dtype == np.int64
    assert (ids >= 0).all()
    assert (np.diff(d, axis=1) >= -1e-6).all()
    true = np.take_along_axis(dist_matrix(Q, BASE), ids, axis=1)
    assert np.allclose(d, true, rtol=1e-3, atol=1e-3)
    assert all(len(set(row)) == K for row in ids.tolist())


def test_default_ef_search_is_used():
    idx = build(600, ef_search=80)
    a, _ = idx.search(Q, K)
    b, _ = idx.search(Q, K, ef=80)
    assert np.array_equal(a, b)


def test_k_larger_than_ef(big):
    ids, _ = big.search(Q[:5], 40, ef=5)
    assert (ids >= 0).all()
    assert recall(ids, brute(Q[:5], BASE, 40)[0]) >= 0.8


def test_same_seed_is_deterministic():
    a, da = build(700, seed=3).search(Q, K, ef=40)
    b, db = build(700, seed=3).search(Q, K, ef=40)
    assert np.array_equal(a, b) and np.array_equal(da, db)


def test_batch_add_equals_incremental_add():
    one = build(400, seed=5)
    two = HNSWIndex(D, "l2", M=16, ef_construction=100, seed=5)
    for s in range(0, 400, 37):
        two.add(BASE[s: s + 37][: 400 - s], np.arange(s, min(s + 37, 400), dtype=np.int64))
    assert np.array_equal(one.search(Q, K, ef=40)[0], two.search(Q, K, ef=40)[0])


@pytest.mark.parametrize("metric", ["cosine", "ip"])
def test_other_metrics(metric):
    idx = build(1500, metric=metric)
    ids, d = idx.search(Q, K, ef=100)
    gt, gt_d = brute(Q, BASE[:1500], K, metric)
    assert recall(ids, gt) >= 0.90
    true = np.take_along_axis(dist_matrix(Q, BASE[:1500], metric), ids, axis=1)
    assert np.allclose(d, true, rtol=1e-3, atol=1e-3)


def test_empty_index():
    ids, d = HNSWIndex(D).search(Q[:2], 3)
    assert ids.shape == (2, 3) and (ids == -1).all() and np.isinf(d).all()


def test_single_element():
    idx = HNSWIndex(D)
    idx.add(BASE[:1], np.array([42]))
    ids, d = idx.search(Q[:1], 3)
    assert ids[0].tolist() == [42, -1, -1] and np.isinf(d[0, 1:]).all()


def test_small_index_is_exact():
    idx = build(30)
    ids, _ = idx.search(Q, 30, ef=30)
    assert np.array_equal(np.sort(ids, axis=1), np.tile(np.arange(30), (100, 1)))
    assert recall(ids[:, :5], brute(Q, BASE[:30], 5)[0]) == 1.0


def test_arbitrary_ids():
    idx = HNSWIndex(D, seed=0)
    ids_in = np.arange(500, dtype=np.int64) * 7 + 10**12
    idx.add(BASE[:500], ids_in)
    ids, _ = idx.search(BASE[:20], 1, ef=50)
    assert np.array_equal(ids[:, 0], ids_in[:20])


def test_add_validation():
    idx = build(50)
    with pytest.raises(ValueError):
        idx.add(np.zeros((1, 5), dtype=np.float32), np.array([999]))
    with pytest.raises(ValueError):
        idx.add(BASE[60:62], np.array([998, 10]))
    assert len(idx) == 50 and 998 not in idx


def test_bad_constructor_args():
    with pytest.raises(ValueError):
        HNSWIndex(0)
    with pytest.raises(ValueError):
        HNSWIndex(D, "nope")


# ---- deletes ---------------------------------------------------------
def test_delete_30_percent():
    idx = build(2000)
    rng = np.random.default_rng(0)
    gone = rng.choice(2000, 600, replace=False)
    assert idx.remove(gone) == 600
    assert idx.remove(gone[:10]) == 0
    assert len(idx) == 1400
    assert int(gone[0]) not in idx
    keep = np.setdiff1d(np.arange(2000), gone)
    ids, _ = idx.search(Q, K, ef=100)
    assert not np.isin(ids, gone).any()
    assert (ids >= 0).all()
    assert recall(ids, keep[brute(Q, BASE[keep], K)[0]]) >= 0.90


def test_delete_nearest_neighbour_reveals_next():
    idx = build(500)
    first = idx.search(Q[:10], 2, ef=100)[0]
    idx.remove(first[:, 0])
    after = idx.search(Q[:10], 1, ef=100)[0]
    assert not np.isin(after, first[:, 0]).any()


def test_delete_everything_then_reuse():
    idx = build(200)
    idx.remove(np.arange(200))
    assert len(idx) == 0
    ids, _ = idx.search(Q[:2], 3)
    assert (ids == -1).all()
    idx.add(BASE[200:260], np.arange(200, 260, dtype=np.int64))
    ids, _ = idx.search(Q, 5, ef=60)
    assert ((ids >= 200) & (ids < 260)).all()
    assert recall(ids, 200 + brute(Q, BASE[200:260], 5)[0]) >= 0.95


def test_readd_removed_id():
    idx = build(300)
    idx.remove(np.array([7]))
    idx.add(Q[:1], np.array([7]))
    assert 7 in idx and len(idx) == 300
    ids, d = idx.search(Q[:1], 1, ef=50)
    assert ids[0, 0] == 7 and d[0, 0] < 1e-4


def test_remaining_fewer_than_k_after_delete():
    idx = build(40)
    idx.remove(np.arange(3, 40))
    ids, _ = idx.search(Q[:3], 10, ef=50)
    assert np.array_equal(np.sort(ids[:, :3], axis=1), np.tile([0, 1, 2], (3, 1)))
    assert (ids[:, 3:] == -1).all()


def test_compact():
    idx = build(1500)
    gone = np.arange(0, 1500, 2)
    idx.remove(gone)
    idx.compact()
    assert len(idx) == 750
    keep = np.setdiff1d(np.arange(1500), gone)
    ids, _ = idx.search(Q, K, ef=100)
    assert not np.isin(ids, gone).any()
    assert recall(ids, keep[brute(Q, BASE[keep], K)[0]]) >= 0.95
    idx.add(BASE[1500:1510], np.arange(1500, 1510, dtype=np.int64))
    assert len(idx) == 760


# ---- filtered search -------------------------------------------------
def test_filter_half(big):
    allowed = set(range(0, N, 2))
    sub = np.array(sorted(allowed))
    ids, _ = big.search(Q, K, ef=100, allowed=allowed)
    assert (ids >= 0).all() and (ids % 2 == 0).all()
    assert recall(ids, sub[brute(Q, BASE[sub], K)[0]]) >= 0.90


def test_filter_tiny_set_is_exact(big):
    allowed = set(range(5, N, 150))
    sub = np.array(sorted(allowed))
    ids, d = big.search(Q, 5, ef=20, allowed=allowed)
    gt, gt_d = brute(Q, BASE[sub], 5)
    assert np.array_equal(ids, sub[gt])
    assert np.allclose(d, gt_d, rtol=1e-3, atol=1e-3)


def test_filter_fewer_allowed_than_k(big):
    ids, d = big.search(Q[:4], 6, allowed={3, 1000, 2999})
    assert np.array_equal(np.sort(ids[:, :3], axis=1), np.tile([3, 1000, 2999], (4, 1)))
    assert (ids[:, 3:] == -1).all() and np.isinf(d[:, 3:]).all()


def test_filter_ten_percent(big):
    allowed = set(range(0, N, 10))
    sub = np.array(sorted(allowed))
    ids, _ = big.search(Q, K, ef=50, allowed=allowed)
    assert (ids >= 0).all() and (ids % 10 == 0).all()
    assert recall(ids, sub[brute(Q, BASE[sub], K)[0]]) >= 0.85


def test_filter_with_deletes():
    idx = build(1000)
    idx.remove(np.arange(0, 1000, 4))
    allowed = set(range(0, 1000, 2))
    ids, _ = idx.search(Q, 5, ef=80, allowed=allowed)
    assert (ids >= 0).all()
    assert (ids % 2 == 0).all() and (ids % 4 != 0).all()


# ---- persistence of state -------------------------------------------
def test_state_dict_roundtrip(tmp_path):
    idx = build(800)
    idx.remove(np.arange(0, 800, 5))
    state = idx.state_dict()
    assert all(isinstance(v, np.ndarray) for v in state.values())
    np.savez(tmp_path / "h.npz", **state)
    with np.load(tmp_path / "h.npz", allow_pickle=False) as data:
        clone = HNSWIndex.from_state_dict({k: data[k] for k in data.files})
    assert len(clone) == len(idx)
    assert 5 not in clone and 6 in clone
    for ef in (20, 100):
        a, da = idx.search(Q, K, ef=ef)
        b, db = clone.search(Q, K, ef=ef)
        assert np.array_equal(a, b) and np.allclose(da, db)


def test_restored_index_accepts_writes():
    clone = HNSWIndex.from_state_dict(build(300).state_dict())
    clone.add(Q[:5], np.arange(9000, 9005, dtype=np.int64))
    assert len(clone) == 305
    ids, _ = clone.search(Q[:5], 1, ef=50)
    assert ids[:, 0].tolist() == [9000, 9001, 9002, 9003, 9004]
    clone.remove(np.array([9000]))
    assert clone.search(Q[:1], 1, ef=50)[0][0, 0] != 9000


# ---- through Collection ---------------------------------------------
def test_collection_with_hnsw():
    col = Collection("h", D, "l2", index_type="hnsw", index_params={"M": 12, "ef_construction": 80})
    ids = [f"v{i}" for i in range(1200)]
    col.add(ids, BASE[:1200], [{"g": i % 3} for i in range(1200)])
    res = col.query(Q, k=K, ef=100)
    got = np.array([[int(h.id[1:]) for h in row] for row in res])
    assert recall(got, brute(Q, BASE[:1200], K)[0]) >= 0.95
    sub = np.arange(0, 1200, 3)
    res = col.query(Q, k=5, filter={"g": 0}, ef=100)
    got = np.array([[int(h.id[1:]) for h in row] for row in res])
    assert (got % 3 == 0).all()
    assert recall(got, sub[brute(Q, BASE[sub], 5)[0]]) >= 0.90
    col.delete(filter={"g": 1})
    assert col.count() == 800
    assert all(h.metadata["g"] != 1 for row in col.query(Q, k=K, ef=100) for h in row)
    assert col.info()["index_type"] == "hnsw"
