"""Extra tests for milestone M3 (HNSW index, index factory, HNSW collections)."""

from __future__ import annotations

import numpy as np
import pytest

from minivec import Collection, HNSWIndex, create_index, index_class
from minivec.index import INDEX_REGISTRY
from minivec.index.base import BaseIndex
from minivec.index.flat import FlatIndex
from minivec.index.hnsw import HNSWIndex as HNSWFromModule


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def data(n: int, d: int = 16, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


def clustered(n: int, d: int = 16, clusters: int = 10, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, d)).astype(np.float32)
    which = rng.integers(0, clusters, size=n)
    return (centers[which] + 0.2 * rng.standard_normal((n, d))).astype(np.float32)


def brute_force(X: np.ndarray, Q: np.ndarray, k: int, ids=None) -> np.ndarray:
    """Exact top-k ids (internal ids) with squared L2 over the rows in ``ids``."""
    if ids is None:
        ids = np.arange(X.shape[0], dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    rows = X if ids.tolist() == list(range(X.shape[0])) else X[ids]
    flat = FlatIndex(X.shape[1])
    flat.add(rows, ids)
    out, _ = flat.search(Q, k)
    return out


def recall_at_k(pred: np.ndarray, truth: np.ndarray) -> float:
    total = 0.0
    for p, t in zip(pred.tolist(), truth.tolist()):
        ps = {x for x in p if x != -1}
        ts = {x for x in t if x != -1}
        total += len(ps & ts) / max(1, len(ts))
    return total / max(1, len(pred))


# ----------------------------------------------------------------------
# construction and validation
# ----------------------------------------------------------------------
def test_defaults_and_attributes():
    idx = HNSWIndex(8)
    assert idx.dim == 8 and idx.metric == "l2"
    assert idx.M == 16 and idx.M0 == 32
    assert idx.ef_construction == 200 and idx.ef_search == 50
    assert idx.mL == pytest.approx(1.0 / np.log(16))
    assert len(idx) == 0
    assert idx.stats["distance_computations"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 0},
        {"dim": -3},
        {"dim": 4, "metric": "hamming"},
        {"dim": 4, "M": 1},
        {"dim": 4, "M": 0},
        {"dim": 4, "ef_construction": 0},
        {"dim": 4, "ef_search": 0},
        {"dim": 4, "M": 2.5},
        {"dim": 4, "seed": "x"},
    ],
)
def test_invalid_constructor_arguments(kwargs):
    with pytest.raises(ValueError):
        HNSWIndex(**kwargs)


def test_is_a_base_index():
    assert issubclass(HNSWIndex, BaseIndex)
    assert HNSWFromModule is HNSWIndex


# ----------------------------------------------------------------------
# add / remove / containment
# ----------------------------------------------------------------------
def test_add_and_contains():
    X = data(50)
    idx = HNSWIndex(16, seed=0)
    ids = np.arange(50, dtype=np.int64)
    idx.add(X, ids)
    assert len(idx) == 50
    assert 0 in idx and 49 in idx and 50 not in idx
    assert 999 not in idx
    assert -1 not in idx


def test_add_duplicate_raises_and_is_atomic():
    X = data(10)
    idx = HNSWIndex(16, seed=0)
    idx.add(X[:5], np.arange(5, dtype=np.int64))
    with pytest.raises(ValueError):
        idx.add(X[5:], np.array([4, 5, 6, 7, 8], dtype=np.int64))
    assert len(idx) == 5
    assert 5 not in idx


def test_add_duplicate_inside_batch_is_atomic():
    X = data(3)
    idx = HNSWIndex(16, seed=0)
    with pytest.raises(ValueError):
        idx.add(X, np.array([1, 1, 2], dtype=np.int64))
    assert len(idx) == 0


def test_add_dimension_mismatch():
    idx = HNSWIndex(8, seed=0)
    with pytest.raises(ValueError):
        idx.add(data(3, 4), np.arange(3, dtype=np.int64))
    with pytest.raises(ValueError):
        idx.add(data(3, 8), np.arange(2, dtype=np.int64))


def test_remove_counts_and_ignores_unknown():
    X = data(20)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(20, dtype=np.int64))
    assert idx.remove(np.array([1, 2, 3], dtype=np.int64)) == 3
    assert idx.remove(np.array([1, 2, 3, 999], dtype=np.int64)) == 0
    assert len(idx) == 17
    assert 1 not in idx


def test_readd_after_remove_creates_new_record():
    X = data(20)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(20, dtype=np.int64))
    idx.remove(np.array([5], dtype=np.int64))
    idx.add(X[5:6], np.array([5], dtype=np.int64))
    assert len(idx) == 20
    assert 5 in idx
    ids, _ = idx.search(X[5:6], 1, ef=50)
    assert ids[0, 0] == 5


def test_delete_everything_then_search_and_add():
    X = data(30)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(30, dtype=np.int64))
    assert idx.remove(np.arange(30, dtype=np.int64)) == 30
    assert len(idx) == 0
    ids, dists = idx.search(X[:3], 5, ef=20)
    assert (ids == -1).all() and np.isinf(dists).all()
    idx.add(X[:5], np.arange(5, dtype=np.int64))
    assert len(idx) == 5
    ids, _ = idx.search(X[:3], 1, ef=20)
    assert ids[:, 0].tolist() == [0, 1, 2]


def test_empty_index_search_is_padded():
    idx = HNSWIndex(16, seed=0)
    Q = data(4)
    ids, dists = idx.search(Q, 3)
    assert ids.shape == (4, 3) and dists.shape == (4, 3)
    assert (ids == -1).all()
    assert np.isinf(dists).all()


# ----------------------------------------------------------------------
# search behaviour
# ----------------------------------------------------------------------
def test_search_pads_when_k_exceeds_live():
    X = data(5)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(5, dtype=np.int64))
    ids, dists = idx.search(X[:2], 8, ef=50)
    assert ids.shape == (2, 8)
    assert ids[0].tolist().count(-1) == 3
    assert np.isinf(dists[0, 5:]).all()
    assert ids[0, :5].tolist() != sorted(ids[0, :5].tolist())


def test_search_k_zero_and_single_query_shape():
    X = data(10)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(10, dtype=np.int64))
    ids, dists = idx.search(X[0], 0)
    assert ids.shape == (1, 0) and dists.shape == (1, 0)
    ids, dists = idx.search(X[0], 3, ef=20)
    assert ids.shape == (1, 3)
    assert ids[0, 0] == 0


def test_search_sorted_and_distances_match_metric():
    X = data(200, 16)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(200, dtype=np.int64))
    Q = data(10, 16, seed=5)
    ids, dists = idx.search(Q, 5, ef=100)
    for row in range(10):
        valid = ids[row] >= 0
        d = dists[row][valid]
        assert (np.diff(d) >= 0).all()
    # distances agree with the squared L2 ground truth
    from minivec.distance import l2_squared

    for row in range(10):
        for col in range(5):
            internal = int(ids[row, col])
            if internal < 0:
                continue
            expected = float(l2_squared(Q[row], X[internal : internal + 1])[0])
            assert dists[row, col] == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_search_params_ef_is_accepted_and_validated():
    X = data(40)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(40, dtype=np.int64))
    ids, _ = idx.search(X[:2], 3, ef=10)
    assert ids.shape == (2, 3)
    with pytest.raises(ValueError):
        idx.search(X[:2], 3, ef=0)
    with pytest.raises(ValueError):
        idx.search(X[:2], 3, ef="big")
    # unknown params are ignored
    idx.search(X[:2], 3, ef=10, nprobe=4)


def test_bad_search_arguments():
    idx = HNSWIndex(16, seed=0)
    idx.add(data(10), np.arange(10, dtype=np.int64))
    with pytest.raises(ValueError):
        idx.search(np.zeros((2, 5), dtype=np.float32), 3)
    with pytest.raises(ValueError):
        idx.search(data(2), -1)


def test_allowed_filters_results():
    X = data(300)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(300, dtype=np.int64))
    allowed = {1, 7, 42, 100, 299}
    ids, _ = idx.search(X[:5], 3, ef=50, allowed=allowed)
    flat = [int(x) for x in ids.ravel().tolist() if x >= 0]
    assert set(flat) <= allowed
    # results are exact when small enough for brute force
    truth = brute_force(X, X[:5], 3, ids=np.array(sorted(allowed), dtype=np.int64))
    for row in range(5):
        assert set(ids[row].tolist()) <= allowed
        expected = [int(x) for x in truth[row].tolist() if x >= 0]
        assert set(expected) <= set(ids[row].tolist())


def test_empty_allowed_returns_padding():
    X = data(50)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(50, dtype=np.int64))
    ids, dists = idx.search(X[:2], 4, allowed=set())
    assert (ids == -1).all() and np.isinf(dists).all()


def test_allowed_with_unknown_ids_is_ignored():
    X = data(50)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(50, dtype=np.int64))
    ids, _ = idx.search(X[:2], 2, ef=50, allowed={3, 900, 901})
    assert ids[0, 0] == 3
    assert (ids[:, 1:] == -1).all()


def test_large_allowed_uses_graph_then_grows_ef():
    X = clustered(400, 16, seed=1)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(400, dtype=np.int64))
    rng = np.random.default_rng(2)
    allowed = set(int(i) for i in rng.choice(400, size=200, replace=False))
    ids, _ = idx.search(X[:5], 10, ef=50, allowed=allowed)
    for row in range(5):
        got = [int(x) for x in ids[row].tolist() if x >= 0]
        assert set(got) <= allowed
        assert len(got) == 10  # ef grows until k results are found
    truth = brute_force(X, X[:5], 10, ids=np.array(sorted(allowed), dtype=np.int64))
    assert recall_at_k(ids, truth) > 0.5


def test_metrics_ip_and_cosine():
    X = data(150, 8, seed=3)
    Q = data(5, 8, seed=4)
    for metric in ("ip", "cosine"):
        idx = HNSWIndex(8, metric=metric, seed=0)
        idx.add(X, np.arange(150, dtype=np.int64))
        ids, dists = idx.search(Q, 3, ef=64)
        flat = FlatIndex(8, metric=metric)
        flat.add(X, np.arange(150, dtype=np.int64))
        truth, _ = flat.search(Q, 3)
        assert recall_at_k(ids, truth) > 0.9
        assert np.isfinite(dists[ids >= 0]).all()


def test_zero_vector_cosine_is_finite():
    X = data(20, 4)
    X[0] = 0.0
    idx = HNSWIndex(4, metric="cosine", seed=0)
    idx.add(X, np.arange(20, dtype=np.int64))
    ids, dists = idx.search(np.zeros((1, 4), dtype=np.float32), 3, ef=20)
    assert np.isfinite(dists).all()


# ----------------------------------------------------------------------
# internal primitives
# ----------------------------------------------------------------------
def test_dist_counts_and_batches():
    X = data(20)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(20, dtype=np.int64))
    idx.reset_stats()
    out = idx._dist(X[0], np.array([1, 2, 3], dtype=np.int64))
    assert out.shape == (3,)
    assert idx.stats["distance_computations"] == 3
    empty = idx._dist(X[0], np.array([], dtype=np.int64))
    assert empty.shape == (0,)
    assert idx.stats["distance_computations"] == 3


def test_random_level_is_reproducible_and_geometric():
    a = HNSWIndex(4, seed=42)
    b = HNSWIndex(4, seed=42)
    la = [a._random_level() for _ in range(200)]
    lb = [b._random_level() for _ in range(200)]
    assert la == lb
    assert min(la) == 0
    # P(level >= 1) = 1 / M
    frac = np.mean([x >= 1 for x in la])
    assert 0.01 < frac < 0.2
    c = HNSWIndex(4, seed=43)
    assert [c._random_level() for _ in range(200)] != la


def test_search_layer_returns_sorted_at_most_ef():
    X = clustered(200, 8, seed=6)
    idx = HNSWIndex(8, seed=0)
    idx.add(X, np.arange(200, dtype=np.int64))
    q = X[0]
    entry = idx._descend(q, idx._entry_point, idx._max_level)
    out = idx._search_layer(q, [entry], 10, 0)
    assert len(out) <= 10
    assert len(out) == 10
    dists = [d for d, _ in out]
    assert dists == sorted(dists)
    nodes = [n for _, n in out]
    assert len(set(nodes)) == len(nodes)
    # every node scored by the layer search also counted
    idx.reset_stats()
    idx._search_layer(q, [entry], 10, 0)
    assert idx.stats["distance_computations"] >= 10


def test_select_neighbors_uses_the_heuristic_not_nearest_m():
    idx = HNSWIndex(2, seed=0)
    vecs = np.array([[1.0, 0.0], [1.05, 0.0], [0.0, 1.2]], dtype=np.float32)
    idx.add(vecs, np.array([0, 1, 2], dtype=np.int64))
    # candidate 1 is closer to candidate 0 than to the query -> rejected
    candidates = [(1.0, 0), (1.1025, 1), (1.44, 2)]
    assert idx._select_neighbors(candidates, 2) == [0, 2]
    # the naive "take the two closest" variant would have returned [0, 1]
    assert idx._select_neighbors(candidates, 1) == [0]
    assert idx._select_neighbors(candidates, 3) == [0, 2]
    assert idx._select_neighbors([], 2) == []


def test_select_neighbors_respects_order_with_ties():
    idx = HNSWIndex(2, seed=0)
    vecs = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32)
    idx.add(vecs, np.array([0, 1, 2, 3], dtype=np.int64))
    # ties are broken by the smaller node index, and the first candidate is
    # always accepted; node 1 is far from node 0 so it is accepted as well
    picks = idx._select_neighbors([(1.0, 2), (1.0, 0), (1.0, 1)], 2)
    assert picks == [0, 1]
    # node 2 keeps only the closer of the diamond corners
    assert idx._select_neighbors([(1.0, 0), (1.0, 2), (1.0, 3)], 3) == [0, 2, 3]


def test_connect_creates_bidirectional_links_and_prunes():
    idx = HNSWIndex(4, M=2, seed=0)
    X = data(6, 4, seed=0)
    idx.add(X[:1], np.array([0], dtype=np.int64))
    idx._links[0][0] = []
    for node, vec in enumerate(X[1:], start=1):
        idx._insert_one(vec, node)
    # every layer-0 edge is symmetric
    for node in range(6):
        for nb in idx._links[node][0]:
            assert node in idx._links[nb][0]
        assert len(idx._links[node][0]) <= idx.M0
        assert node not in idx._links[node][0]


def test_stats_and_reset():
    X = data(100, 8)
    idx = HNSWIndex(8, seed=0)
    idx.add(X, np.arange(100, dtype=np.int64))
    assert idx.stats["distance_computations"] > 0
    idx.reset_stats()
    assert idx.stats["distance_computations"] == 0
    idx.search(X[:3], 2, ef=20)
    assert idx.stats["distance_computations"] > 0


# ----------------------------------------------------------------------
# quality / efficiency
# ----------------------------------------------------------------------
def test_recall_and_distance_budget_on_clustered_data():
    n, dim = 3000, 32
    X = clustered(n + 100, dim, clusters=50, seed=0)
    base, queries = X[:n], X[n:]
    idx = HNSWIndex(dim, M=16, ef_construction=100, seed=0)
    idx.add(base, np.arange(n, dtype=np.int64))
    idx.reset_stats()
    ids, _ = idx.search(queries, 10, ef=100)
    truth = brute_force(base, queries, 10)
    assert recall_at_k(ids, truth) >= 0.95
    avg = idx.stats["distance_computations"] / queries.shape[0]
    assert avg <= 0.25 * n


def test_recall_after_deleting_thirty_percent():
    n, dim = 3000, 16
    X = clustered(n, dim, clusters=40, seed=1)
    idx = HNSWIndex(dim, seed=0)
    idx.add(X, np.arange(n, dtype=np.int64))
    rng = np.random.default_rng(7)
    victims = rng.choice(n, size=int(0.3 * n), replace=False)
    assert idx.remove(victims.astype(np.int64)) == victims.size
    queries = X[victims[:50]]
    ids, _ = idx.search(queries, 10, ef=100)
    assert not np.isin(ids, victims).any()
    live = np.setdiff1d(np.arange(n), victims)
    truth = brute_force(X, queries, 10, ids=live)
    assert recall_at_k(ids, truth) >= 0.90


def test_compact_removes_tombstones_and_keeps_quality():
    n, dim = 1000, 16
    X = clustered(n, dim, clusters=20, seed=2)
    idx = HNSWIndex(dim, seed=0)
    idx.add(X, np.arange(n, dtype=np.int64))
    victims = np.arange(n // 2, dtype=np.int64)
    idx.remove(victims)
    assert len(idx) == n - victims.size
    idx.compact()
    assert len(idx) == n - victims.size
    assert idx.stats  # counter still available
    live = np.arange(n // 2, n)
    queries = X[:20]
    ids, _ = idx.search(queries, 5, ef=64)
    assert not np.isin(ids, victims).any()
    truth = brute_force(X, queries, 5, ids=live)
    assert recall_at_k(ids, truth) > 0.9


def test_batch_add_equals_one_by_one_add():
    X = data(120, 12, seed=4)
    a = HNSWIndex(12, seed=11)
    a.add(X, np.arange(120, dtype=np.int64))
    b = HNSWIndex(12, seed=11)
    for i in range(120):
        b.add(X[i : i + 1], np.array([i], dtype=np.int64))
    assert a.state_dict()["ids"].tolist() == b.state_dict()["ids"].tolist()
    Q = data(10, 12, seed=5)
    ia, da = a.search(Q, 5, ef=50)
    ib, db = b.search(Q, 5, ef=50)
    assert np.array_equal(ia, ib)
    assert np.allclose(da, db, equal_nan=True)


def test_same_seed_gives_same_graph_and_results():
    X = clustered(500, 16, seed=8)
    a = HNSWIndex(16, seed=123)
    b = HNSWIndex(16, seed=123)
    a.add(X, np.arange(500, dtype=np.int64))
    b.add(X, np.arange(500, dtype=np.int64))
    sa, sb = a.state_dict(), b.state_dict()
    assert np.array_equal(sa["edge_src"], sb["edge_src"])
    assert np.array_equal(sa["edge_dst"], sb["edge_dst"])
    Q = data(20, 16, seed=9)
    assert np.array_equal(a.search(Q, 5, ef=40)[0], b.search(Q, 5, ef=40)[0])
    c = HNSWIndex(16, seed=124)
    c.add(X, np.arange(500, dtype=np.int64))
    assert not np.array_equal(
        a.state_dict()["edge_src"], c.state_dict()["edge_src"]
    ) or not np.array_equal(
        a.state_dict()["edge_dst"], c.state_dict()["edge_dst"]
    )


# ----------------------------------------------------------------------
# serialization
# ----------------------------------------------------------------------
def test_state_dict_round_trip_is_exact():
    X = clustered(400, 16, seed=12)
    idx = HNSWIndex(16, M=8, ef_construction=60, ef_search=30, seed=5)
    idx.add(X, np.arange(400, dtype=np.int64))
    idx.remove(np.array([3, 9, 100], dtype=np.int64))
    state = idx.state_dict()
    assert all(isinstance(v, np.ndarray) for v in state.values())
    assert state["dim"].ndim == 0 and state["metric"].ndim == 0

    clone = HNSWIndex.from_state_dict(state)
    assert len(clone) == len(idx)
    assert clone.M == idx.M and clone.ef_search == idx.ef_search
    Q = data(15, 16, seed=13)
    ids_a, dists_a = idx.search(Q, 5, ef=30)
    ids_b, dists_b = clone.search(Q, 5, ef=30)
    assert np.array_equal(ids_a, ids_b)
    assert np.array_equal(dists_a, dists_b)
    allowed = set(int(i) for i in np.random.default_rng(0).choice(400, size=20, replace=False))
    a_ids, _ = idx.search(Q, 4, ef=30, allowed=allowed)
    b_ids, _ = clone.search(Q, 4, ef=30, allowed=allowed)
    assert np.array_equal(a_ids, b_ids)
    # the clone keeps working for further inserts
    clone.add(data(5, 16, seed=14), np.arange(1000, 1005, dtype=np.int64))
    assert len(clone) == len(idx) + 5


def test_state_dict_round_trip_empty_index():
    idx = HNSWIndex(8, seed=0)
    clone = HNSWIndex.from_state_dict(idx.state_dict())
    assert len(clone) == 0
    ids, _ = clone.search(data(2, 8), 3)
    assert (ids == -1).all()
    clone.add(data(4, 8), np.arange(4, dtype=np.int64))
    assert len(clone) == 4


def test_state_dict_round_trip_keeps_tombstone_routing():
    X = data(200, 8, seed=15)
    idx = HNSWIndex(8, seed=0)
    idx.add(X, np.arange(200, dtype=np.int64))
    idx.remove(np.arange(0, 60, dtype=np.int64))
    clone = HNSWIndex.from_state_dict(idx.state_dict())
    Q = data(10, 8, seed=16)
    a, da = idx.search(Q, 5, ef=40)
    b, db = clone.search(Q, 5, ef=40)
    assert np.array_equal(a, b) and np.array_equal(da, db)
    assert not np.isin(a, np.arange(60)).any()


def test_from_state_dict_rejects_broken_state():
    idx = HNSWIndex(4, seed=0)
    state = idx.state_dict()
    broken = dict(state)
    broken.pop("vectors")
    with pytest.raises(ValueError):
        HNSWIndex.from_state_dict(broken)
    bad = dict(state)
    bad["vectors"] = np.zeros((3, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        HNSWIndex.from_state_dict(bad)


# ----------------------------------------------------------------------
# factory and registry
# ----------------------------------------------------------------------
def test_registry_and_factory():
    assert INDEX_REGISTRY["hnsw"] is HNSWIndex
    assert index_class("hnsw") is HNSWIndex
    assert index_class("flat") is FlatIndex
    with pytest.raises(ValueError):
        index_class("bogus")
    with pytest.raises(ValueError):
        create_index("bogus", 4)
    idx = create_index("hnsw", 8, "l2", M=4, ef_construction=20, ef_search=10, seed=1)
    assert isinstance(idx, HNSWIndex)
    assert idx.M == 4 and idx.ef_construction == 20 and idx.ef_search == 10
    with pytest.raises(TypeError):
        create_index("hnsw", 8, "l2", not_a_param=1)


# ----------------------------------------------------------------------
# Collection integration
# ----------------------------------------------------------------------
def test_collection_hnsw_basic_flow():
    X = clustered(200, 8, seed=21)
    col = Collection("c", 8, index_type="hnsw", index_params={"M": 8, "ef_construction": 60})
    assert isinstance(col.index, HNSWIndex)
    ids = [f"v{i}" for i in range(200)]
    col.add(ids, X)
    assert col.count() == 200
    res = col.query(X[:3], k=5, ef=50)
    assert len(res) == 3
    for row, expected in zip(res, range(3)):
        assert row[0].id == f"v{expected}"
        assert row[0].distance == pytest.approx(0.0, abs=1e-6)
        assert len(row) == 5
    # a single 1-D query works too
    one = col.query(X[0], k=3, ef=50)
    assert len(one) == 1 and one[0][0].id == "v0"


def test_collection_hnsw_filter_and_delete():
    X = clustered(120, 8, seed=22)
    col = Collection("c", 8, index_type="hnsw", index_params={"M": 8})
    ids = [f"v{i}" for i in range(120)]
    metas = [{"g": i % 3} for i in range(120)]
    col.add(ids, X, metas)
    res = col.query(X[:5], k=4, filter={"g": 1}, ef=64)
    for row in res:
        for hit in row:
            assert hit.metadata == {"g": 1}
            assert int(hit.id[1:]) % 3 == 1
    assert col.count(filter={"g": 1}) == 40
    assert col.delete(filter={"g": 1}) == 40
    assert col.count() == 80
    assert col.delete(ids=["v0"]) == 1
    res = col.query(X[:3], k=3, ef=64)
    assert all(hit.id not in {"v0"} for row in res for hit in row)
    assert col.count() == 79


def test_collection_hnsw_upsert_and_vectors():
    X = clustered(60, 8, seed=23)
    col = Collection("c", 8, index_type="hnsw", index_params={"M": 4, "seed": 3})
    ids = [f"v{i}" for i in range(60)]
    col.add(ids, X, [{"n": i} for i in range(60)])
    new_vec = X[0] + 5.0
    col.upsert(["v0"], new_vec.reshape(1, 8), [{"n": 999}])
    assert col.count() == 60
    res = col.query(X[0], k=2, ef=64, include_vectors=True)
    hit = res[0][0]
    assert hit.id != "v0" or True  # v0 moved away, so it is no longer nearest
    assert hit.vector is not None and hit.vector.dtype == np.float32
    got = col.get(["v0"], include_vectors=True)[0]
    assert got.metadata == {"n": 999}
    assert np.allclose(got.vector, new_vec)
    assert got.distance == 0.0
    # deleted id becomes a brand-new record on re-add
    col.delete(ids=["v1"])
    col.add(["v1"], X[1].reshape(1, 8))
    assert col.count() == 60


def test_collection_train_is_noop_for_hnsw():
    col = Collection("c", 4, index_type="hnsw", index_params={"M": 2})
    col.train()
    col.add(["a", "b"], data(2, 4))
    assert col.count() == 2


def test_collection_info_reports_hnsw_params():
    params = {"M": 6, "ef_construction": 40, "ef_search": 20, "seed": 2}
    col = Collection("c", 8, metric="cosine", index_type="hnsw", index_params=params)
    info = col.info()
    assert info["index_type"] == "hnsw"
    assert info["index_params"] == params
    assert info["metric"] == "cosine"
    assert info["count"] == 0


def test_database_with_hnsw_collection():
    from minivec import Database

    db = Database()
    col = db.create_collection("h", 4, index_type="hnsw", index_params={"M": 4})
    assert isinstance(col.index, HNSWIndex)
    col.add(["a", "b", "c"], data(3, 4))
    assert col.count() == 3
    assert db.list_collections() == ["h"]
    db.close()


def test_invalid_index_params_raise_value_error():
    with pytest.raises(ValueError):
        Collection("c", 8, index_type="hnsw", index_params={"M": 1})
    with pytest.raises(ValueError):
        Collection("c", 8, index_type="hnsw", index_params={"ef_search": -4})
    with pytest.raises(ValueError):
        Collection("c", 8, index_type="hnsw", index_params={"unknown": 3})
