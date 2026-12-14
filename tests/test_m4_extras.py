"""Extra tests for milestone M4 (k-means, product quantisation, IVF-PQ)."""

from __future__ import annotations

import numpy as np
import pytest

from minivec import Collection, Database, create_index, index_class
from minivec.index.base import BaseIndex
from minivec.index.flat import FlatIndex
from minivec.index.ivfpq import IVFPQIndex
from minivec.index.kmeans import assign, kmeans, kmeans_pp_init
from minivec.index.pq import ProductQuantizer


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def data(n: int, d: int = 16, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


def clustered(n: int, d: int = 16, clusters: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, d)).astype(np.float32)
    which = rng.integers(0, clusters, size=n)
    return (centers[which] + 0.2 * rng.standard_normal((n, d))).astype(np.float32)


def objective(X: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> float:
    return float(((X - centroids[labels]) ** 2).sum())


def recall_at_k(pred: np.ndarray, truth: np.ndarray) -> float:
    total = 0.0
    for p, t in zip(pred.tolist(), truth.tolist()):
        ps = {x for x in p if x != -1}
        ts = {x for x in t if x != -1}
        total += len(ps & ts) / max(1, len(ts))
    return total / max(1, len(pred))


def brute_truth(X: np.ndarray, Q: np.ndarray, k: int) -> np.ndarray:
    flat = FlatIndex(X.shape[1])
    flat.add(X, np.arange(X.shape[0], dtype=np.int64))
    ids, _ = flat.search(Q, k)
    return ids


# ----------------------------------------------------------------------
# k-means
# ----------------------------------------------------------------------
def test_kmeans_pp_init_returns_points():
    X = data(50, 4)
    rng = np.random.default_rng(0)
    C = kmeans_pp_init(X, 5, rng)
    assert C.shape == (5, 4)
    for row in C:
        assert np.any(np.all(np.isclose(X, row), axis=1))
    # k == 1 returns a single existing point
    single = kmeans_pp_init(X, 1, np.random.default_rng(0))
    assert single.shape == (1, 4)


def test_kmeans_pp_init_is_reproducible():
    X = data(80, 5)
    a = kmeans_pp_init(X, 6, np.random.default_rng(11))
    b = kmeans_pp_init(X, 6, np.random.default_rng(11))
    assert np.array_equal(a, b)
    c = kmeans_pp_init(X, 6, np.random.default_rng(12))
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "3"])
def test_kmeans_pp_init_invalid_k(k):
    X = data(10, 4)
    with pytest.raises(ValueError):
        kmeans_pp_init(X, k, np.random.default_rng(0))


def test_kmeans_pp_init_k_too_large():
    with pytest.raises(ValueError):
        kmeans_pp_init(data(3, 4), 4, np.random.default_rng(0))


def test_kmeans_pp_init_rejects_bad_matrix():
    with pytest.raises(ValueError):
        kmeans_pp_init(np.zeros(4, dtype=np.float32), 1, np.random.default_rng(0))


def test_assign_matches_brute_force():
    rng = np.random.default_rng(0)
    X = data(700, 8)
    C = data(11, 8, seed=5)
    labels = assign(X, C)
    assert labels.shape == (700,)
    assert labels.dtype == np.int64
    naive = np.argmin(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)
    assert np.array_equal(labels, naive)


def test_assign_handles_large_input():
    X = data(5000, 4)
    C = data(6, 4, seed=3)
    labels = assign(X, C)
    naive = np.argmin(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)
    assert np.array_equal(labels, naive)


def test_assign_validation():
    X = data(5, 4)
    with pytest.raises(ValueError):
        assign(X, data(3, 5))
    with pytest.raises(ValueError):
        assign(X, np.empty((0, 4)))
    with pytest.raises(ValueError):
        assign(np.zeros(4, dtype=np.float32), data(2, 4))
    assert assign(np.empty((0, 4)), data(2, 4)).shape == (0,)


def test_kmeans_basic_properties():
    X = data(400, 16)
    C, labels = kmeans(X, 8, seed=0)
    assert C.shape == (8, 16)
    assert labels.shape == (400,)
    assert len(np.unique(labels)) == 8
    # labels are the nearest assignment of the returned centroids
    assert np.array_equal(assign(X, C), labels)


def test_kmeans_objective_is_monotone():
    X = clustered(600, 12, 10, seed=2)
    previous = None
    for n_iter in [0, 1, 2, 3, 4, 6, 10, 20, 40]:
        C, labels = kmeans(X, 10, n_iter=n_iter, seed=3)
        value = objective(X, C, labels)
        if previous is not None:
            assert value <= previous + 1e-9, (n_iter, value, previous)
        previous = value
        assert len(np.unique(labels)) == 10


def test_kmeans_no_empty_clusters():
    X = clustered(300, 8, 12, seed=1)
    C, labels = kmeans(X, 12, n_iter=15, seed=1)
    counts = np.bincount(labels, minlength=12)
    assert counts.min() >= 1


def test_kmeans_is_reproducible():
    X = data(300, 8)
    C1, l1 = kmeans(X, 5, seed=7)
    C2, l2 = kmeans(X, 5, seed=7)
    assert np.array_equal(C1, C2) and np.array_equal(l1, l2)


def test_kmeans_single_cluster_is_the_mean():
    X = data(200, 6)
    C, labels = kmeans(X, 1, n_iter=30, seed=0)
    assert C.shape == (1, 6)
    assert np.all(labels == 0)
    assert np.allclose(C[0], X.mean(axis=0), atol=1e-4)


def test_kmeans_k_equals_n():
    X = data(6, 3)
    C, labels = kmeans(X, 6, n_iter=5, seed=0)
    assert C.shape == (6, 3)
    assert len(np.unique(labels)) == 6
    assert objective(X, C, labels) < 1e-9


def test_kmeans_k_greater_than_n():
    with pytest.raises(ValueError):
        kmeans(data(4, 3), 5)


@pytest.mark.parametrize(
    "kwargs",
    [{"k": 0}, {"k": -2}, {"k": 2.5}, {"k": 3, "n_iter": -1}, {"k": 3, "n_iter": 1.5}],
)
def test_kmeans_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        kmeans(data(20, 3), **kwargs)


def test_kmeans_rejects_bad_matrix():
    with pytest.raises(ValueError):
        kmeans(np.zeros(4, dtype=np.float32), 2)
    with pytest.raises(ValueError):
        kmeans(np.array([["a", "b"]]), 1)


def test_kmeans_duplicate_points_do_not_crash():
    X = np.concatenate([np.zeros((20, 3)), np.ones((20, 3))]).astype(np.float32)
    C, labels = kmeans(X, 4, n_iter=10, seed=0)
    assert np.array_equal(assign(X, C), labels)
    assert len(np.unique(labels)) == 2


# ----------------------------------------------------------------------
# product quantiser
# ----------------------------------------------------------------------
def test_pq_construction_validation():
    pq = ProductQuantizer(16, 4, nbits=8)
    assert (pq.dim, pq.m, pq.nbits) == (16, 4, 8)
    assert pq.ksub == 256 and pq.dsub == 4
    assert pq.is_trained is False
    with pytest.raises(ValueError):
        ProductQuantizer(15, 4)
    with pytest.raises(ValueError):
        ProductQuantizer(16, 4, nbits=9)
    with pytest.raises(ValueError):
        ProductQuantizer(16, 0)
    with pytest.raises(ValueError):
        ProductQuantizer(0, 1)
    with pytest.raises(ValueError):
        ProductQuantizer(16, 4, nbits=0)
    with pytest.raises(ValueError):
        ProductQuantizer(16, 4, nbits=2.5)


def test_pq_untrained_raises_runtime_error():
    pq = ProductQuantizer(16, 4)
    with pytest.raises(RuntimeError):
        pq.encode(data(5, 16))
    with pytest.raises(RuntimeError):
        pq.decode(np.zeros((5, 4), dtype=np.uint8))
    with pytest.raises(RuntimeError):
        pq.adc_table(np.zeros(16, dtype=np.float32))
    # adc_distances only needs the lookup table, so it also works untrained
    table = np.arange(4 * 256, dtype=np.float64).reshape(4, 256)
    codes = np.zeros((3, 4), dtype=np.uint8)
    assert np.allclose(pq.adc_distances(table, codes), [1536.0] * 3)


def test_pq_train_shapes_and_flags():
    pq = ProductQuantizer(16, 4, nbits=4)
    pq.train(data(300, 16), seed=0)
    assert pq.is_trained
    assert pq.codebooks.shape == (4, 16, 4)
    codes = pq.encode(data(7, 16))
    assert codes.shape == (7, 4) and codes.dtype == np.uint8
    assert int(codes.max()) < 16
    table = pq.adc_table(data(1, 16)[0])
    assert table.shape == (4, 16)


def test_pq_train_needs_enough_vectors():
    pq = ProductQuantizer(16, 4, nbits=8)
    with pytest.raises(ValueError):
        pq.train(data(100, 16))


def test_pq_encode_decode_shapes_and_error():
    X = data(500, 16)
    pq = ProductQuantizer(16, 4)
    pq.train(X, seed=0)
    codes = pq.encode(X)
    recon = pq.decode(codes)
    assert recon.shape == X.shape and recon.dtype == np.float32
    err = float(((X - recon) ** 2).sum())
    # a random codebook of the same rate must be clearly worse
    rng = np.random.default_rng(1)
    random_pq = ProductQuantizer(16, 4)
    random_pq._codebooks = (
        rng.standard_normal(pq.codebooks.shape).astype(np.float32) * 0.3
    )
    random_err = float(((X - random_pq.decode(random_pq.encode(X))) ** 2).sum())
    assert err < random_err


def test_pq_encode_decode_roundtrip_is_stable():
    X = data(300, 8)
    pq = ProductQuantizer(8, 2, nbits=4)
    pq.train(X, seed=0)
    codes = pq.encode(X)
    again = pq.encode(pq.decode(codes))
    assert np.array_equal(codes, again)


def test_pq_is_reproducible():
    X = data(300, 8)
    a = ProductQuantizer(8, 2)
    b = ProductQuantizer(8, 2)
    a.train(X, seed=5)
    b.train(X, seed=5)
    assert np.array_equal(a.codebooks, b.codebooks)
    assert np.array_equal(a.encode(X), b.encode(X))


def test_pq_adc_table_matches_l2_distances():
    X = data(400, 8)
    pq = ProductQuantizer(8, 2, nbits=4)
    pq.train(X, seed=0)
    q = data(1, 8)[0]
    table = pq.adc_table(q)
    assert table.shape == (2, 16)
    for i in range(2):
        book = pq.codebooks[i]
        sub_q = q[i * 4 : (i + 1) * 4]
        expected = ((book.astype(np.float64) - sub_q.astype(np.float64)) ** 2).sum(1)
        assert np.allclose(table[i], expected)


def test_pq_adc_distances_matches_loop():
    X = data(400, 8)
    pq = ProductQuantizer(8, 2, nbits=4)
    pq.train(X, seed=0)
    q = data(1, 8)[0]
    table = pq.adc_table(q)
    codes = pq.encode(data(20, 8, seed=3))
    got = pq.adc_distances(table, codes)
    expected = np.array(
        [sum(table[i, int(code[i])] for i in range(2)) for code in codes]
    )
    assert got.shape == (20,)
    assert np.allclose(got, expected)


def test_pq_adc_distances_equals_distance_to_reconstruction():
    X = data(400, 8)
    pq = ProductQuantizer(8, 2, nbits=4)
    pq.train(X, seed=0)
    q = data(1, 8)[0]
    rows = data(15, 8, seed=4)
    codes = pq.encode(rows)
    recon = pq.decode(codes)
    approx = pq.adc_distances(pq.adc_table(q), codes)
    exact = ((recon.astype(np.float64) - q.astype(np.float64)) ** 2).sum(1)
    assert np.allclose(approx, exact, atol=1e-4)


def test_pq_adc_distances_validation():
    pq = ProductQuantizer(8, 2, nbits=4)
    pq.train(data(300, 8), seed=0)
    table = pq.adc_table(data(1, 8)[0])
    with pytest.raises(ValueError):
        pq.adc_distances(np.zeros((3, 16)), np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        pq.adc_distances(table, np.zeros((2, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        pq.adc_distances(table, np.full((2, 2), 99, dtype=np.uint8))
    assert pq.adc_distances(table, np.empty((0, 2), dtype=np.uint8)).shape == (0,)


def test_pq_decode_validation():
    pq = ProductQuantizer(8, 2, nbits=4)
    pq.train(data(300, 8), seed=0)
    with pytest.raises(ValueError):
        pq.decode(np.zeros((2, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        pq.decode(np.full((2, 2), 200, dtype=np.uint8))
    with pytest.raises(ValueError):
        pq.decode(np.zeros((2, 2), dtype=np.float32))


def test_pq_state_dict_roundtrip():
    X = data(300, 8)
    pq = ProductQuantizer(8, 2, nbits=4)
    pq.train(X, seed=2)
    clone = ProductQuantizer.from_state_dict(pq.state_dict())
    assert np.array_equal(clone.codebooks, pq.codebooks)
    q = data(1, 8)[0]
    assert np.allclose(clone.adc_table(q), pq.adc_table(q))
    with pytest.raises(ValueError):
        ProductQuantizer.from_state_dict(
            {**pq.state_dict(), "codebooks": np.zeros((2, 3, 4), dtype=np.float32)}
        )


# ----------------------------------------------------------------------
# IVF-PQ index
# ----------------------------------------------------------------------
def make_trained(X: np.ndarray, **kwargs) -> IVFPQIndex:
    params = {"nlist": 8, "m": 4, "nbits": 8, "nprobe": 8, "seed": 0}
    params.update(kwargs)
    idx = IVFPQIndex(X.shape[1], **params)
    idx.train(X)
    idx.add(X, np.arange(X.shape[0], dtype=np.int64))
    return idx


def test_ivfpq_construction_validation():
    idx = IVFPQIndex(16)
    assert idx.dim == 16 and idx.metric == "l2"
    assert idx.nlist == 64 and idx.m == 8 and idx.nbits == 8
    assert idx.nprobe == 8 and idx.keep_raw is True
    assert idx.is_trained is False
    assert len(idx) == 0
    assert idx.stats["distance_computations"] == 0
    with pytest.raises(ValueError):
        IVFPQIndex(16, metric="ip")
    with pytest.raises(ValueError):
        IVFPQIndex(16, metric="hamming")
    with pytest.raises(ValueError):
        IVFPQIndex(16, m=3)
    with pytest.raises(ValueError):
        IVFPQIndex(16, nbits=9)
    with pytest.raises(ValueError):
        IVFPQIndex(16, nlist=0)
    with pytest.raises(ValueError):
        IVFPQIndex(16, nprobe=0)
    with pytest.raises(ValueError):
        IVFPQIndex(16, keep_raw="yes")
    with pytest.raises(ValueError):
        IVFPQIndex(0)


def test_ivfpq_is_a_base_index_and_registered():
    assert issubclass(IVFPQIndex, BaseIndex)
    assert index_class("ivfpq") is IVFPQIndex
    idx = create_index("ivfpq", 16, "l2", nlist=4, m=4)
    assert isinstance(idx, IVFPQIndex)
    assert idx.nlist == 4 and idx.m == 4


def test_ivfpq_untrained_errors():
    idx = IVFPQIndex(16, nlist=4, m=4)
    with pytest.raises(RuntimeError):
        idx.add(data(10, 16), np.arange(10, dtype=np.int64))
    with pytest.raises(RuntimeError):
        idx.search(data(2, 16), 3)
    with pytest.raises(RuntimeError):
        idx.remove(np.array([0], dtype=np.int64))
    with pytest.raises(RuntimeError):
        idx._probe(data(1, 16)[0], 2)
    assert len(idx) == 0
    assert (0 in idx) is False


def test_ivfpq_train_needs_enough_samples():
    idx = IVFPQIndex(16, nlist=8, m=4)
    with pytest.raises(ValueError):
        idx.train(data(200, 16))
    big = IVFPQIndex(16, nlist=300 // 2, m=4, nbits=4)
    with pytest.raises(ValueError):
        big.train(data(20, 16))
    ok = IVFPQIndex(16, nlist=8, m=4, nbits=4)
    ok.train(data(16, 16))
    assert ok.is_trained


def test_ivfpq_train_rejects_bad_matrix():
    idx = IVFPQIndex(16, nlist=2, m=4, nbits=2)
    with pytest.raises(ValueError):
        idx.train(data(50, 8))
    with pytest.raises(ValueError):
        idx.train(np.zeros(16, dtype=np.float32))


def test_ivfpq_add_remove_contains():
    X = data(500, 16)
    idx = make_trained(X)
    assert len(idx) == 500
    assert 0 in idx and 499 in idx
    assert 500 not in idx and -1 not in idx and "x" not in idx
    removed = idx.remove(np.array([0, 1, 99999], dtype=np.int64))
    assert removed == 2
    assert len(idx) == 498
    assert 0 not in idx and 1 not in idx
    assert idx.remove(np.array([0], dtype=np.int64)) == 0
    # re-adding a removed id works
    idx.add(X[:2], np.array([0, 1], dtype=np.int64))
    assert len(idx) == 500 and 0 in idx and 1 in idx


def test_ivfpq_add_duplicate_is_atomic():
    X = data(500, 16)
    idx = make_trained(X)
    extra = data(10, 16, seed=9)
    with pytest.raises(ValueError):
        idx.add(extra, np.arange(495, 505, dtype=np.int64))
    assert len(idx) == 500
    assert 505 not in idx
    with pytest.raises(ValueError):
        idx.add(extra[:3], np.array([1, 1, 2], dtype=np.int64))
    assert len(idx) == 500
    assert 505 not in idx and 506 not in idx


def test_ivfpq_add_dimension_mismatch():
    X = data(500, 16)
    idx = make_trained(X)
    with pytest.raises(ValueError):
        idx.add(data(2, 8), np.array([1000, 1001], dtype=np.int64))
    with pytest.raises(ValueError):
        idx.add(X[:2], np.array([1000], dtype=np.int64))


def test_ivfpq_probe_returns_nearest_lists():
    X = clustered(600, 16, 8, seed=0)
    idx = make_trained(X, nlist=8, m=4)
    q = clustered(1, 16, 8, seed=5)[0]
    lists = idx._probe(q, 3)
    assert lists.shape == (3,)
    dists = ((idx.coarse_centroids.astype(np.float64) - q.astype(np.float64)) ** 2).sum(1)
    assert sorted(lists.tolist()) == sorted(np.argsort(dists)[:3].tolist())
    assert dists[lists[0]] <= dists[lists[1]] <= dists[lists[2]]
    # nprobe larger than nlist is clamped
    assert idx._probe(q, 100).shape == (8,)
    # a batch query returns one row per query
    batch = idx._probe(clustered(4, 16, 8, seed=6), 2)
    assert batch.shape == (4, 2)


def test_ivfpq_probe_validation():
    X = data(400, 16)
    idx = make_trained(X, nlist=4, m=4)
    with pytest.raises(ValueError):
        idx._probe(data(1, 8)[0], 2)
    with pytest.raises(ValueError):
        idx._probe(data(1, 16)[0], 0)


def test_ivfpq_search_shapes_and_order():
    X = clustered(600, 16, 8, seed=0)
    idx = make_trained(X, nlist=8, m=4)
    Q = clustered(5, 16, 8, seed=3)
    ids, dists = idx.search(Q, 10)
    assert ids.shape == (5, 10) and dists.shape == (5, 10)
    assert ids.dtype == np.int64 and dists.dtype == np.float64
    assert np.all(np.diff(dists, axis=1) >= -1e-9)
    assert not np.isinf(dists).any()
    # a single query is accepted
    single_ids, single_d = idx.search(Q[0], 10)
    assert single_ids.shape == (1, 10)
    assert np.array_equal(single_ids[0], ids[0])
    assert np.allclose(single_d[0], dists[0])


def test_ivfpq_search_overfetches_for_rerank():
    X = clustered(600, 16, 8, seed=0)
    idx = make_trained(X, nlist=8, m=4)
    Q = clustered(5, 16, 8, seed=3)
    approx_ids, _ = idx.search(Q, 5, nprobe=8)
    rerank_ids, _ = idx.search(Q, 5, nprobe=8, rerank=4)
    assert approx_ids.shape == rerank_ids.shape
    # reranking can only reorder the candidates it was given; the exact
    # neighbours must still be found
    truth = brute_truth(X, Q, 5)
    assert recall_at_k(rerank_ids, truth) >= recall_at_k(approx_ids, truth) - 1.0


def test_ivfpq_search_pads_when_fewer_results():
    X = data(400, 16)
    idx = make_trained(X, nlist=4, m=4)
    idx.remove(np.arange(3, 400, dtype=np.int64))
    ids, dists = idx.search(X[:4], 5, nprobe=4)
    assert ids.shape == (4, 5)
    assert sorted(ids[0, :3].tolist()) == [0, 1, 2]
    assert np.isinf(dists[0, 3:]).all()
    assert (ids[0, 3:] == -1).all()


def test_ivfpq_search_k_zero_and_empty_index():
    X = data(400, 16)
    idx = make_trained(X, nlist=4, m=4)
    ids, dists = idx.search(X[:2], 0)
    assert ids.shape == (2, 0) and dists.shape == (2, 0)
    empty = IVFPQIndex(16, nlist=4, m=4)
    empty.train(X)
    ids, dists = empty.search(X[:2], 3)
    assert (ids == -1).all() and np.isinf(dists).all()


def test_ivfpq_search_allowed():
    X = data(400, 16)
    idx = make_trained(X, nlist=4, m=4)
    allowed = {1, 7, 42, 99, 300}
    ids, _ = idx.search(X[:6], 5, allowed=allowed, nprobe=4)
    for row in ids.tolist():
        got = {x for x in row if x != -1}
        assert got <= allowed
        assert got == allowed
    full, _ = idx.search(X[:1], 5, allowed=allowed, nprobe=4, rerank=3)
    assert {x for x in full[0].tolist() if x != -1} == allowed
    pad_ids, pad_d = idx.search(X[:1], 3, allowed=set())
    assert (pad_ids == -1).all() and np.isinf(pad_d).all()
    unknown, _ = idx.search(X[:1], 3, allowed={10 ** 6, 10 ** 6 + 1})
    assert (unknown == -1).all()


def test_ivfpq_search_allowed_with_rerank_and_deletions():
    X = clustered(600, 16, 8, seed=0)
    idx = make_trained(X, nlist=8, m=4)
    idx.remove(np.array([1, 7, 42], dtype=np.int64))
    allowed = {1, 7, 42, 100, 101}
    ids, dists = idx.search(X[:5], 5, allowed=allowed, nprobe=8, rerank=2)
    for row, drow in zip(ids.tolist(), dists.tolist()):
        got = {x for x in row if x != -1}
        assert got == {100, 101}
        finite = [d for d in drow if np.isfinite(d)]
        assert finite == sorted(finite)
        assert all(np.isinf(d) for d in drow[len(finite):])


def test_ivfpq_rerank_requires_keep_raw():
    X = data(400, 16)
    idx = make_trained(X, nlist=4, m=4, keep_raw=False)
    with pytest.raises(ValueError):
        idx.search(X[:2], 3, rerank=2)
    ids, _ = idx.search(X[:2], 3, rerank=0)
    assert ids.shape == (2, 3)
    assert idx.memory_bytes()["raw"] == 0


def test_ivfpq_search_param_validation():
    X = data(400, 16)
    idx = make_trained(X, nlist=4, m=4)
    with pytest.raises(ValueError):
        idx.search(X[:1], 3, nprobe=0)
    with pytest.raises(ValueError):
        idx.search(X[:1], 3, rerank=-1)
    with pytest.raises(ValueError):
        idx.search(X[:1], 3, rerank=1.5)
    with pytest.raises(ValueError):
        idx.search(X[:1], -1)
    with pytest.raises(ValueError):
        idx.search(data(1, 8), 3)


def test_ivfpq_memory_bytes_and_code_rate():
    X = clustered(2000, 32, 10, seed=0)
    idx = make_trained(X, nlist=16, m=8)
    mem = idx.memory_bytes()
    assert set(mem) == {"codes", "raw", "centroids"}
    assert mem["codes"] == 2000 * 8
    assert mem["raw"] == 2000 * 32 * 4
    assert mem["codes"] * 12 <= X.nbytes
    assert mem["centroids"] > 0


def test_ivfpq_stats_count_computations():
    X = clustered(600, 16, 8, seed=0)
    idx = make_trained(X, nlist=8, m=4)
    Q = clustered(3, 16, 8, seed=3)
    idx.reset_stats()
    idx.search(Q, 5, nprobe=2)
    stats = idx.stats
    assert stats["distance_computations"] > 3 * 8
    first = stats["distance_computations"]
    idx.reset_stats()
    assert idx.stats["distance_computations"] == 0
    idx.search(Q, 5, nprobe=8, rerank=2)
    assert idx.stats["distance_computations"] > first


def test_ivfpq_state_dict_roundtrip():
    X = clustered(600, 16, 8, seed=0)
    idx = make_trained(X, nlist=8, m=4)
    idx.remove(np.array([3, 4, 5], dtype=np.int64))
    clone = IVFPQIndex.from_state_dict(idx.state_dict())
    Q = clustered(20, 16, 8, seed=9)
    assert clone.stats["distance_computations"] == 0
    assert len(clone) == len(idx)
    assert 3 not in clone and 0 in clone
    for params in [{}, {"nprobe": 2}, {"nprobe": 8, "rerank": 3}]:
        a_ids, a_d = idx.search(Q, 5, **params)
        b_ids, b_d = clone.search(Q, 5, **params)
        assert np.array_equal(a_ids, b_ids)
        assert np.array_equal(a_d, b_d)
    # the clone is independent
    clone.remove(np.array([0], dtype=np.int64))
    assert len(idx) == 597 and len(clone) == 596


def test_ivfpq_state_dict_of_untrained_index():
    idx = IVFPQIndex(16, nlist=4, m=4, nprobe=2)
    clone = IVFPQIndex.from_state_dict(idx.state_dict())
    assert clone.is_trained is False
    assert clone.nlist == 4 and clone.nprobe == 2
    assert len(clone) == 0


def test_ivfpq_state_dict_can_be_stored_in_npz(tmp_path):
    X = clustered(400, 16, 8, seed=0)
    idx = make_trained(X, nlist=8, m=4)
    path = tmp_path / "state.npz"
    np.savez(path, **idx.state_dict())
    with np.load(path) as loaded:
        clone = IVFPQIndex.from_state_dict({k: loaded[k] for k in loaded.files})
    Q = clustered(5, 16, 8, seed=1)
    a_ids, a_d = idx.search(Q, 4, nprobe=3, rerank=2)
    b_ids, b_d = clone.search(Q, 4, nprobe=3, rerank=2)
    assert np.array_equal(a_ids, b_ids) and np.allclose(a_d, b_d)


def test_ivfpq_state_dict_rejects_bad_state():
    bad = {"dim": np.array(16), "metric": np.array("l2"), "nlist": np.array(4),
           "m": np.array(4), "nbits": np.array(8), "trained": np.array(1)}
    with pytest.raises(ValueError):
        IVFPQIndex.from_state_dict(bad)


def test_ivfpq_cosine_metric():
    X = data(600, 16)
    idx = make_trained(X, nlist=8, m=4, **{})
    idx_cos = IVFPQIndex(16, metric="cosine", nlist=8, m=4, nprobe=8, seed=0)
    idx_cos.train(X)
    idx_cos.add(X, np.arange(600, dtype=np.int64))
    Q = data(10, 16, seed=7)
    ids, _ = idx_cos.search(Q, 5, nprobe=8, rerank=5)
    flat = FlatIndex(16, metric="cosine")
    flat.add(X, np.arange(600, dtype=np.int64))
    truth, _ = flat.search(Q, 5)
    assert recall_at_k(ids, truth) > 0.8
    assert ids.shape == (10, 5)


def test_ivfpq_cosine_ignores_magnitude():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 8)).astype(np.float32)
    idx = IVFPQIndex(8, metric="cosine", nlist=4, m=4, nbits=8, nprobe=4, seed=0)
    idx.train(X)
    idx.add(X, np.arange(400, dtype=np.int64))
    q = X[7].copy()
    scaled = q * 7.5
    a_ids, _ = idx.search(q, 3, nprobe=4, rerank=2)
    b_ids, _ = idx.search(scaled, 3, nprobe=4, rerank=2)
    assert a_ids[0].tolist() == b_ids[0].tolist()
    assert a_ids[0, 0] == 7


def test_ivfpq_recall_on_clustered_data():
    X = clustered(4000, 32, 50, seed=0)
    idx = make_trained(X, nlist=32, m=8, nprobe=8)
    Q = clustered(100, 32, 50, seed=1)
    truth = brute_truth(X, Q, 10)
    ids, _ = idx.search(Q, 10)
    approx = recall_at_k(ids, truth)
    rerank_ids, _ = idx.search(Q, 10, rerank=4)
    reranked = recall_at_k(rerank_ids, truth)
    assert approx >= 0.55, approx
    assert reranked >= 0.90, reranked
    assert reranked >= approx


def test_ivfpq_retrain_keeps_data_when_raw_is_stored():
    X = data(400, 16)
    idx = make_trained(X, nlist=4, m=4, nbits=8)
    before = len(idx)
    idx.train(X[:300])
    assert len(idx) == before
    ids, _ = idx.search(X[:5], 3, nprobe=4, rerank=2)
    assert ids[0, 0] == 0


def test_ivfpq_batch_add_matches_single_adds():
    X = clustered(400, 16, 8, seed=0)
    Q = clustered(20, 16, 8, seed=2)
    batch = IVFPQIndex(16, nlist=8, m=4, nbits=8, nprobe=4, seed=0)
    batch.train(X)
    batch.add(X, np.arange(400, dtype=np.int64))
    single = IVFPQIndex(16, nlist=8, m=4, nbits=8, nprobe=4, seed=0)
    single.train(X)
    for i in range(400):
        single.add(X[i : i + 1], np.array([i], dtype=np.int64))
    a_ids, a_d = batch.search(Q, 5, rerank=2)
    b_ids, b_d = single.search(Q, 5, rerank=2)
    assert np.array_equal(a_ids, b_ids)
    assert np.allclose(a_d, b_d)


# ----------------------------------------------------------------------
# Collection integration
# ----------------------------------------------------------------------
def test_collection_ivfpq_before_and_after_train():
    X = data(600, 16)
    col = Collection(
        "c", 16, index_type="ivfpq", index_params={"nlist": 8, "m": 4, "nprobe": 8}
    )
    ids = [f"v{i}" for i in range(600)]
    col.add(ids, X, [{"i": i} for i in range(600)])
    assert col.count() == 600
    assert col.info()["index_type"] == "ivfpq"
    # before training the collection searches exactly (brute force buffer)
    flat = FlatIndex(16)
    flat.add(X, np.arange(600, dtype=np.int64))
    truth_ids, truth_d = flat.search(X[:5], 5)
    hits = col.query(X[:5], k=5)
    for row, t_row, t_d in zip(hits, truth_ids, truth_d):
        assert [h.id for h in row] == [f"v{int(i)}" for i in t_row]
        assert np.allclose([h.distance for h in row], t_d)
    # search params are ignored before training
    hits2 = col.query(X[:5], k=5, nprobe=1, rerank=4)
    assert [h.id for h in hits2[0]] == [f"v{int(i)}" for i in truth_ids[0]]

    col.train()
    hits3 = col.query(X[:5], k=5, nprobe=8, rerank=4)
    assert len(hits3) == 5
    assert all(len(row) == 5 for row in hits3)
    assert hits3[0][0].id == "v0"
    assert col.count() == 600

    # writes after training go straight into the IVF-PQ index
    col.add(["extra"], X[:1] + 0.1)
    assert col.count() == 601
    assert len(col.index) == 601


def test_collection_ivfpq_explicit_sample_and_errors():
    X = data(600, 16)
    col = Collection(
        "c", 16, index_type="ivfpq", index_params={"nlist": 4, "m": 4}
    )
    col.add(["a", "b"], X[:2])
    with pytest.raises(ValueError):
        col.train()  # too few stored vectors
    col.train(sample=X[:300])
    assert col.count() == 2
    assert [h.id for h in col.query(X[0], k=2, rerank=2)[0]] == ["a", "b"]
    with pytest.raises(ValueError):
        col.train(sample=X[:10])
    with pytest.raises(ValueError):
        col.train(sample=data(300, 8))


def test_collection_ivfpq_crud_and_filters():
    X = clustered(600, 16, 8, seed=0)
    col = Collection(
        "c", 16, index_type="ivfpq", index_params={"nlist": 8, "m": 4, "nprobe": 8}
    )
    ids = [f"v{i}" for i in range(600)]
    md = [{"even": i % 2 == 0, "group": i % 5} for i in range(600)]
    col.add(ids, X, md)
    col.delete(ids=["v0", "v1"])
    col.upsert(["v2"], X[2:3] + 0.5, [{"even": True, "group": 99}])
    assert col.count() == 598
    assert col.get(["v0"])[0] is None
    got = col.get(["v2"], include_vectors=True)[0]
    assert got.metadata == {"even": True, "group": 99}
    assert np.allclose(got.vector, X[2] + 0.5)

    col.train()
    assert col.count() == 598
    res = col.query(X[:5], k=4, filter={"even": True, "group": {"$in": [0, 2]}},
                    nprobe=8, rerank=2)
    for row in res:
        for hit in row:
            assert hit.metadata["even"] is True
            assert hit.metadata["group"] in (0, 2)
    assert col.count(filter={"group": 99}) == 1
    assert col.delete(filter={"group": 99}) == 1
    assert col.count() == 597
    assert col.get(["v2"])[0] is None
    # removed ids are gone from the index as well
    hits_out = col.query(X[2:3], k=5, nprobe=8, rerank=2)
    assert "v2" not in [h.id for h in hits_out[0]]


def test_collection_ivfpq_rejects_ip_metric():
    with pytest.raises(ValueError):
        Collection("c", 8, metric="ip", index_type="ivfpq")


def test_collection_ivfpq_include_vectors_and_metadata_copies():
    X = data(600, 16)
    col = Collection(
        "c", 16, index_type="ivfpq", index_params={"nlist": 4, "m": 4, "nprobe": 4}
    )
    md = {"tag": "a", "nested": {"x": 1}}
    col.add([f"v{i}" for i in range(600)], X, [md] * 600)
    md["tag"] = "mutated"
    col.train()
    hits = col.query(X[:2], k=2, include_vectors=True, rerank=2)
    assert hits[0][0].metadata == {"tag": "a", "nested": {"x": 1}}
    assert hits[0][0].vector is not None
    assert hits[0][0].vector.shape == (16,)
    plain = col.query(X[:2], k=2)
    assert plain[0][0].vector is None


def test_collection_train_is_noop_for_other_index_types():
    X = data(50, 8)
    col = Collection("flat", 8)
    col.add([f"v{i}" for i in range(50)], X)
    assert col.train() is None
    assert col.count() == 50
    hnsw = Collection("g", 8, index_type="hnsw", index_params={"M": 4, "seed": 1})
    hnsw.add([f"v{i}" for i in range(50)], X)
    assert hnsw.train() is None
    assert hnsw.count() == 50


def test_database_with_ivfpq_collection():
    X = data(400, 16)
    with Database() as db:
        col = db.create_collection(
            "ivf", 16, index_type="ivfpq",
            index_params={"nlist": 4, "m": 4, "nprobe": 4},
        )
        col.add([f"v{i}" for i in range(400)], X)
        col.train()
        hits = col.query(X[:3], k=3, rerank=2)
        assert all(len(row) == 3 for row in hits)
        assert db.list_collections() == ["ivf"]
        assert db.get_collection("ivf") is col
