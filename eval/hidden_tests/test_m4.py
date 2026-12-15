"""M4: k-means, product quantization, IVF-PQ."""
import numpy as np
import pytest

from _util import brute, clustered, dist_matrix, recall

from minivec.collection import Collection
from minivec.index import create_index
from minivec.index.ivfpq import IVFPQIndex
from minivec.index.kmeans import assign, kmeans, kmeans_pp_init
from minivec.index.pq import ProductQuantizer

N, D, K = 6000, 32, 10
DATA = clustered(N + 100, D, seed=2)
BASE, Q = DATA[:N], DATA[N:]
GT = brute(Q, BASE, K)[0]


def inertia(X, C, labels):
    return float(((X.astype(np.float64) - C[labels].astype(np.float64)) ** 2).sum())


# ---- k-means ---------------------------------------------------------
def test_kmeans_shapes_and_assignment():
    C, labels = kmeans(BASE[:2000], 20, seed=0)
    assert C.shape == (20, D) and labels.shape == (2000,)
    assert labels.min() >= 0 and labels.max() < 20
    assert np.array_equal(labels, dist_matrix(BASE[:2000], C).argmin(axis=1))


def test_kmeans_no_empty_cluster():
    _, labels = kmeans(BASE[:2000], 64, seed=1)
    assert len(np.unique(labels)) == 64


def test_kmeans_no_empty_cluster_with_duplicates():
    rng = np.random.default_rng(0)
    uniq = rng.standard_normal((12, 4)).astype(np.float32)
    X = np.concatenate([np.repeat(uniq[:2], 60, axis=0), uniq[2:]])
    _, labels = kmeans(X, 12, seed=0)
    assert len(np.unique(labels)) == 12


def test_kmeans_deterministic():
    a, la = kmeans(BASE[:1000], 16, seed=7)
    b, lb = kmeans(BASE[:1000], 16, seed=7)
    assert np.array_equal(a, b) and np.array_equal(la, lb)


def test_kmeans_more_iterations_do_not_hurt():
    X = BASE[:2000]
    c1, l1 = kmeans(X, 32, n_iter=1, seed=3)
    c20, l20 = kmeans(X, 32, n_iter=20, seed=3)
    assert inertia(X, c20, l20) <= inertia(X, c1, l1) * (1 + 1e-6)


def test_kmeans_recovers_separated_blobs():
    rng = np.random.default_rng(5)
    centres = np.eye(6, dtype=np.float32) * 100
    truth = np.repeat(np.arange(6), 50)
    X = centres[truth] + rng.standard_normal((300, 6)).astype(np.float32)
    C, labels = kmeans(X, 6, seed=0)
    for c in range(6):
        assert len(set(truth[labels == c].tolist())) == 1
    assert len(np.unique(labels)) == 6


def test_kmeans_centroid_is_mean_of_members():
    X = BASE[:1500]
    C, labels = kmeans(X, 10, n_iter=50, seed=0)
    for c in range(10):
        assert np.allclose(C[c], X[labels == c].mean(axis=0), atol=1e-2)


def test_kmeans_k_too_large():
    with pytest.raises(ValueError):
        kmeans(BASE[:5], 6)


def test_kmeans_k_equals_n():
    C, labels = kmeans(BASE[:8], 8, seed=0)
    assert len(np.unique(labels)) == 8


def test_kmeans_pp_init_picks_data_points():
    X = BASE[:500]
    C = kmeans_pp_init(X, 12, np.random.default_rng(0))
    assert C.shape == (12, D)
    assert (dist_matrix(C, X).min(axis=1) < 1e-8).all()


def test_assign_matches_brute_force_on_large_input():
    X = clustered(9000, 8, seed=9)
    C = X[:40]
    got = assign(X, C)
    assert got.shape == (9000,)
    d = dist_matrix(X, C)
    assert np.allclose(d[np.arange(9000), got], d.min(axis=1), atol=1e-4)


# ---- PQ --------------------------------------------------------------
@pytest.fixture(scope="module")
def pq():
    q = ProductQuantizer(D, 8)
    q.train(BASE, seed=0)
    return q


def test_pq_constructor_validation():
    with pytest.raises(ValueError):
        ProductQuantizer(30, 8)
    with pytest.raises(ValueError):
        ProductQuantizer(32, 8, nbits=9)


def test_pq_is_trained_flag(pq):
    fresh = ProductQuantizer(D, 8)
    assert fresh.is_trained is False
    assert pq.is_trained is True
    with pytest.raises(RuntimeError):
        fresh.encode(BASE[:2])


def test_pq_encode_decode_shapes(pq):
    codes = pq.encode(BASE[:100])
    assert codes.shape == (100, 8) and codes.dtype == np.uint8
    assert pq.decode(codes).shape == (100, D)


def test_pq_reconstruction_error(pq):
    X = BASE[:2000]
    rec = pq.decode(pq.encode(X))
    mse = float(((X - rec) ** 2).sum(axis=1).mean())
    spread = float(((X - X.mean(axis=0)) ** 2).sum(axis=1).mean())
    assert mse < 0.25 * spread


def test_pq_encode_picks_nearest_codeword(pq):
    X = BASE[:50]
    codes = pq.encode(X)
    rec_err = ((X - pq.decode(codes)) ** 2).sum(axis=1)
    rng = np.random.default_rng(0)
    for _ in range(5):
        other = codes.copy()
        col = rng.integers(0, 8)
        other[:, col] = rng.integers(0, 256, size=50)
        assert (rec_err <= ((X - pq.decode(other)) ** 2).sum(axis=1) + 1e-4).all()


def test_pq_adc_equals_distance_to_reconstruction(pq):
    codes = pq.encode(BASE[:300])
    table = pq.adc_table(Q[0])
    assert table.shape == (8, 256)
    got = pq.adc_distances(table, codes)
    want = ((pq.decode(codes).astype(np.float64) - Q[0]) ** 2).sum(axis=1)
    assert got.shape == (300,)
    assert np.allclose(got, want, rtol=1e-3, atol=1e-3)


def test_pq_small_nbits():
    q = ProductQuantizer(8, 4, nbits=4)
    q.train(clustered(500, 8, seed=3), seed=0)
    codes = q.encode(clustered(50, 8, seed=4))
    assert codes.max() < 16
    assert q.adc_table(np.zeros(8, dtype=np.float32)).shape == (4, 16)


def test_pq_deterministic():
    a, b = ProductQuantizer(D, 4), ProductQuantizer(D, 4)
    a.train(BASE[:1500], seed=1)
    b.train(BASE[:1500], seed=1)
    assert np.array_equal(a.encode(BASE[:100]), b.encode(BASE[:100]))


# ---- IVF-PQ ----------------------------------------------------------
def build(metric="l2", n=N, **kw):
    params = {"nlist": 64, "m": 8, "nprobe": 8, "seed": 0, **kw}
    idx = IVFPQIndex(D, metric, **params)
    idx.train(BASE[:n])
    idx.add(BASE[:n], np.arange(n, dtype=np.int64))
    return idx


@pytest.fixture(scope="module")
def big():
    return build()


def test_ivfpq_factory_and_len(big):
    assert isinstance(create_index("ivfpq", D, "l2", nlist=4, m=4), IVFPQIndex)
    assert len(big) == N and 17 in big and N not in big


def test_ivfpq_rejects_ip():
    with pytest.raises(ValueError):
        IVFPQIndex(D, "ip")


def test_ivfpq_requires_training():
    idx = IVFPQIndex(D, nlist=8, m=4)
    with pytest.raises(RuntimeError):
        idx.add(BASE[:10], np.arange(10))
    with pytest.raises(RuntimeError):
        idx.search(Q[:1], 3)


def test_ivfpq_train_needs_enough_samples():
    with pytest.raises(ValueError):
        IVFPQIndex(D, nlist=8, m=4).train(BASE[:100])


def test_ivfpq_recall_without_rerank(big):
    ids, _ = big.search(Q, K)
    assert recall(ids, GT) >= 0.55


def test_ivfpq_recall_with_rerank(big):
    ids, d = big.search(Q, K, rerank=4)
    assert recall(ids, GT) >= 0.90
    true = np.take_along_axis(dist_matrix(Q, BASE), ids, axis=1)
    assert np.allclose(d, true, rtol=1e-3, atol=1e-3)
    assert (np.diff(d, axis=1) >= -1e-6).all()


def test_ivfpq_full_probe_with_heavy_rerank_is_near_exact(big):
    ids, _ = big.search(Q, K, nprobe=64, rerank=30)
    assert recall(ids, GT) >= 0.99


def test_ivfpq_more_probes_cost_more(big):
    big.reset_stats()
    big.search(Q, K, nprobe=1)
    one = big.stats["distance_computations"]
    big.reset_stats()
    big.search(Q, K, nprobe=16)
    many = big.stats["distance_computations"]
    assert 0 < one < many
    assert many / len(Q) < 0.6 * N


def test_ivfpq_default_nprobe_used(big):
    assert np.array_equal(big.search(Q, K)[0], big.search(Q, K, nprobe=8)[0])


def test_ivfpq_output_shape(big):
    ids, d = big.search(Q[:3], K)
    assert ids.shape == (3, K) and d.shape == (3, K) and ids.dtype == np.int64
    assert all(len(set(r)) == K for r in ids.tolist())


def test_ivfpq_memory(big):
    mem = big.memory_bytes()
    assert set(mem) >= {"codes", "raw", "centroids"}
    assert mem["codes"] == N * 8
    assert mem["raw"] >= N * D * 4
    assert mem["codes"] * 12 <= N * D * 4
    assert mem["centroids"] > 0


def test_ivfpq_without_raw():
    idx = build(n=3000, keep_raw=False)
    assert idx.memory_bytes()["raw"] == 0
    with pytest.raises(ValueError):
        idx.search(Q[:1], 3, rerank=2)
    ids, _ = idx.search(Q, K)
    assert recall(ids, brute(Q, BASE[:3000], K)[0]) >= 0.5


def test_ivfpq_remove():
    idx = build(n=3000)
    gone = np.arange(0, 3000, 3)
    before = idx.memory_bytes()["codes"]
    assert idx.remove(gone) == 1000
    assert idx.remove(gone[:5]) == 0
    assert len(idx) == 2000 and 0 not in idx and 1 in idx
    assert idx.memory_bytes()["codes"] == before - 1000 * 8
    ids, _ = idx.search(Q, K, rerank=4)
    assert not np.isin(ids, gone).any()
    keep = np.setdiff1d(np.arange(3000), gone)
    assert recall(ids, keep[brute(Q, BASE[keep], K)[0]]) >= 0.90
    idx.add(BASE[:1], np.array([0]))
    assert 0 in idx


def test_ivfpq_duplicate_ids():
    idx = build(n=3000)
    with pytest.raises(ValueError):
        idx.add(BASE[:2], np.array([99999, 5]))
    assert 99999 not in idx


def test_ivfpq_allowed(big):
    allowed = set(range(0, N, 2))
    sub = np.array(sorted(allowed))
    ids, _ = big.search(Q, K, nprobe=16, rerank=4, allowed=allowed)
    assert ((ids % 2 == 0) | (ids == -1)).all()
    assert recall(ids, sub[brute(Q, BASE[sub], K)[0]]) >= 0.85


def test_ivfpq_padding_when_few_candidates(big):
    ids, d = big.search(Q[:2], 5, nprobe=64, allowed={1, 2})
    assert np.array_equal(np.sort(ids[:, :2], axis=1), [[1, 2], [1, 2]])
    assert (ids[:, 2:] == -1).all() and np.isinf(d[:, 2:]).all()


def test_ivfpq_cosine():
    idx = build("cosine", n=3000)
    ids, d = idx.search(Q, K, rerank=4)
    assert recall(ids, brute(Q, BASE[:3000], K, "cosine")[0]) >= 0.90
    true = np.take_along_axis(dist_matrix(Q, BASE[:3000], "cosine"), ids, axis=1)
    assert np.allclose(d, true, atol=1e-3)


def test_ivfpq_state_dict_roundtrip(tmp_path):
    idx = build(n=3000)
    idx.remove(np.arange(10))
    state = idx.state_dict()
    assert all(isinstance(v, np.ndarray) for v in state.values())
    np.savez(tmp_path / "i.npz", **state)
    with np.load(tmp_path / "i.npz", allow_pickle=False) as data:
        clone = IVFPQIndex.from_state_dict({k: data[k] for k in data.files})
    assert len(clone) == 2990
    for params in ({}, {"rerank": 4}, {"nprobe": 2}):
        a, da = idx.search(Q, K, **params)
        b, db = clone.search(Q, K, **params)
        assert np.array_equal(a, b) and np.allclose(da, db)
    clone.add(BASE[:3], np.arange(3, dtype=np.int64))
    assert len(clone) == 2993


def test_ivfpq_deterministic():
    a = build(n=2000).search(Q, K)[0]
    b = build(n=2000).search(Q, K)[0]
    assert np.array_equal(a, b)


# ---- through Collection ---------------------------------------------
def test_collection_with_ivfpq():
    col = Collection("p", D, index_type="ivfpq", index_params={"nlist": 32, "m": 8})
    ids = [f"v{i}" for i in range(2000)]
    col.add(ids, BASE[:2000], [{"g": i % 2} for i in range(2000)])
    gt = brute(Q, BASE[:2000], K)[0]
    before = np.array([[int(h.id[1:]) for h in row] for row in col.query(Q, k=K)])
    assert np.array_equal(before, gt), "queries before train() must be exact"
    col.train()
    assert col.count() == 2000
    after = np.array([[int(h.id[1:]) for h in row] for row in col.query(Q, k=K, nprobe=8, rerank=4)])
    assert recall(after, gt) >= 0.90
    col.add(["late"], Q[:1], [{"g": 0}])
    assert col.query(Q[0], k=1, nprobe=32, rerank=4)[0][0].id == "late"
    res = col.query(Q, k=5, filter={"g": 1}, nprobe=16, rerank=4)
    assert all(h.metadata["g"] == 1 for row in res for h in row)
    assert col.delete(ids=["late", "v0"]) == 2
    assert col.count() == 1999


def test_collection_ivfpq_train_with_sample():
    col = Collection("p2", D, index_type="ivfpq", index_params={"nlist": 16, "m": 4})
    col.train(BASE[:1500])
    col.add([f"v{i}" for i in range(500)], BASE[:500])
    got = np.array([[int(h.id[1:]) for h in row] for row in col.query(Q, k=5, nprobe=16, rerank=10)])
    assert recall(got, brute(Q, BASE[:500], 5)[0]) >= 0.95
