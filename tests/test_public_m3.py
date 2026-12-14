"""Public sample tests for M3."""
import numpy as np

from minivec.index.hnsw import HNSWIndex


def data(n, d=16, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


def test_hnsw_finds_itself():
    X = data(500)
    idx = HNSWIndex(16, M=8, ef_construction=50, seed=0)
    idx.add(X, np.arange(500, dtype=np.int64))
    ids, d = idx.search(X[:20], 1, ef=50)
    assert ids[:, 0].tolist() == list(range(20))
    assert idx.stats["distance_computations"] > 0


def test_hnsw_delete_and_filter():
    X = data(300)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(300, dtype=np.int64))
    assert idx.remove(np.array([0, 1])) == 2 and len(idx) == 298
    ids, _ = idx.search(X[:2], 3, ef=50)
    assert not np.isin(ids, [0, 1]).any()
    ids, _ = idx.search(X[:2], 3, ef=50, allowed={10, 11})
    assert ids[0].tolist()[2] == -1 and set(ids[0].tolist()[:2]) == {10, 11}


def test_hnsw_state_dict():
    X = data(200)
    idx = HNSWIndex(16, seed=0)
    idx.add(X, np.arange(200, dtype=np.int64))
    clone = HNSWIndex.from_state_dict(idx.state_dict())
    assert np.array_equal(idx.search(X[:5], 4)[0], clone.search(X[:5], 4)[0])
