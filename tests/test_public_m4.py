"""Public sample tests for M4."""
import numpy as np
import pytest

from minivec.index.ivfpq import IVFPQIndex
from minivec.index.kmeans import kmeans
from minivec.index.pq import ProductQuantizer


def data(n, d=16, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


def test_kmeans_basic():
    C, labels = kmeans(data(400), 8, seed=0)
    assert C.shape == (8, 16) and len(np.unique(labels)) == 8


def test_pq_roundtrip_shapes():
    pq = ProductQuantizer(16, 4)
    pq.train(data(600), seed=0)
    codes = pq.encode(data(10, seed=1))
    assert codes.shape == (10, 4) and codes.dtype == np.uint8
    assert pq.adc_table(np.zeros(16, dtype=np.float32)).shape == (4, 256)


def test_ivfpq_requires_training_and_searches():
    X = data(1000)
    idx = IVFPQIndex(16, nlist=8, m=4)
    with pytest.raises(RuntimeError):
        idx.add(X, np.arange(1000))
    idx.train(X)
    idx.add(X, np.arange(1000, dtype=np.int64))
    ids, _ = idx.search(X[:10], 1, nprobe=8, rerank=10)
    assert ids[:, 0].tolist() == list(range(10))
    assert set(idx.memory_bytes()) >= {"codes", "raw", "centroids"}
