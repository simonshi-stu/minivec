"""Public sample tests for M1. The hidden acceptance tests are stricter and far more numerous."""
import numpy as np
import pytest

from minivec.distance import get_metric, l2_squared, normalize, pairwise
from minivec.index.flat import FlatIndex
from minivec.topk import top_k


def test_l2_squared():
    X = np.array([[0, 0], [3, 4]], dtype=np.float32)
    assert np.allclose(l2_squared(np.zeros(2, dtype=np.float32), X), [0, 25])


def test_normalize_zero_vector():
    assert not np.isnan(normalize(np.zeros((1, 3), dtype=np.float32))).any()


def test_pairwise_shape():
    assert pairwise(np.ones((2, 3), dtype=np.float32), np.ones((5, 3), dtype=np.float32), "ip").shape == (2, 5)


def test_unknown_metric():
    with pytest.raises(ValueError):
        get_metric("nope")


def test_top_k_ties():
    idx, val = top_k(np.array([1.0, 0.0, 0.0, 2.0], dtype=np.float32), 2)
    assert idx.tolist() == [1, 2] and val.tolist() == [0.0, 0.0]


def test_flat_search_and_padding():
    idx = FlatIndex(2)
    idx.add(np.array([[0, 0], [1, 1], [5, 5]], dtype=np.float32), np.array([10, 11, 12]))
    ids, d = idx.search(np.array([[0.9, 0.9]], dtype=np.float32), 5)
    assert ids[0].tolist() == [11, 10, 12, -1, -1]
    assert np.isinf(d[0, 3:]).all()
    assert idx.remove(np.array([11, 99])) == 1 and len(idx) == 2
