"""Public sample tests for M2."""
import numpy as np
import pytest

from minivec.collection import Collection
from minivec.db import Database
from minivec.filter import compile_filter, validate_filter


def test_filter_basic():
    pred = compile_filter({"lang": "zh", "year": {"$gte": 2020}})
    assert pred({"lang": "zh", "year": 2021}) is True
    assert pred({"lang": "zh"}) is False


def test_filter_unknown_operator():
    with pytest.raises(ValueError):
        validate_filter({"year": {"$regex": "x"}})


def test_collection_roundtrip():
    col = Collection("c", 2)
    col.add(["a", "b", "c"], np.array([[0, 0], [1, 1], [5, 5]], dtype=np.float32), [{"k": 1}, {"k": 2}, None])
    res = col.query(np.array([0.9, 0.9], dtype=np.float32), k=2)
    assert [h.id for h in res[0]] == ["b", "a"]
    assert [h.id for h in col.query(np.zeros(2, dtype=np.float32), k=5, filter={"k": 2})[0]] == ["b"]
    assert col.delete(ids=["a"]) == 1 and col.count() == 2
    with pytest.raises(ValueError):
        col.add(["b"], np.zeros((1, 2), dtype=np.float32))


def test_database():
    db = Database()
    db.create_collection("x", 4)
    assert db.list_collections() == ["x"]
    with pytest.raises(KeyError):
        db.get_collection("y")
