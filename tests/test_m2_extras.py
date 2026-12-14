"""Extra tests for milestone M2 (filters, collections, database)."""

import copy
import json

import numpy as np
import pytest

from minivec.collection import Collection, Hit
from minivec.db import Database
from minivec.filter import _compare, _compile_field, compile_filter, validate_filter


# ----------------------------------------------------------------------
# filter
# ----------------------------------------------------------------------
DOCS = [
    {"lang": "zh", "year": 2021, "tag": ["a", "b"], "flag": True, "score": 0.5},
    {"lang": "en", "year": 2019, "tag": ["c"], "flag": False, "score": 1},
    {"lang": "zh", "year": 2025},
    {"lang": "fr", "year": "2021", "flag": 1},
    {"year": None, "score": None},
    {},
]


def _match(expr):
    pred = compile_filter(expr)
    return [i for i, d in enumerate(DOCS) if pred(d)]


def test_eq_and_missing():
    assert _match({"lang": "zh"}) == [0, 2]
    assert _match({"missing": 1}) == []
    assert _match({"year": 2021}) == [0]


def test_ne_matches_missing():
    # docs where year != 2021, including docs without the field
    assert _match({"year": {"$ne": 2021}}) == [1, 2, 3, 4, 5]


def test_bool_is_not_int():
    assert _match({"flag": True}) == [0]
    assert _match({"flag": 1}) == [3]
    assert _match({"flag": False}) == [1]
    assert _match({"flag": 0}) == []


def test_range_operators():
    assert _match({"year": {"$gte": 2020}}) == [0, 2]
    assert _match({"year": {"$gt": 2019, "$lt": 2025}}) == [0]
    assert _match({"year": {"$lte": 2019}}) == [1]
    # string vs number is never comparable
    assert _match({"year": {"$lt": 3000}}) == [0, 1, 2]
    assert _match({"year": {"$gt": "2000"}}) == [3]


def test_in_nin():
    assert _match({"lang": {"$in": ["zh", "fr"]}}) == [0, 2, 3]
    assert _match({"lang": {"$nin": ["zh", "fr"]}}) == [1, 4, 5]
    assert _match({"year": {"$in": [2021, 2019]}}) == [0, 1]
    # True must not match 1 inside $in
    assert _match({"flag": {"$in": [1]}}) == [3]


def test_exists():
    assert _match({"lang": {"$exists": True}}) == [0, 1, 2, 3]
    assert _match({"lang": {"$exists": False}}) == [4, 5]
    assert _match({"year": {"$exists": False}}) == [5]


def test_logical_operators():
    assert _match({"$or": [{"lang": "en"}, {"year": 2025}]}) == [1, 2]
    assert _match({"$and": [{"lang": "zh"}, {"year": {"$gte": 2025}}]}) == [2]
    assert _match({"$not": {"lang": "zh"}}) == [1, 3, 4, 5]
    assert _match({"$and": [{"$not": {"lang": "zh"}}, {"flag": False}]}) == [1]
    assert _match({"$and": []}) == list(range(len(DOCS)))
    assert _match({"$or": []}) == []
    assert _match(
        {"$or": [{"$and": [{"lang": "zh"}, {"year": 2021}]}, {"lang": "fr"}]}
    ) == [0, 3]


def test_compile_filter_trivial():
    for expr in (None, {}):
        pred = compile_filter(expr)
        assert all(pred(d) is True for d in DOCS)
    assert compile_filter(None)({}) is True


def test_multi_field_is_and():
    assert _match({"lang": "zh", "year": 2025}) == [2]
    assert _match({"lang": "zh", "flag": True}) == [0]


def test_validate_filter_errors():
    bad = [
        {"year": {"$regex": "x"}},
        {"$where": "x"},
        {"$and": "not-a-list"},
        {"$and": [1]},
        {"$not": [1]},
        {"a": {"$in": "abc"}},
        {"a": {"$exists": 1}},
        {"a": {"$gt": 1, "b": 2}},
        [1, 2],
    ]
    for expr in bad:
        with pytest.raises(ValueError):
            validate_filter(expr)
    with pytest.raises(ValueError, match=r"\$regex"):
        validate_filter({"year": {"$regex": "x"}})
    with pytest.raises(ValueError, match="'b'"):
        validate_filter({"a": {"$gt": 1, "b": 2}})
    # a dict condition without any "$" key is a literal equality match
    validate_filter({"a": {"b": 1}})


def test_validate_filter_ok():
    validate_filter(None)
    validate_filter({})
    validate_filter({"a": {"$gte": 1, "$lt": 2}})
    validate_filter({"$or": [{"a": 1}, {"$not": {"b": {"$in": [1]}}}]})


def test_compare_and_compile_field():
    assert _compare("$eq", 1, 1) is True
    assert _compare("$gt", 2, 1) is True
    assert _compare("$gt", "a", 1) is False
    assert _compare("$in", 2, [1, 2]) is True
    assert _compare("$exists", None, True) is True
    with pytest.raises(ValueError):
        _compare("$bogus", 1, 1)
    pred = _compile_field("k", {"$gte": 2})
    assert pred({"k": 3}) is True
    assert pred({"k": 1}) is False
    assert pred({}) is False
    assert _compile_field("k", 5)({"k": 5}) is True


def test_filter_does_not_raise_on_weird_docs():
    pred = compile_filter({"a": {"$gt": 1}})
    assert pred({"a": None}) is False
    assert pred({"a": [1, 2]}) is False
    assert pred({"a": {"b": 1}}) is False
    assert pred({}) is False


# ----------------------------------------------------------------------
# collection
# ----------------------------------------------------------------------
def _vecs(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, dim)).astype(np.float32)


def test_add_and_get():
    col = Collection("c", 3)
    v = _vecs(2, 3)
    col.add(["a", "b"], v, [{"k": 1}, None])
    hits = col.get(["a", "b", "zz"])
    assert hits[0] == Hit("a", 0.0, {"k": 1}, None)
    assert hits[1].metadata is None
    assert hits[2] is None
    with_v = col.get(["a"], include_vectors=True)
    assert np.array_equal(with_v[0].vector, v[0])
    with_v[0].vector[:] = 0
    assert np.array_equal(col.get(["a"], include_vectors=True)[0].vector, v[0])


def test_metadata_is_deep_copied():
    col = Collection("c", 2)
    meta = {"nested": {"x": 1}, "tags": ["a"]}
    col.add(["a"], np.zeros((1, 2), dtype=np.float32), [meta])
    meta["nested"]["x"] = 99
    meta["tags"].append("b")
    got = col.get(["a"])[0].metadata
    assert got == {"nested": {"x": 1}, "tags": ["a"]}
    got["nested"]["x"] = 5
    assert col.get(["a"])[0].metadata["nested"]["x"] == 1


def test_metadata_must_be_json():
    col = Collection("c", 2)
    v = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        col.add(["a"], v, [{"bad": object()}])
    with pytest.raises(ValueError):
        col.add(["a"], v, [{"bad": {1, 2}}])
    with pytest.raises(ValueError):
        col.add(["a"], v, ["not-a-dict"])
    assert col.count() == 0


def test_add_atomicity():
    col = Collection("c", 2)
    v = np.zeros((3, 2), dtype=np.float32)
    col.add(["a"], v[:1])
    with pytest.raises(ValueError):
        col.add(["b", "a", "c"], v)
    assert col.count() == 1 and col.get(["b"])[0] is None
    with pytest.raises(ValueError):
        col.add(["b", "b"], v[:2])
    assert col.count() == 1


def test_add_shape_errors():
    col = Collection("c", 3)
    with pytest.raises(ValueError):
        col.add(["a"], np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        col.add(["a", "b"], np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        col.add("ab", np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        col.add([1], np.zeros((1, 3), dtype=np.float32))
    col.add(["a"], np.zeros(3, dtype=np.float32))
    assert col.count() == 1


def test_empty_add():
    col = Collection("c", 2)
    col.add([], np.zeros((0, 2), dtype=np.float32))
    assert col.count() == 0


def test_upsert():
    col = Collection("c", 2)
    col.add(["a", "b"], np.array([[0, 0], [10, 10]], dtype=np.float32), [{"k": 1}, None])
    col.upsert(
        ["b", "c"],
        np.array([[1, 1], [2, 2]], dtype=np.float32),
        [{"k": 9}, {"k": 3}],
    )
    assert col.count() == 3
    assert col.get(["b"])[0].metadata == {"k": 9}
    assert np.allclose(col.get(["b"], include_vectors=True)[0].vector, [1, 1])
    res = col.query(np.array([[1, 1]], dtype=np.float32), k=1)
    assert res[0][0].id == "b"
    assert res[0][0].metadata == {"k": 9}


def test_delete_by_ids_and_filter():
    col = Collection("c", 2)
    v = np.arange(6, dtype=np.float32).reshape(3, 2)
    col.add(["a", "b", "c"], v, [{"g": 1}, {"g": 2}, {"g": 1}])
    assert col.delete(ids=["a", "zz", "a"]) == 1
    assert col.count() == 2
    assert col.delete(filter={"g": 1}) == 1
    assert col.count() == 1
    assert col.delete(filter={"g": 2}) == 1
    assert col.count() == 0
    assert col.get(["b"])[0] is None
    assert col.query(v[:1], k=5)[0] == []
    with pytest.raises(ValueError):
        col.delete()
    with pytest.raises(ValueError):
        col.delete(ids=["c"], filter={"g": 1})
    # a deleted id can be added again as a brand new record
    col.add(["b"], v[:1], [{"g": 7}])
    assert col.count() == 1
    assert col.get(["b"])[0].metadata == {"g": 7}
    assert col.query(v[:1], k=5)[0][0].id == "b"


def test_query_filter_matches_bruteforce():
    rng = np.random.default_rng(7)
    n, dim = 120, 8
    v = rng.normal(size=(n, dim)).astype(np.float32)
    ids = [f"id{i}" for i in range(n)]
    metas = [{"g": int(i % 3), "even": (i % 2 == 0)} for i in range(n)]
    col = Collection("c", dim)
    col.add(ids, v, metas)
    q = rng.normal(size=(4, dim)).astype(np.float32)
    expr = {"g": {"$in": [0, 1]}, "even": True}
    got = col.query(q, k=7, filter=expr)
    keep = [i for i in range(n) if metas[i]["g"] in (0, 1) and metas[i]["even"]]
    for row in range(4):
        d = ((v[keep] - q[row]) ** 2).sum(axis=1)
        order = np.lexsort((np.arange(len(keep)), d))[:7]
        expected = [ids[keep[j]] for j in order]
        assert [h.id for h in got[row]] == expected
        assert np.allclose([h.distance for h in got[row]], d[order])


def test_query_short_results_and_shapes():
    col = Collection("c", 2)
    col.add(["a", "b"], np.array([[0, 0], [3, 3]], dtype=np.float32))
    res = col.query(np.array([0, 0], dtype=np.float32), k=10)
    assert len(res) == 1 and len(res[0]) == 2
    assert [h.id for h in res[0]] == ["a", "b"]
    res2 = col.query(np.array([[0, 0], [3, 3]], dtype=np.float32), k=1)
    assert len(res2) == 2 and [h.id for h in res2[1]] == ["b"]
    # no matching filter -> empty lists
    assert col.query(np.zeros(2, dtype=np.float32), k=3, filter={"g": 1}) == [[]]
    assert col.query(np.zeros((0, 2), dtype=np.float32), k=3) == []
    assert [len(h) for h in col.query(np.zeros((2, 2), dtype=np.float32), k=0)] == [0, 0]
    with pytest.raises(ValueError):
        col.query(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        col.query(np.zeros(2, dtype=np.float32), k=-1)


def test_query_include_vectors_and_extra_params():
    col = Collection("c", 2)
    v = np.array([[1, 0], [0, 1]], dtype=np.float32)
    col.add(["a", "b"], v)
    res = col.query(np.array([1, 0], dtype=np.float32), k=2, include_vectors=True, ef=10)
    assert np.allclose(res[0][0].vector, [1, 0])
    assert res[0][1].vector is not None


def test_count_and_info():
    col = Collection("c", 2, metric="cosine")
    col.add(["a", "b"], np.array([[1, 0], [0, 1]], dtype=np.float32), [{"g": 1}, {"g": 2}])
    assert col.count() == 2
    assert col.count(filter={"g": 1}) == 1
    assert col.count(filter={}) == 2
    info = col.info()
    assert info == {
        "name": "c",
        "dim": 2,
        "metric": "cosine",
        "index_type": "flat",
        "index_params": {},
        "count": 2,
    }
    # info returns a copy
    info["index_params"]["x"] = 1
    assert col.info()["index_params"] == {}


def test_constructor_validation():
    with pytest.raises(ValueError):
        Collection("bad name", 2)
    with pytest.raises(ValueError):
        Collection("a" * 65, 2)
    with pytest.raises(ValueError):
        Collection("ok", 0)
    with pytest.raises(ValueError):
        Collection("ok", 2, metric="hamming")
    with pytest.raises(ValueError):
        Collection("ok", 2, index_type="nope")
    with pytest.raises(ValueError):
        Collection("ok", 2, index_params={"unexpected": 1})
    Collection("A-z_0", 2)


def test_train_is_noop_for_flat_and_flush_in_memory():
    col = Collection("c", 2)
    col.add(["a"], np.zeros((1, 2), dtype=np.float32))
    col.train()
    col.flush()
    col.close()
    assert col.count() == 1


def test_cosine_metric_query():
    col = Collection("c", 2, metric="cosine")
    col.add(["a", "b"], np.array([[1, 0], [0, 1]], dtype=np.float32))
    res = col.query(np.array([0.9, 0.1], dtype=np.float32), k=2)
    assert [h.id for h in res[0]] == ["a", "b"]
    assert res[0][0].distance < res[0][1].distance


# ----------------------------------------------------------------------
# database
# ----------------------------------------------------------------------
def test_database_basic():
    db = Database()
    c = db.create_collection("x", 4)
    assert db.list_collections() == ["x"]
    assert db.get_collection("x") is c
    assert db.create_collection("x", 4, exist_ok=True) is c
    with pytest.raises(ValueError):
        db.create_collection("x", 4)
    db.create_collection("a", 2)
    assert db.list_collections() == ["a", "x"]
    with pytest.raises(ValueError):
        db.create_collection("bad name!", 2)
    db.drop_collection("a")
    assert db.list_collections() == ["x"]
    with pytest.raises(KeyError):
        db.get_collection("a")
    with pytest.raises(KeyError):
        db.drop_collection("a")
    with db:
        pass


def test_database_in_memory_uses_no_files(tmp_path):
    db = Database()
    col = db.create_collection("mem", 2)
    col.add(["a"], np.zeros((1, 2), dtype=np.float32))
    assert list(tmp_path.iterdir()) == []
    assert col.path is None


def test_database_with_path_creates_dir(tmp_path):
    root = tmp_path / "dbs"
    db = Database(root)
    assert root.is_dir()
    assert db.list_collections() == []
    col = db.create_collection("c1", 2)
    assert col.path == root / "c1"
    # reopening an empty database works
    assert Database(root).list_collections() == []


def test_get_ordering_after_upsert_keeps_ids():
    col = Collection("c", 2)
    col.add(["a"], np.array([[5, 5]], dtype=np.float32))
    col.upsert(["a"], np.array([[0, 0]], dtype=np.float32))
    assert col.get(["a"])[0].distance == 0.0
    assert col.count() == 1
    json.dumps(col.info())
