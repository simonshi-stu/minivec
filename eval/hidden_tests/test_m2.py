"""M2: filter expressions, in-memory Collection, Database."""
import numpy as np
import pytest

from _util import brute

from minivec.collection import Collection, Hit
from minivec.db import Database
from minivec.filter import compile_filter, validate_filter

RNG = np.random.default_rng(22)
X = RNG.standard_normal((300, 8)).astype(np.float32)
Q = RNG.standard_normal((5, 8)).astype(np.float32)
IDS = [f"doc-{i}" for i in range(300)]
METAS = [{"lang": ["zh", "en", "fr"][i % 3], "year": 2000 + i % 25, "score": i / 10.0,
          "tags": i % 7, "flag": i % 2 == 0} for i in range(300)]

DOC = {"lang": "zh", "year": 2021, "score": 3.5, "flag": True, "n": 1, "name": "abc"}

CASES = [
    ({"lang": "zh"}, True),
    ({"lang": "en"}, False),
    ({"missing": "x"}, False),
    ({"lang": "zh", "year": 2021}, True),
    ({"lang": "zh", "year": 2020}, False),
    ({"year": {"$eq": 2021}}, True),
    ({"year": {"$ne": 2021}}, False),
    ({"year": {"$ne": 1999}}, True),
    ({"year": {"$gt": 2020}}, True),
    ({"year": {"$gt": 2021}}, False),
    ({"year": {"$gte": 2021}}, True),
    ({"year": {"$lt": 2021}}, False),
    ({"year": {"$lte": 2021}}, True),
    ({"year": {"$gte": 2020, "$lt": 2025}}, True),
    ({"year": {"$gte": 2022, "$lt": 2025}}, False),
    ({"score": {"$gt": 3}}, True),
    ({"name": {"$gt": "abb"}}, True),
    ({"name": {"$lt": "abb"}}, False),
    ({"lang": {"$in": ["en", "zh"]}}, True),
    ({"lang": {"$in": ["en", "fr"]}}, False),
    ({"lang": {"$in": []}}, False),
    ({"lang": {"$nin": ["en", "fr"]}}, True),
    ({"lang": {"$nin": ["zh"]}}, False),
    ({"lang": {"$exists": True}}, True),
    ({"lang": {"$exists": False}}, False),
    ({"missing": {"$exists": False}}, True),
    ({"missing": {"$exists": True}}, False),
    # missing field semantics
    ({"missing": {"$eq": 1}}, False),
    ({"missing": {"$ne": 1}}, True),
    ({"missing": {"$nin": [1, 2]}}, True),
    ({"missing": {"$in": [1, 2]}}, False),
    ({"missing": {"$gt": 0}}, False),
    ({"missing": {"$lte": 0}}, False),
    # incomparable types never raise
    ({"lang": {"$gt": 5}}, False),
    ({"year": {"$lt": "abc"}}, False),
    ({"year": {"$gte": None}}, False),
    # bool is not int
    ({"flag": True}, True),
    ({"flag": 1}, False),
    ({"n": True}, False),
    ({"n": 1}, True),
    ({"flag": {"$in": [1]}}, False),
    # logic
    ({"$and": [{"lang": "zh"}, {"year": {"$gt": 2000}}]}, True),
    ({"$and": [{"lang": "zh"}, {"year": {"$gt": 2030}}]}, False),
    ({"$or": [{"lang": "en"}, {"year": 2021}]}, True),
    ({"$or": [{"lang": "en"}, {"year": 1}]}, False),
    ({"$not": {"lang": "en"}}, True),
    ({"$not": {"lang": "zh"}}, False),
    ({"$not": {"$or": [{"lang": "en"}, {"year": 2021}]}}, False),
    ({"$and": [{"$or": [{"lang": "en"}, {"lang": "zh"}]}, {"$not": {"year": {"$lt": 2021}}}]}, True),
    ({"lang": "zh", "$or": [{"year": 1}, {"score": {"$lt": 1}}]}, False),
    ({"lang": "zh", "$or": [{"year": 1}, {"score": {"$lt": 9}}]}, True),
]


@pytest.mark.parametrize("expr,expected", CASES)
def test_filter_semantics(expr, expected):
    validate_filter(expr)
    assert compile_filter(expr)(DOC) is expected


@pytest.mark.parametrize("expr", [None, {}])
def test_empty_filter_matches_everything(expr):
    pred = compile_filter(expr)
    assert pred({}) is True and pred(DOC) is True


@pytest.mark.parametrize("expr", [
    {"$xor": [{"a": 1}]},
    {"year": {"$regex": "x"}},
    {"year": {"$gt": 1, "$between": 2}},
    {"$and": {"a": 1}},
    {"$or": "nope"},
    {"$and": [{"year": {"$bogus": 1}}]},
    {"$not": {"year": {"$bogus": 1}}},
])
def test_validate_filter_rejects(expr):
    with pytest.raises(ValueError):
        validate_filter(expr)


def test_validate_error_names_the_key():
    with pytest.raises(ValueError) as info:
        validate_filter({"year": {"$regex": "x"}})
    assert "$regex" in str(info.value)


# ---- Collection ------------------------------------------------------
def make(metric="l2"):
    col = Collection("docs", 8, metric)
    col.add(IDS, X, METAS)
    return col


def expected(q, k, mask=None, metric="l2"):
    rows = np.arange(300) if mask is None else np.flatnonzero(mask)
    idx, d = brute(q, X[rows], k, metric)
    return [[IDS[rows[j]] for j in row] for row in idx], d


def test_count_and_info():
    col = make()
    assert col.count() == 300
    info = col.info()
    assert info["name"] == "docs" and info["dim"] == 8 and info["metric"] == "l2"
    assert info["index_type"] == "flat" and info["count"] == 300


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_query_matches_brute_force(metric):
    res = make(metric).query(Q, k=7)
    want_ids, want_d = expected(Q, 7, metric=metric)
    assert [[h.id for h in row] for row in res] == want_ids
    got_d = np.array([[h.distance for h in row] for row in res])
    assert np.allclose(got_d, want_d, rtol=1e-3, atol=1e-3)


def test_query_returns_hits_with_metadata():
    res = make().query(Q[0], k=3)
    assert len(res) == 1 and len(res[0]) == 3
    hit = res[0][0]
    assert isinstance(hit, Hit)
    assert hit.metadata == METAS[IDS.index(hit.id)]
    assert hit.vector is None
    assert isinstance(hit.distance, float)


def test_query_single_vector_equals_batch_row():
    col = make()
    assert [h.id for h in col.query(Q[2], k=4)[0]] == [h.id for h in col.query(Q, k=4)[2]]


def test_query_default_k_is_10():
    assert len(make().query(Q[0])[0]) == 10


def test_query_include_vectors():
    hit = make().query(Q[0], k=1, include_vectors=True)[0][0]
    assert np.allclose(hit.vector, X[IDS.index(hit.id)])


def test_query_fewer_than_k_gives_short_list():
    col = Collection("small", 8)
    col.add(IDS[:3], X[:3])
    res = col.query(Q[:2], k=10)
    assert [len(r) for r in res] == [3, 3]
    assert all(isinstance(h, Hit) for r in res for h in r)


def test_query_empty_collection():
    assert Collection("e", 8).query(Q[:2], k=3) == [[], []]


def test_query_wrong_dim():
    with pytest.raises(ValueError):
        make().query(np.zeros(5, dtype=np.float32), k=3)


@pytest.mark.parametrize("flt,mask_fn", [
    ({"lang": "zh"}, lambda m: m["lang"] == "zh"),
    ({"year": {"$gte": 2010, "$lt": 2015}}, lambda m: 2010 <= m["year"] < 2015),
    ({"$or": [{"lang": "fr"}, {"tags": {"$in": [0, 1]}}]}, lambda m: m["lang"] == "fr" or m["tags"] in (0, 1)),
    ({"flag": True, "score": {"$gt": 12.5}}, lambda m: m["flag"] and m["score"] > 12.5),
    ({"$not": {"lang": "en"}}, lambda m: m["lang"] != "en"),
])
def test_filtered_query_equals_filter_then_brute(flt, mask_fn):
    mask = np.array([mask_fn(m) for m in METAS])
    res = make().query(Q, k=6, filter=flt)
    assert [[h.id for h in row] for row in res] == expected(Q, 6, mask)[0]
    assert make().count(flt) == int(mask.sum())


def test_filter_matching_nothing():
    col = make()
    assert col.query(Q[:2], k=5, filter={"lang": "de"}) == [[], []]
    assert col.count({"lang": "de"}) == 0


def test_filter_fewer_matches_than_k():
    res = make().query(Q[0], k=50, filter={"year": 2003, "lang": "zh"})
    want = [i for i, m in enumerate(METAS) if m["year"] == 2003 and m["lang"] == "zh"]
    assert len(res[0]) == len(want) > 0
    assert {h.id for h in res[0]} == {IDS[i] for i in want}


def test_query_invalid_filter():
    with pytest.raises(ValueError):
        make().query(Q[0], k=3, filter={"year": {"$regex": 1}})


def test_records_without_metadata():
    col = Collection("m", 8)
    col.add(["a", "b"], X[:2])
    col.add(["c"], X[2:3], [{"k": 1}])
    assert col.get(["a"])[0].metadata is None
    assert col.count({"k": 1}) == 1
    assert col.count({"k": {"$exists": False}}) == 2
    assert [h.id for h in col.query(X[2], k=3, filter={"k": 1})[0]] == ["c"]


def test_add_duplicate_is_atomic():
    col = make()
    with pytest.raises(ValueError):
        col.add(["new-1", "doc-5", "new-2"], X[:3])
    assert col.count() == 300
    assert col.get(["new-1", "new-2"]) == [None, None]


def test_add_duplicate_within_batch():
    col = Collection("d", 8)
    with pytest.raises(ValueError):
        col.add(["a", "a"], X[:2])
    assert col.count() == 0


def test_add_wrong_dim_and_length():
    col = Collection("d", 8)
    with pytest.raises(ValueError):
        col.add(["a"], np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        col.add(["a", "b"], X[:3])
    with pytest.raises(ValueError):
        col.add(["a", "b"], X[:2], [{"x": 1}])
    assert col.count() == 0


def test_get():
    col = make()
    got = col.get(["doc-3", "nope", "doc-299"], include_vectors=True)
    assert got[1] is None
    assert got[0].id == "doc-3" and got[0].metadata == METAS[3] and got[0].distance == 0.0
    assert np.allclose(got[0].vector, X[3]) and np.allclose(got[2].vector, X[299])
    assert col.get(["doc-3"])[0].vector is None


def test_upsert_replaces_and_inserts():
    col = make()
    col.upsert(["doc-0", "brand-new"], Q[:2], [{"lang": "xx"}, {"lang": "yy"}])
    assert col.count() == 301
    assert col.get(["doc-0"])[0].metadata == {"lang": "xx"}
    assert np.allclose(col.get(["doc-0"], include_vectors=True)[0].vector, Q[0])
    top = col.query(Q[0], k=1)[0][0]
    assert top.id == "doc-0" and top.distance < 1e-5
    assert col.query(Q[1], k=1)[0][0].id == "brand-new"
    assert col.count({"lang": "xx"}) == 1


def test_upsert_old_vector_is_gone():
    col = Collection("u", 8)
    col.add(["a", "b"], X[:2])
    col.upsert(["a"], X[50:51])
    res = col.query(X[0], k=2)[0]
    assert [h.id for h in res].count("a") == 1
    assert res[0].distance > 1e-3 or res[0].id == "b"


def test_delete_by_ids():
    col = make()
    assert col.delete(ids=["doc-1", "doc-2", "ghost"]) == 2
    assert col.count() == 298
    assert col.get(["doc-1"]) == [None]
    ids = {h.id for row in col.query(X[1:3], k=5) for h in row}
    assert "doc-1" not in ids and "doc-2" not in ids


def test_delete_by_filter():
    col = make()
    n = sum(m["lang"] == "en" for m in METAS)
    assert col.delete(filter={"lang": "en"}) == n
    assert col.count() == 300 - n and col.count({"lang": "en"}) == 0
    mask = np.array([m["lang"] != "en" for m in METAS])
    assert [[h.id for h in row] for row in col.query(Q, k=5)] == expected(Q, 5, mask)[0]


def test_delete_requires_exactly_one_argument():
    col = make()
    with pytest.raises(ValueError):
        col.delete()
    with pytest.raises(ValueError):
        col.delete(ids=["doc-1"], filter={"lang": "zh"})
    assert col.count() == 300


def test_readd_after_delete():
    col = make()
    col.delete(ids=["doc-7"])
    col.add(["doc-7"], Q[:1], [{"again": True}])
    assert col.query(Q[0], k=1)[0][0].id == "doc-7"
    assert col.get(["doc-7"])[0].metadata == {"again": True}


def test_metadata_is_isolated_from_caller():
    col = Collection("iso", 8)
    meta = {"k": 1}
    col.add(["a"], X[:1], [meta])
    meta["k"] = 2
    assert col.get(["a"])[0].metadata == {"k": 1}


def test_many_small_writes_stay_consistent():
    col = Collection("w", 8)
    alive = {}
    for i in range(120):
        col.upsert([f"k{i % 40}"], X[i: i + 1], [{"v": i}])
        alive[f"k{i % 40}"] = i
        if i % 9 == 0:
            col.delete(ids=[f"k{(i + 3) % 40}"])
            alive.pop(f"k{(i + 3) % 40}", None)
    assert col.count() == len(alive)
    rows = np.array(sorted(alive.values()))
    names = {v: k for k, v in alive.items()}
    idx, _ = brute(Q, X[rows], 5)
    assert [[h.id for h in row] for row in col.query(Q, k=5)] == [[names[rows[j]] for j in r] for r in idx]


# ---- Database --------------------------------------------------------
def test_database_basic():
    db = Database()
    a = db.create_collection("beta", 8)
    db.create_collection("alpha", 4, metric="cosine")
    assert db.list_collections() == ["alpha", "beta"]
    assert db.get_collection("beta") is a
    assert db.get_collection("alpha").info()["metric"] == "cosine"
    db.drop_collection("beta")
    assert db.list_collections() == ["alpha"]
    with pytest.raises(KeyError):
        db.get_collection("beta")
    db.close()


@pytest.mark.parametrize("name", ["", "a b", "x" * 65, "a/b", pytest.param("名字", id="non-ascii"), "a.b"])
def test_database_invalid_names(name):
    with pytest.raises(ValueError):
        Database().create_collection(name, 4)


@pytest.mark.parametrize("name", ["a", "A_b-9", "x" * 64])
def test_database_valid_names(name):
    assert Database().create_collection(name, 4).info()["name"] == name


def test_database_duplicate_and_exist_ok():
    db = Database()
    first = db.create_collection("c", 4)
    with pytest.raises(ValueError):
        db.create_collection("c", 4)
    assert db.create_collection("c", 4, exist_ok=True) is first


def test_database_missing():
    db = Database()
    with pytest.raises(KeyError):
        db.get_collection("nope")
    with pytest.raises(KeyError):
        db.drop_collection("nope")


def test_database_bad_index_type():
    with pytest.raises(ValueError):
        Database().create_collection("c", 4, index_type="btree")


def test_database_context_manager():
    with Database() as db:
        db.create_collection("c", 8).add(IDS[:5], X[:5])
        assert db.get_collection("c").count() == 5
