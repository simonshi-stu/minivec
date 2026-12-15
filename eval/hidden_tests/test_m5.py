"""M5: WAL, snapshots, durable collections, RWLock, HTTP server, CLI."""
import os
import shutil
import struct
import threading
import time
import zlib

import numpy as np
import pytest

from _util import brute, clustered

from minivec.collection import Collection
from minivec.db import Database
from minivec.storage.snapshot import load_snapshot, save_snapshot
from minivec.storage.wal import WriteAheadLog

D = 8
RNG = np.random.default_rng(55)
X = RNG.standard_normal((400, D)).astype(np.float32)
Q = RNG.standard_normal((6, D)).astype(np.float32)


# ---- WAL -------------------------------------------------------------
def sample_ops():
    return [
        {"op": "add", "ids": ["a", "b"], "vectors": X[:2].copy(), "metadatas": [{"k": 1, "t": "中文"}, None]},
        {"op": "upsert", "ids": ["a"], "vectors": X[2:3].copy(), "metadatas": [{"nested": {"x": [1, 2.5, "s"]}}]},
        {"op": "delete", "ids": ["b"]},
    ]


def same_op(a, b):
    assert set(a) == set(b)
    for key in a:
        if isinstance(a[key], np.ndarray):
            got = np.asarray(b[key])
            assert got.dtype == np.float32 and np.array_equal(a[key], got)
        else:
            assert a[key] == b[key]


def test_wal_append_and_replay(tmp_path):
    wal = WriteAheadLog(tmp_path / "wal.log")
    ops = sample_ops()
    assert [wal.append(op) for op in ops] == [1, 2, 3]
    assert wal.last_seq == 3
    got = list(wal.replay())
    assert [s for s, _ in got] == [1, 2, 3]
    for (_, g), want in zip(got, ops):
        same_op(want, g)
    assert [s for s, _ in wal.replay(after_seq=2)] == [3]
    assert list(wal.replay(after_seq=3)) == []
    wal.close()


def test_wal_record_format(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append(sample_ops()[0])
    wal.close()
    data = path.read_bytes()
    length, crc = struct.unpack_from("<II", data, 0)
    assert len(data) == 8 + length
    assert zlib.crc32(data[8:]) == crc


def test_wal_reopen_continues_sequence(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    for op in sample_ops():
        wal.append(op)
    wal.close()
    wal = WriteAheadLog(path)
    assert wal.last_seq == 3
    assert wal.append({"op": "delete", "ids": ["a"]}) == 4
    assert [s for s, _ in wal.replay()] == [1, 2, 3, 4]
    wal.close()


def test_wal_truncated_at_every_byte(tmp_path):
    src = tmp_path / "src.log"
    wal = WriteAheadLog(src)
    ops = sample_ops()
    ends = []
    for op in ops:
        wal.append(op)
        ends.append(src.stat().st_size)
    wal.close()
    data = src.read_bytes()
    for cut in range(len(data) + 1):
        path = tmp_path / "cut.log"
        path.write_bytes(data[:cut])
        w = WriteAheadLog(path)
        complete = sum(1 for e in ends if e <= cut)
        got = list(w.replay())
        assert [s for s, _ in got] == list(range(1, complete + 1)), f"cut at {cut}"
        assert w.last_seq == complete
        assert w.append({"op": "delete", "ids": ["z"]}) == complete + 1
        assert [s for s, _ in w.replay()] == list(range(1, complete + 2))
        w.close()
        assert path.stat().st_size > (ends[complete - 1] if complete else 0)


def test_wal_corrupt_byte_drops_record_and_tail(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    ends = []
    for op in sample_ops():
        wal.append(op)
        ends.append(path.stat().st_size)
    wal.close()
    data = bytearray(path.read_bytes())
    data[ends[0] + 12] ^= 0xFF
    path.write_bytes(bytes(data))
    wal = WriteAheadLog(path)
    assert [s for s, _ in wal.replay()] == [1]
    wal.close()
    assert path.stat().st_size == ends[0]


def test_wal_truncate_corrupt_tail_returns_dropped_bytes(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append(sample_ops()[0])
    assert wal.truncate_corrupt_tail() == 0
    wal.close()
    with open(path, "ab") as fh:
        fh.write(b"\x10\x00\x00\x00garbage")
    size = path.stat().st_size
    wal = WriteAheadLog(path)
    assert path.stat().st_size == size - 11
    assert [s for s, _ in wal.replay()] == [1]
    wal.close()


def test_wal_reset_keeps_sequence(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    for op in sample_ops():
        wal.append(op)
    wal.reset()
    assert path.stat().st_size == 0
    assert list(wal.replay()) == []
    assert wal.last_seq == 3
    assert wal.append({"op": "delete", "ids": ["a"]}) == 4
    assert [s for s, _ in wal.replay()] == [4]
    wal.close()


def test_wal_large_batch(tmp_path):
    wal = WriteAheadLog(tmp_path / "wal.log", sync=False)
    big = clustered(2000, 64, seed=1)
    wal.append({"op": "add", "ids": [str(i) for i in range(2000)], "vectors": big, "metadatas": [None] * 2000})
    (_, op), = list(wal.replay())
    assert np.array_equal(np.asarray(op["vectors"]), big) and len(op["ids"]) == 2000
    wal.close()


# ---- snapshots -------------------------------------------------------
def snap(i):
    arrays = {"a": np.full((5, 3), i, dtype=np.float32), "ids": np.arange(i, i + 4, dtype=np.int64),
              "name": np.array(f"snap{i}")}
    return arrays, {"wal_seq": i, "tag": f"v{i}", "list": [i, None, {"k": "v"}]}


def check_snap(loaded, i):
    arrays, meta = loaded
    want_arrays, want_meta = snap(i)
    assert meta == want_meta
    for key, value in want_arrays.items():
        assert np.array_equal(arrays[key], value)
        assert arrays[key].dtype == value.dtype or key == "name"
    assert str(arrays["name"]) == f"snap{i}"


def test_snapshot_missing(tmp_path):
    assert load_snapshot(tmp_path) is None


def test_snapshot_roundtrip_and_overwrite(tmp_path):
    save_snapshot(tmp_path, *snap(1))
    check_snap(load_snapshot(tmp_path), 1)
    save_snapshot(tmp_path, *snap(2))
    check_snap(load_snapshot(tmp_path), 2)


def test_snapshot_ignores_stray_temp_files(tmp_path):
    save_snapshot(tmp_path, *snap(1))
    for name in ("snapshot.npz.tmp", "snapshot.json.tmp", "tmp_garbage"):
        (tmp_path / name).write_bytes(b"\x00garbage")
    check_snap(load_snapshot(tmp_path), 1)


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_snapshot_is_atomic_when_rename_fails(tmp_path, monkeypatch, fail_at):
    """Crash at the n-th os.replace: the directory must hold all of the old or all of the new."""
    save_snapshot(tmp_path, *snap(1))
    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst, *a, **kw):
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise OSError("simulated crash")
        return real(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", flaky)
    try:
        save_snapshot(tmp_path, *snap(2))
    except OSError:
        pass
    monkeypatch.setattr(os, "replace", real)
    loaded = load_snapshot(tmp_path)
    assert loaded is not None
    version = int(loaded[1]["wal_seq"])
    assert version in (1, 2)
    check_snap(loaded, version)


def test_snapshot_uses_atomic_rename(tmp_path, monkeypatch):
    real = os.replace
    seen = []
    monkeypatch.setattr(os, "replace", lambda s, d, *a, **k: (seen.append(str(d)), real(s, d, *a, **k))[1])
    save_snapshot(tmp_path, *snap(1))
    assert seen, "save_snapshot must rename a temp file into place with os.replace"


# ---- durable collections --------------------------------------------
def state_of(col, ids):
    out = {}
    for hit in col.get(ids, include_vectors=True):
        if hit is not None:
            out[hit.id] = (hit.vector.round(5).tolist(), hit.metadata)
    return out


ALL_IDS = [f"r{i}" for i in range(60)]


def script():
    """A fixed sequence of write operations."""
    ops = []
    for i in range(0, 40, 4):
        ops.append(("add", ALL_IDS[i: i + 4], X[i: i + 4], [{"n": j, "even": j % 2 == 0} for j in range(i, i + 4)]))
    ops.append(("delete_ids", ["r1", "r2", "r39"]))
    ops.append(("upsert", ["r0", "r50"], X[100:102], [{"n": -1}, None]))
    ops.append(("delete_filter", {"n": {"$gte": 30}}))
    ops.append(("add", ["r1", "r51"], X[102:104], None))
    ops.append(("upsert", ["r3", "r4", "r5"], X[104:107], [{"n": 3}, {"n": 4}, {"n": 5}]))
    return ops


def apply_op(col, op):
    kind = op[0]
    if kind == "add":
        col.add(op[1], op[2], op[3])
    elif kind == "upsert":
        col.upsert(op[1], op[2], op[3])
    elif kind == "delete_ids":
        col.delete(ids=op[1])
    else:
        col.delete(filter=op[1])


def prefix_states():
    """State after 0, 1, 2, ... operations, computed on a pure in-memory collection."""
    mem = Collection("mem", D)
    states = [state_of(mem, ALL_IDS)]
    for op in script():
        apply_op(mem, op)
        states.append(state_of(mem, ALL_IDS))
    return states


def test_collection_files_on_disk(tmp_path):
    col = Collection("c", D, path=tmp_path / "c")
    col.add(["a"], X[:1])
    assert (tmp_path / "c" / "config.json").exists()
    assert (tmp_path / "c" / "wal.log").exists()
    assert (tmp_path / "c" / "wal.log").stat().st_size > 0
    col.flush()
    assert (tmp_path / "c" / "snapshot.npz").exists()
    assert (tmp_path / "c" / "wal.log").stat().st_size == 0
    col.close()


def test_close_and_reopen(tmp_path):
    col = Collection("c", D, metric="cosine", path=tmp_path / "c")
    for op in script():
        apply_op(col, op)
    want = state_of(col, ALL_IDS)
    want_q = [[(h.id, round(h.distance, 4)) for h in row] for row in col.query(Q, k=5)]
    col.close()
    again = Collection.open(tmp_path / "c")
    assert again.info()["metric"] == "cosine" and again.info()["name"] == "c"
    assert again.count() == len(want)
    assert state_of(again, ALL_IDS) == want
    assert [[(h.id, round(h.distance, 4)) for h in row] for row in again.query(Q, k=5)] == want_q
    assert again.count({"even": True}) == sum(1 for v, m in want.values() if m and m.get("even") is True)
    again.add(["post"], X[200:201])
    again.close()
    third = Collection.open(tmp_path / "c")
    assert third.count() == len(want) + 1
    third.close()


def test_recovery_without_close_replays_wal(tmp_path):
    col = Collection("c", D, path=tmp_path / "live")
    for op in script():
        apply_op(col, op)
    want = state_of(col, ALL_IDS)
    shutil.copytree(tmp_path / "live", tmp_path / "crashed")
    col.close()
    rec = Collection.open(tmp_path / "crashed")
    assert state_of(rec, ALL_IDS) == want
    rec.close()


def test_recovery_after_flush_plus_more_writes(tmp_path):
    col = Collection("c", D, path=tmp_path / "live")
    ops = script()
    for op in ops[:6]:
        apply_op(col, op)
    col.flush()
    for op in ops[6:]:
        apply_op(col, op)
    want = state_of(col, ALL_IDS)
    shutil.copytree(tmp_path / "live", tmp_path / "crashed")
    col.close()
    rec = Collection.open(tmp_path / "crashed")
    assert state_of(rec, ALL_IDS) == want
    rec.add(["extra"], X[300:301])
    rec.close()
    final = Collection.open(tmp_path / "crashed")
    assert final.count() == len(want) + 1
    final.close()


def test_recovery_from_wal_truncated_anywhere(tmp_path):
    """Cut the WAL at many offsets: the recovered state must equal a complete-operation prefix."""
    col = Collection("c", D, path=tmp_path / "live")
    sizes = [0]
    wal = tmp_path / "live" / "wal.log"
    for op in script():
        apply_op(col, op)
        sizes.append(wal.stat().st_size)
    states = prefix_states()
    data = wal.read_bytes()
    shutil.copytree(tmp_path / "live", tmp_path / "base")
    col.close()
    assert sizes[-1] == len(data) and sizes == sorted(sizes)
    cuts = sorted(set(list(range(0, len(data), 61)) + sizes + [s - 1 for s in sizes[1:]] + [s + 3 for s in sizes[:-1]]))
    for n, cut in enumerate(cuts):
        target = tmp_path / f"cut{n}"
        shutil.copytree(tmp_path / "base", target)
        (target / "wal.log").write_bytes(data[:cut])
        rec = Collection.open(target)
        done = max(i for i, s in enumerate(sizes) if s <= cut)
        assert state_of(rec, ALL_IDS) == states[done], f"cut at byte {cut}"
        rec.close()
        shutil.rmtree(target, ignore_errors=True)


def test_recovered_collection_keeps_working_after_torn_write(tmp_path):
    col = Collection("c", D, path=tmp_path / "live")
    col.add(["a", "b"], X[:2])
    col.add(["c"], X[2:3])
    shutil.copytree(tmp_path / "live", tmp_path / "crashed")
    col.close()
    wal = tmp_path / "crashed" / "wal.log"
    wal.write_bytes(wal.read_bytes()[:-5])
    rec = Collection.open(tmp_path / "crashed")
    assert rec.count() == 2
    rec.add(["c"], X[3:4])
    shutil.copytree(tmp_path / "crashed", tmp_path / "crashed2")
    rec.close()
    again = Collection.open(tmp_path / "crashed2")
    assert again.count() == 3
    assert np.allclose(again.get(["c"], include_vectors=True)[0].vector, X[3])
    again.close()


def test_memory_collection_writes_no_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    col = Collection("mem", D)
    col.add(["a"], X[:1])
    col.flush()
    col.close()
    assert list(tmp_path.iterdir()) == []


def test_hnsw_collection_persists(tmp_path):
    data = clustered(900, 16, seed=3)
    col = Collection("h", 16, index_type="hnsw", index_params={"M": 8, "ef_construction": 60}, path=tmp_path / "h")
    col.add([f"v{i}" for i in range(800)], data[:800], [{"g": i % 4} for i in range(800)])
    col.delete(filter={"g": 3})
    want = [[h.id for h in row] for row in col.query(data[800:], k=5, ef=60)]
    col.close()
    again = Collection.open(tmp_path / "h")
    assert again.info()["index_type"] == "hnsw" and again.count() == 600
    assert [[h.id for h in row] for row in again.query(data[800:], k=5, ef=60)] == want
    again.close()


def test_hnsw_collection_recovers_from_wal(tmp_path):
    data = clustered(500, 16, seed=4)
    col = Collection("h", 16, index_type="hnsw", index_params={"M": 8, "ef_construction": 60}, path=tmp_path / "live")
    col.add([f"v{i}" for i in range(300)], data[:300])
    col.flush()
    col.add([f"v{i}" for i in range(300, 400)], data[300:400])
    col.delete(ids=["v0", "v350"])
    shutil.copytree(tmp_path / "live", tmp_path / "crashed")
    col.close()
    rec = Collection.open(tmp_path / "crashed")
    assert rec.count() == 398
    keep = np.array([i for i in range(400) if i not in (0, 350)])
    gt = keep[brute(data[400:], data[keep], 5)[0]]
    got = np.array([[int(h.id[1:]) for h in row] for row in rec.query(data[400:], k=5, ef=100)])
    assert (got == gt).mean() >= 0.9
    rec.close()


def test_ivfpq_collection_persists_trained_state(tmp_path):
    data = clustered(1300, 16, seed=5)
    col = Collection("p", 16, index_type="ivfpq", index_params={"nlist": 16, "m": 4}, path=tmp_path / "p")
    col.add([f"v{i}" for i in range(1200)], data[:1200])
    col.train()
    col.add(["late"], data[1299:1300])
    want = [[h.id for h in row] for row in col.query(data[1200:1250], k=5, nprobe=8, rerank=4)]
    col.close()
    again = Collection.open(tmp_path / "p")
    assert again.count() == 1201
    assert [[h.id for h in row] for row in again.query(data[1200:1250], k=5, nprobe=8, rerank=4)] == want
    assert again.query(data[1299], k=1, nprobe=16, rerank=4)[0][0].id == "late"
    again.close()


def test_database_on_disk(tmp_path):
    with Database(tmp_path / "db") as db:
        db.create_collection("one", D).add(["a", "b"], X[:2], [{"k": 1}, {"k": 2}])
        db.create_collection("two", D, metric="ip", index_type="hnsw").add(["x"], X[5:6])
        db.create_collection("gone", D)
        db.drop_collection("gone")
    assert (tmp_path / "db" / "one").is_dir()
    assert not (tmp_path / "db" / "gone").exists()
    with Database(tmp_path / "db") as db:
        assert db.list_collections() == ["one", "two"]
        assert db.get_collection("one").count({"k": 2}) == 1
        assert db.get_collection("two").info()["metric"] == "ip"
        assert db.get_collection("two").query(X[5], k=1)[0][0].id == "x"
        with pytest.raises(ValueError):
            db.create_collection("one", D)


# ---- RWLock ----------------------------------------------------------
def test_rwlock_readers_share():
    from minivec.server.rwlock import RWLock
    lock = RWLock()
    barrier = threading.Barrier(3, timeout=5)
    errors = []

    def reader():
        try:
            with lock.read():
                barrier.wait()
        except Exception as exc:  # BrokenBarrierError when readers cannot overlap
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert not errors


def test_rwlock_writers_are_exclusive():
    from minivec.server.rwlock import RWLock
    lock = RWLock()
    state = {"inside": 0, "max": 0, "value": 0, "bad_read": False}

    def writer():
        for _ in range(200):
            with lock.write():
                state["inside"] += 1
                state["max"] = max(state["max"], state["inside"])
                v = state["value"]
                time.sleep(0)
                state["value"] = v + 1
                state["inside"] -= 1

    def reader():
        for _ in range(200):
            with lock.read():
                if state["inside"]:
                    state["bad_read"] = True

    threads = [threading.Thread(target=writer) for _ in range(4)] + [threading.Thread(target=reader) for _ in range(4)]
    [t.start() for t in threads]
    [t.join(30) for t in threads]
    assert state["max"] == 1 and state["value"] == 800 and not state["bad_read"]


def test_rwlock_waiting_writer_blocks_new_readers():
    from minivec.server.rwlock import RWLock
    lock = RWLock()
    order = []
    first_in, release_first = threading.Event(), threading.Event()

    def first_reader():
        with lock.read():
            first_in.set()
            release_first.wait(5)

    def writer():
        with lock.write():
            order.append("w")

    def late_reader():
        with lock.read():
            order.append("r")

    t1 = threading.Thread(target=first_reader)
    t1.start()
    assert first_in.wait(5)
    tw = threading.Thread(target=writer)
    tw.start()
    time.sleep(0.3)
    tr = threading.Thread(target=late_reader)
    tr.start()
    time.sleep(0.3)
    assert order == [], "a late reader must queue behind a waiting writer"
    release_first.set()
    for t in (t1, tw, tr):
        t.join(5)
    assert order == ["w", "r"]


# ---- HTTP server -----------------------------------------------------
@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from minivec.server.app import create_app
    with TestClient(create_app()) as c:
        yield c


def seed(client, name="docs", n=50, **create):
    body = {"name": name, "dim": D, **create}
    assert client.post("/collections", json=body).status_code == 201
    r = client.post(f"/collections/{name}/add", json={
        "ids": [f"d{i}" for i in range(n)], "vectors": X[:n].tolist(),
        "metadatas": [{"g": i % 3, "s": f"t{i}"} for i in range(n)]})
    assert r.status_code == 200 and r.json() == {"count": n}


def test_http_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_http_collection_lifecycle(client):
    assert client.get("/collections").json() == {"collections": []}
    r = client.post("/collections", json={"name": "b", "dim": 4, "metric": "cosine"})
    assert r.status_code == 201
    info = r.json()
    assert info["name"] == "b" and info["dim"] == 4 and info["metric"] == "cosine"
    assert info["index_type"] == "flat" and info["count"] == 0
    client.post("/collections", json={"name": "a", "dim": 4})
    assert client.get("/collections").json() == {"collections": ["a", "b"]}
    assert client.get("/collections/b").json()["metric"] == "cosine"
    r = client.delete("/collections/b")
    assert r.status_code == 204
    assert client.get("/collections/b").status_code == 404
    assert client.get("/collections").json() == {"collections": ["a"]}


def test_http_query(client):
    seed(client)
    r = client.post("/collections/docs/query", json={"vectors": Q.tolist(), "k": 4})
    assert r.status_code == 200
    results = r.json()["results"]
    gt, gt_d = brute(Q, X[:50], 4)
    assert [[h["id"] for h in row] for row in results] == [[f"d{j}" for j in row] for row in gt]
    assert np.allclose([[h["distance"] for h in row] for row in results], gt_d, rtol=1e-3, atol=1e-3)
    assert results[0][0]["metadata"] == {"g": gt[0][0] % 3, "s": f"t{gt[0][0]}"}


def test_http_query_filter_and_vectors(client):
    seed(client)
    r = client.post("/collections/docs/query", json={
        "vectors": Q[:2].tolist(), "k": 3, "filter": {"g": {"$in": [1]}}, "include_vectors": True})
    assert r.status_code == 200
    rows = r.json()["results"]
    sub = np.arange(1, 50, 3)
    assert [[h["id"] for h in row] for row in rows] == [[f"d{sub[j]}" for j in row] for row in brute(Q[:2], X[sub], 3)[0]]
    first = rows[0][0]
    assert np.allclose(first["vector"], X[int(first["id"][1:])], atol=1e-6)


def test_http_get_upsert_delete(client):
    seed(client)
    r = client.post("/collections/docs/get", json={"ids": ["d1", "zz"], "include_vectors": True})
    assert r.status_code == 200
    items = r.json()["items"]
    assert items[1] is None and items[0]["id"] == "d1" and items[0]["metadata"]["g"] == 1
    assert np.allclose(items[0]["vector"], X[1], atol=1e-6)
    r = client.post("/collections/docs/upsert", json={"ids": ["d1", "new"], "vectors": Q[:2].tolist(),
                                                      "metadatas": [{"g": 9}, None]})
    assert r.status_code == 200 and r.json() == {"count": 2}
    assert client.get("/collections/docs").json()["count"] == 51
    top = client.post("/collections/docs/query", json={"vectors": [Q[0].tolist()], "k": 1}).json()["results"][0][0]
    assert top["id"] == "d1" and top["metadata"] == {"g": 9}
    r = client.post("/collections/docs/delete", json={"ids": ["d1", "nope"]})
    assert r.status_code == 200 and r.json() == {"deleted": 1}
    r = client.post("/collections/docs/delete", json={"filter": {"g": 0}})
    assert r.json() == {"deleted": 17}
    assert client.get("/collections/docs").json()["count"] == 33
    assert client.post("/collections/docs/flush").json() == {"status": "ok"}


def test_http_errors(client):
    seed(client, n=5)
    r = client.post("/collections", json={"name": "docs", "dim": D})
    assert r.status_code == 400 and isinstance(r.json()["error"], str)
    assert client.post("/collections", json={"name": "bad name", "dim": D}).status_code == 400
    assert client.post("/collections", json={"name": "x", "dim": D, "index_type": "btree"}).status_code == 400
    assert client.post("/collections", json={"name": "x", "dim": D, "metric": "hamming"}).status_code == 400
    for method, url, body in [
        ("get", "/collections/nope", None),
        ("delete", "/collections/nope", None),
        ("post", "/collections/nope/query", {"vectors": [Q[0].tolist()], "k": 1}),
        ("post", "/collections/nope/add", {"ids": ["a"], "vectors": [Q[0].tolist()]}),
        ("post", "/collections/nope/flush", None),
    ]:
        r = client.request(method.upper(), url, json=body)
        assert r.status_code == 404, url
        assert isinstance(r.json()["error"], str)
    r = client.post("/collections/docs/add", json={"ids": ["d1"], "vectors": [Q[0].tolist()]})
    assert r.status_code == 400 and "error" in r.json()
    assert client.post("/collections/docs/add", json={"ids": ["n"], "vectors": [[1.0, 2.0]]}).status_code == 400
    assert client.post("/collections/docs/query", json={"vectors": [[1.0]], "k": 1}).status_code == 400
    assert client.post("/collections/docs/query", json={"vectors": [Q[0].tolist()], "k": 1,
                                                        "filter": {"g": {"$regex": 1}}}).status_code == 400
    assert client.post("/collections/docs/delete", json={}).status_code == 400
    assert client.post("/collections/docs/add", json={"vectors": [Q[0].tolist()]}).status_code in (400, 422)
    assert client.get("/collections/docs").json()["count"] == 5


def test_http_search_params_and_train(client):
    data = clustered(700, D, seed=8)
    seed(client, name="h", n=0, index_type="hnsw", index_params={"M": 8, "ef_construction": 50})
    client.post("/collections/h/add", json={"ids": [f"v{i}" for i in range(600)], "vectors": data[:600].tolist()})
    r = client.post("/collections/h/query", json={"vectors": data[600:620].tolist(), "k": 5, "params": {"ef": 100}})
    got = np.array([[int(h["id"][1:]) for h in row] for row in r.json()["results"]])
    assert (got == brute(data[600:620], data[:600], 5)[0]).mean() >= 0.9
    seed(client, name="p", n=0, index_type="ivfpq", index_params={"nlist": 8, "m": 4})
    client.post("/collections/p/add", json={"ids": [f"v{i}" for i in range(600)], "vectors": data[:600].tolist()})
    r = client.post("/collections/p/train")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    r = client.post("/collections/p/query", json={"vectors": data[600:620].tolist(), "k": 5,
                                                  "params": {"nprobe": 8, "rerank": 5}})
    got = np.array([[int(h["id"][1:]) for h in row] for row in r.json()["results"]])
    assert (got == brute(data[600:620], data[:600], 5)[0]).mean() >= 0.9


def test_http_persistence(tmp_path):
    from fastapi.testclient import TestClient

    from minivec.server.app import create_app
    with TestClient(create_app(str(tmp_path / "db"))) as c:
        seed(c, n=20)
        assert c.post("/collections/docs/flush").status_code == 200
        c.post("/collections/docs/delete", json={"ids": ["d0"]})
    with TestClient(create_app(str(tmp_path / "db"))) as c:
        assert c.get("/collections").json() == {"collections": ["docs"]}
        assert c.get("/collections/docs").json()["count"] == 19
        items = c.post("/collections/docs/get", json={"ids": ["d0", "d7"]}).json()["items"]
        assert items[0] is None and items[1]["metadata"] == {"g": 1, "s": "t7"}


def test_http_concurrent_reads_and_writes(client):
    seed(client, n=20)
    errors = []

    def writer(w):
        try:
            for i in range(25):
                r = client.post("/collections/docs/add", json={"ids": [f"w{w}-{i}"], "vectors": [X[100 + i].tolist()],
                                                              "metadatas": [{"w": w}]})
                assert r.status_code == 200, r.text
        except Exception as exc:
            errors.append(repr(exc))

    def reader():
        try:
            for _ in range(25):
                r = client.post("/collections/docs/query", json={"vectors": Q[:2].tolist(), "k": 5})
                assert r.status_code == 200, r.text
                for row in r.json()["results"]:
                    assert len(row) == 5
                    assert [h["distance"] for h in row] == sorted(h["distance"] for h in row)
                    assert all(h["metadata"] is not None for h in row)
        except Exception as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=writer, args=(w,)) for w in range(4)] + [threading.Thread(target=reader) for _ in range(4)]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    assert not errors, errors[:3]
    assert client.get("/collections/docs").json()["count"] == 120
    r = client.post("/collections/docs/query", json={"vectors": [X[100].tolist()], "k": 4, "filter": {"w": {"$exists": True}}})
    assert sorted(h["id"] for h in r.json()["results"][0]) == ["w0-0", "w1-0", "w2-0", "w3-0"]


# ---- CLI -------------------------------------------------------------
def run_cli(argv):
    from minivec.cli import main
    try:
        return main(argv)
    except SystemExit as exc:
        return exc.code


def test_cli_info(tmp_path, capsys):
    with Database(tmp_path / "db") as db:
        db.create_collection("alpha", D).add(["a", "b", "c"], X[:3])
    assert run_cli(["info", "--path", str(tmp_path / "db")]) == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "3" in out


def test_cli_rejects_unknown_command():
    assert run_cli(["definitely-not-a-command"]) not in (0, None)
