"""Extra tests for milestone M5: persistence, HTTP service and CLI."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from minivec.cli import main
from minivec.collection import Collection
from minivec.db import Database
from minivec.storage.snapshot import (
    META_FILENAME,
    NPZ_FILENAME,
    _atomic_write,
    load_snapshot,
    save_snapshot,
)
from minivec.storage.wal import WriteAheadLog

# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _state(collection: Collection) -> tuple:
    """Return the visible state of a collection as a comparable tuple."""
    items = []
    for id_ in sorted(collection._int_to_str.values()):
        hit = collection.get([id_], include_vectors=True)[0]
        assert hit is not None
        items.append(
            (
                hit.id,
                json.dumps(hit.metadata, sort_keys=True),
                tuple(np.round(hit.vector, 5).tolist()),
            )
        )
    return tuple(items)


# ----------------------------------------------------------------------
# write-ahead log
# ----------------------------------------------------------------------


def test_wal_roundtrip_vectors_and_metadata(tmp_path):
    wal = WriteAheadLog(tmp_path / "wal.log")
    vec = np.array([[1.5, -2.25]], dtype=np.float32)
    assert wal.append(
        {"op": "add", "ids": ["a"], "vectors": vec, "metadatas": [{"k": [1, 2]}]}
    ) == 1
    assert wal.append({"op": "delete", "ids": ["a"]}) == 2
    assert wal.append(
        {"op": "delete", "filter": {"year": {"$gte": 2020}}}
    ) == 3
    assert wal.last_seq == 3
    records = list(wal.replay())
    assert [seq for seq, _ in records] == [1, 2, 3]
    first = records[0][1]
    assert first["op"] == "add" and first["ids"] == ["a"]
    assert np.array_equal(first["vectors"], vec)
    assert first["vectors"].dtype == np.float32
    assert first["metadatas"] == [{"k": [1, 2]}]
    assert records[2][1]["filter"] == {"year": {"$gte": 2020}}
    assert [seq for seq, _ in wal.replay(after_seq=2)] == [3]
    assert list(wal.replay(after_seq=99)) == []
    wal.close()


def test_wal_roundtrip_preserves_vector_container_type(tmp_path):
    wal = WriteAheadLog(tmp_path / "wal.log")
    wal.append({"op": "add", "ids": ["a"], "vectors": [[1.0, 2.0]]})
    wal.append(
        {"op": "add", "ids": ["b"], "vectors": np.array([[3.0, 4.0]], np.float32)}
    )
    records = list(wal.replay())
    assert records[0][1]["vectors"] == [[1.0, 2.0]]
    assert isinstance(records[1][1]["vectors"], np.ndarray)
    assert np.array_equal(
        records[1][1]["vectors"], np.array([[3.0, 4.0]], np.float32)
    )
    wal.close()


def test_wal_reopen_continues_sequence(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append({"op": "add", "ids": ["a"]})
    wal.close()
    again = WriteAheadLog(path)
    assert again.last_seq == 1
    assert again.append({"op": "delete", "ids": ["a"]}) == 2
    assert [s for s, _ in again.replay()] == [1, 2]
    again.close()


def test_wal_reset_keeps_sequence(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append({"op": "add", "ids": ["a"]})
    wal.append({"op": "add", "ids": ["b"]})
    wal.reset()
    assert path.stat().st_size == 0
    assert list(wal.replay()) == []
    assert wal.last_seq == 2
    assert wal.append({"op": "delete", "ids": ["a"]}) == 3
    assert [s for s, _ in wal.replay()] == [3]
    wal.close()


def test_wal_truncates_corrupt_tail_on_open(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append({"op": "add", "ids": ["a"], "vectors": np.zeros((1, 2), np.float32)})
    wal.append({"op": "delete", "ids": ["a"]})
    wal.close()
    good = path.stat().st_size
    with open(path, "ab") as handle:
        handle.write(b"\x99\x00\x00\x00garbage")
    assert path.stat().st_size > good

    wal = WriteAheadLog(path)
    assert path.stat().st_size == good
    assert wal.last_seq == 2
    assert [s for s, _ in wal.replay()] == [1, 2]
    # appending after the truncation produces a readable record
    assert wal.append({"op": "delete", "ids": ["b"]}) == 3
    assert [s for s, _ in wal.replay()] == [1, 2, 3]
    wal.close()


def test_wal_crc_mismatch_stops_replay(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path, sync=False)
    wal.append({"op": "add", "ids": ["a"]})
    wal.append({"op": "add", "ids": ["b"]})
    wal.close()
    raw = bytearray(path.read_bytes())
    raw[-3] ^= 0xFF  # corrupt the payload of the last record
    path.write_bytes(bytes(raw))
    wal = WriteAheadLog(path, sync=False)
    assert wal.last_seq == 1
    assert [s for s, _ in wal.replay()] == [1]
    wal.close()


def test_wal_truncate_corrupt_tail_returns_discarded_bytes(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append({"op": "add", "ids": ["a"]})
    wal.close()
    good = path.stat().st_size
    with open(path, "ab") as handle:
        handle.write(b"\xff" * 7)
    wal = WriteAheadLog(path)
    assert wal.truncate_corrupt_tail() == 0
    with open(path, "ab") as handle:
        handle.write(b"\xff" * 5)
    assert wal.truncate_corrupt_tail() == 5
    assert path.stat().st_size == good
    wal.close()


def test_wal_resyncs_after_external_truncation(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append({"op": "add", "ids": ["a"], "vectors": np.zeros((1, 2), np.float32)})
    wal.append({"op": "add", "ids": ["b"], "vectors": np.zeros((1, 2), np.float32)})
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) // 2])
    seq = wal.append({"op": "delete", "ids": ["a"]})
    # sequence numbers are never reused, so the append continues above 2 even
    # though the truncated file only holds the first record
    assert seq == 3
    assert wal.last_seq == 3
    assert [s for s, _ in wal.replay()] == [1, 3]
    wal.close()


def test_wal_two_objects_on_one_file(tmp_path):
    path = tmp_path / "wal.log"
    first = WriteAheadLog(path)
    first.append({"op": "add", "ids": ["a"]})
    second = WriteAheadLog(path)
    assert second.append({"op": "add", "ids": ["b"]}) == 2
    assert first.append({"op": "add", "ids": ["c"]}) == 3
    assert [s for s, _ in first.replay()] == [1, 2, 3]
    first.close()
    second.close()


def test_wal_replay_stops_at_partial_record(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    for i in range(3):
        wal.append({"op": "add", "ids": [f"id{i}"], "vectors": np.ones((1, 4), np.float32)})
    wal.close()
    raw = path.read_bytes()
    for cut in range(len(raw) + 1):
        part = tmp_path / f"cut_{cut}.log"
        part.write_bytes(raw[:cut])
        w = WriteAheadLog(part, sync=False)
        got = [s for s, _ in w.replay()]
        assert got == list(range(1, len(got) + 1)), cut
        w.close()
        part.unlink()


# ----------------------------------------------------------------------
# snapshot
# ----------------------------------------------------------------------


def test_snapshot_roundtrip(tmp_path):
    arrays = {
        "vec": np.arange(6, dtype=np.float32).reshape(2, 3),
        "ids": np.array([1, 2], dtype=np.int64),
        "scalar": np.array(7, dtype=np.int64),
        "text": np.array("l2"),
        "empty": np.empty(0, dtype="<U1"),
    }
    save_snapshot(tmp_path, arrays, {"wal_seq": 4, "name": "c"})
    loaded = load_snapshot(tmp_path)
    assert loaded is not None
    got, meta = loaded
    assert meta == {"wal_seq": 4, "name": "c"}
    for key, value in arrays.items():
        assert np.array_equal(got[key], value)
    assert (tmp_path / NPZ_FILENAME).is_file()
    assert (tmp_path / META_FILENAME).is_file()


def test_snapshot_missing_returns_none(tmp_path):
    assert load_snapshot(tmp_path / "nope") is None
    assert load_snapshot(tmp_path) is None


def test_snapshot_ignores_and_cleans_temp_files(tmp_path):
    save_snapshot(tmp_path, {"a": np.array([1.0], np.float32)}, {"wal_seq": 1})
    litter = tmp_path / (NPZ_FILENAME + ".tmp")
    litter.write_bytes(b"half written")
    (tmp_path / "something.json.tmp").write_bytes(b"{")
    loaded = load_snapshot(tmp_path)
    assert loaded is not None
    assert np.array_equal(loaded[0]["a"], np.array([1.0], np.float32))
    assert not litter.exists()
    assert not (tmp_path / "something.json.tmp").exists()


def test_snapshot_crash_between_files_keeps_old_snapshot(tmp_path, monkeypatch):
    save_snapshot(tmp_path, {"a": np.array([1.0], np.float32)}, {"wal_seq": 1})
    real_atomic = _atomic_write

    def flaky(path, data):
        if Path(path).name == META_FILENAME:
            raise OSError("simulated crash")
        return real_atomic(path, data)

    monkeypatch.setattr("minivec.storage.snapshot._atomic_write", flaky)
    with pytest.raises(OSError):
        save_snapshot(tmp_path, {"a": np.array([2.0], np.float32)}, {"wal_seq": 2})
    monkeypatch.undo()
    loaded = load_snapshot(tmp_path)
    assert loaded is not None
    arrays, meta = loaded
    assert meta["wal_seq"] == 1
    assert np.array_equal(arrays["a"], np.array([1.0], np.float32))


def test_snapshot_crash_while_writing_arrays_keeps_old_snapshot(tmp_path, monkeypatch):
    save_snapshot(tmp_path, {"a": np.array([1.0], np.float32)}, {"wal_seq": 1})
    real_atomic = _atomic_write

    def flaky(path, data):
        if Path(path).name == NPZ_FILENAME:
            raise OSError("simulated crash")
        return real_atomic(path, data)

    monkeypatch.setattr("minivec.storage.snapshot._atomic_write", flaky)
    with pytest.raises(OSError):
        save_snapshot(tmp_path, {"a": np.array([2.0], np.float32)}, {"wal_seq": 2})
    monkeypatch.undo()
    arrays, meta = load_snapshot(tmp_path)
    assert meta["wal_seq"] == 1
    assert np.array_equal(arrays["a"], np.array([1.0], np.float32))
    # a later save succeeds again and replaces the snapshot cleanly
    save_snapshot(tmp_path, {"a": np.array([3.0], np.float32)}, {"wal_seq": 3})
    arrays, meta = load_snapshot(tmp_path)
    assert meta["wal_seq"] == 3
    assert np.array_equal(arrays["a"], np.array([3.0], np.float32))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        META_FILENAME,
        NPZ_FILENAME,
    ]


def test_snapshot_meta_must_be_serialisable(tmp_path):
    with pytest.raises(ValueError):
        save_snapshot(tmp_path, {"a": np.array([1.0])}, {"wal_seq": object()})


# ----------------------------------------------------------------------
# collection persistence
# ----------------------------------------------------------------------


def test_memory_collection_writes_nothing(tmp_path):
    col = Collection("mem", 2)
    col.add(["a"], np.array([[0.0, 1.0]], np.float32), [{"k": 1}])
    col.flush()
    col.close()
    assert list(tmp_path.iterdir()) == []


def test_collection_layout_and_reopen(tmp_path):
    path = tmp_path / "c"
    col = Collection("c", 2, path=path)
    col.add(
        ["a", "b"],
        np.array([[0.0, 0.0], [1.0, 1.0]], np.float32),
        [{"k": 1}, None],
    )
    assert (path / "config.json").is_file()
    assert (path / "wal.log").is_file()
    col.close()
    assert (path / NPZ_FILENAME).is_file()
    assert (path / META_FILENAME).is_file()
    assert (path / "wal.log").stat().st_size == 0

    again = Collection.open(path)
    assert again.count() == 2
    assert again.name == "c" and again.dim == 2 and again.metric == "l2"
    hit = again.get(["a"], include_vectors=True)[0]
    assert hit is not None and hit.metadata == {"k": 1}
    assert np.array_equal(hit.vector, np.array([0.0, 0.0], np.float32))
    assert again.get(["b"])[0].metadata is None
    assert again.get(["zzz"]) == [None]
    again.close()


def test_collection_wal_replay_without_flush(tmp_path):
    path = tmp_path / "c"
    col = Collection("c", 2, path=path)
    col.add(["a"], np.array([[0.0, 0.0]], np.float32), [{"k": 1}])
    # no flush/close: simulate a crash by dropping the object
    del col
    again = Collection.open(path)
    assert again.count() == 1
    assert again.get(["a"])[0].metadata == {"k": 1}
    again.close()


def test_collection_reopen_after_ops(tmp_path):
    path = tmp_path / "c"
    col = Collection("c", 2, path=path)
    col.add(["a", "b", "c"], np.eye(3, 2, dtype=np.float32))
    col.upsert(["b"], np.array([[5.0, 5.0]], np.float32), [{"tag": "x"}])
    col.delete(["c"])
    col.flush()
    col.add(["d"], np.array([[9.0, 9.0]], np.float32), [{"tag": "y"}])
    col.close()

    again = Collection.open(path)
    assert sorted(again._int_to_str.values()) == ["a", "b", "d"]
    assert again.count() == 3
    assert again.get(["b"])[0].metadata == {"tag": "x"}
    assert np.array_equal(
        again.get(["b"], include_vectors=True)[0].vector,
        np.array([5.0, 5.0], np.float32),
    )
    assert again.count({"tag": "y"}) == 1
    hits = again.query(np.array([[9.0, 9.0]], np.float32), k=1)[0]
    assert len(hits) == 1 and hits[0].id == "d"
    # internal ids keep increasing after a reopen
    again.add(["e"], np.array([[1.0, 2.0]], np.float32))
    again.delete(["e"])
    again.add(["f"], np.array([[1.0, 2.0]], np.float32))
    assert again._str_to_int["f"] > again._str_to_int["d"]
    again.close()


def _prefix_states(tmp_path: Path, n_ops: int = 12) -> tuple[Path, list[tuple]]:
    """Build a collection with several operations and record the state after each."""
    path = tmp_path / "c"
    col = Collection("c", 3, path=path)
    states: list[tuple] = [_state(col)]
    rng = np.random.default_rng(0)
    counter = 0
    for step in range(n_ops):
        kind = step % 4
        if kind in (0, 1):
            ids = [f"id{counter + j}" for j in range(2)]
            counter += 2
            col.add(
                ids,
                rng.normal(size=(2, 3)).astype(np.float32),
                [{"step": step}, None],
            )
        elif kind == 2:
            col.upsert(
                ["id0"],
                rng.normal(size=(1, 3)).astype(np.float32),
                [{"step": step, "up": True}],
            )
        else:
            existing = sorted(col._int_to_str.values())
            if existing:
                col.delete([existing[0]])
        states.append(_state(col))
    return path, states


def test_collection_survives_any_wal_truncation(tmp_path):
    path, states = _prefix_states(tmp_path)
    wal_path = path / "wal.log"
    raw = wal_path.read_bytes()
    assert len(raw) > 0
    valid = set(states)
    original = wal_path
    # every byte offset of the tail is checked, plus a stride over the whole
    # file so the test stays fast on a real file system
    offsets = sorted(
        {cut for cut in range(len(raw) + 1) if cut >= len(raw) - 400 or cut % 17 == 0}
    )
    for cut in offsets:
        original.write_bytes(raw[:cut])
        try:
            col = Collection.open(path)
            assert _state(col) in valid, f"cut={cut}"
        finally:
            # restore the full log for the next round
            original.write_bytes(raw)
    assert len(offsets) > 20


def test_collection_open_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        Collection.open(tmp_path / "nope")


def test_database_persists_collections(tmp_path):
    root = tmp_path / "db"
    with Database(root) as db:
        db.create_collection("one", 2)
        db.create_collection("two", 3, metric="cosine")
        db.get_collection("one").add(
            ["a"], np.array([[1.0, 2.0]], np.float32), [{"x": 1}]
        )
        db.get_collection("two").add(["b"], np.array([[1.0, 2.0, 3.0]], np.float32))
    with Database(root) as db:
        assert db.list_collections() == ["one", "two"]
        assert db.get_collection("one").count() == 1
        assert db.get_collection("one").get(["a"])[0].metadata == {"x": 1}
        assert db.get_collection("two").metric == "cosine"
        assert db.get_collection("two").dim == 3
        db.drop_collection("two")
    with Database(root) as db:
        assert db.list_collections() == ["one"]
        assert not (root / "two").exists()


def test_hnsw_collection_persists(tmp_path):
    path = tmp_path / "h"
    rng = np.random.default_rng(1)
    data = rng.normal(size=(60, 8)).astype(np.float32)
    col = Collection("h", 8, index_type="hnsw", index_params={"M": 8}, path=path)
    col.add([f"id{i}" for i in range(60)], data)
    expected = col.query(data[:3], k=5)
    col.close()

    again = Collection.open(path)
    assert again.index_type == "hnsw"
    got = again.query(data[:3], k=5)
    assert [[h.id for h in row] for row in expected] == [
        [h.id for h in row] for row in got
    ]
    again.close()


def test_ivfpq_collection_persists_trained_and_untrained(tmp_path):
    rng = np.random.default_rng(2)
    data = rng.normal(size=(400, 8)).astype(np.float32)
    ids = [f"id{i}" for i in range(400)]

    path = tmp_path / "ivf"
    col = Collection(
        "ivf",
        8,
        index_type="ivfpq",
        index_params={"nlist": 4, "m": 2, "nbits": 4, "nprobe": 2},
        path=path,
    )
    col.add(ids[:100], data[:100])
    col.close()
    again = Collection.open(path)
    assert again.count() == 100
    hits = again.query(data[0], k=1)[0]
    assert hits[0].id == "id0"
    again.train(np.vstack([data[:100]]))
    assert again.count() == 100
    again.add(ids[100:200], data[100:200])
    again.close()

    third = Collection.open(path)
    assert third.count() == 200
    assert third.index_type == "ivfpq"
    assert getattr(third.index, "is_trained", False)
    hits = third.query(data[150], k=3, rerank=2)[0]
    assert len(hits) == 3
    ids_found = [h.id for h in hits]
    assert "id150" in ids_found
    third.close()


def test_collection_reopen_does_not_reuse_wal_sequence(tmp_path):
    path = tmp_path / "c"
    col = Collection("c", 2, path=path)
    col.add(["a"], np.array([[1.0, 2.0]], np.float32))
    col.add(["b"], np.array([[3.0, 4.0]], np.float32))
    col.flush()
    col.close()

    again = Collection.open(path)
    again.add(["c"], np.array([[5.0, 6.0]], np.float32))
    # crash without flushing: the new record must still be recoverable
    del again
    third = Collection.open(path)
    assert third.count() == 3
    assert sorted(third._int_to_str.values()) == ["a", "b", "c"]
    third.close()


def test_repeated_flush_and_reopen_does_not_duplicate(tmp_path):
    path = tmp_path / "c"
    col = Collection("c", 2, path=path)
    col.add(["a"], np.array([[1.0, 1.0]], np.float32))
    col.flush()
    col.flush()
    col.close()

    again = Collection.open(path)
    again.add(["b"], np.array([[2.0, 2.0]], np.float32))
    again.flush()
    again.close()

    third = Collection.open(path)
    assert third.count() == 2
    assert sorted(third._int_to_str.values()) == ["a", "b"]
    third.close()


def test_collection_writes_nothing_before_first_write(tmp_path):
    path = tmp_path / "c"
    col = Collection("c", 2, path=path)
    assert not path.exists()
    col.close()
    # closing writes a snapshot so the collection survives
    assert (path / "config.json").is_file()
    assert Collection.open(path).count() == 0


def test_snapshot_dir_has_no_leftovers(tmp_path):
    for i in range(3):
        save_snapshot(tmp_path, {"a": np.array([float(i)], np.float32)}, {"wal_seq": i})
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [META_FILENAME, NPZ_FILENAME]
    arrays, meta = load_snapshot(tmp_path)
    assert meta["wal_seq"] == 2
    assert np.array_equal(arrays["a"], np.array([2.0], np.float32))


@pytest.mark.parametrize("index_type", ["flat", "hnsw", "ivfpq"])
def test_empty_collection_reopen(tmp_path, index_type):
    path = tmp_path / index_type
    params = {"nlist": 2, "m": 2, "nbits": 2} if index_type == "ivfpq" else None
    col = Collection("c", 4, index_type=index_type, index_params=params, path=path)
    col.close()
    again = Collection.open(path)
    assert again.count() == 0
    assert again.index_type == index_type
    assert again.query(np.ones(4, np.float32), k=3)[0] == []
    assert again.get(["nope"]) == [None]
    again.close()


def test_unicode_ids_and_metadata_roundtrip(tmp_path):
    path = tmp_path / "uni"
    col = Collection("uni", 2, path=path)
    col.add(
        ["记录一", "id-two"],
        np.array([[1.0, 2.0], [3.0, 4.0]], np.float32),
        [{"城市": "北京", "n": [1, 2, 3]}, {"flag": True}],
    )
    col.close()
    again = Collection.open(path)
    hit = again.get(["记录一"])[0]
    assert hit is not None and hit.metadata == {"城市": "北京", "n": [1, 2, 3]}
    assert again.count({"城市": "北京"}) == 1
    assert again.get(["id-two"])[0].metadata == {"flag": True}
    again.close()


def test_collection_write_after_close_raises(tmp_path):
    col = Collection("c", 2, path=tmp_path / "c")
    col.close()
    col.close()  # idempotent
    with pytest.raises(ValueError):
        col.add(["a"], np.array([[1.0, 2.0]], np.float32))


# ----------------------------------------------------------------------
# rwlock
# ----------------------------------------------------------------------


def test_rwlock_readers_run_concurrently():
    from minivec.server.rwlock import RWLock

    lock = RWLock()
    active = 0
    peak = 0
    mutex = threading.Lock()

    def reader():
        nonlocal active, peak
        with lock.read():
            with mutex:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with mutex:
                active -= 1

    threads = [threading.Thread(target=reader) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak > 1


def test_rwlock_writer_is_exclusive_and_prioritised():
    from minivec.server.rwlock import RWLock

    lock = RWLock()
    events: list[str] = []
    started = threading.Event()

    def reader(name: str):
        with lock.read():
            events.append(f"read:{name}")

    def writer():
        started.set()
        with lock.write():
            events.append("write")
            time.sleep(0.1)

    with lock.read():
        w = threading.Thread(target=writer)
        w.start()
        started.wait()
        time.sleep(0.05)
        # the writer is waiting now, so a new reader must queue behind it
        r = threading.Thread(target=reader, args=("late",))
        r.start()
        time.sleep(0.05)
        events.append("release")
    w.join()
    r.join()
    assert events.index("write") < events.index("read:late")


# ----------------------------------------------------------------------
# HTTP service
# ----------------------------------------------------------------------


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from minivec.server.app import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


def test_http_full_flow(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/collections").json() == {"collections": []}

    created = client.post(
        "/collections", json={"name": "c", "dim": 2, "metric": "l2"}
    )
    assert created.status_code == 201
    info = created.json()
    assert info == {
        "name": "c",
        "dim": 2,
        "metric": "l2",
        "index_type": "flat",
        "index_params": {},
        "count": 0,
    }
    assert client.get("/collections").json() == {"collections": ["c"]}
    assert client.get("/collections/c").json()["count"] == 0

    add = client.post(
        "/collections/c/add",
        json={
            "ids": ["a", "b"],
            "vectors": [[0.0, 0.0], [1.0, 1.0]],
            "metadatas": [{"lang": "zh"}, None],
        },
    )
    assert add.status_code == 200 and add.json() == {"count": 2}

    again = client.post(
        "/collections/c/add", json={"ids": ["a"], "vectors": [[0.0, 0.0]]}
    )
    assert again.status_code == 400
    assert "error" in again.json()

    up = client.post(
        "/collections/c/upsert",
        json={"ids": ["b"], "vectors": [[2.0, 2.0]], "metadatas": [{"lang": "en"}]},
    )
    assert up.status_code == 200 and up.json() == {"count": 1}

    queried = client.post(
        "/collections/c/query",
        json={"vectors": [[2.0, 2.0]], "k": 2, "include_vectors": True},
    )
    assert queried.status_code == 200
    results = queried.json()["results"]
    assert len(results) == 1 and len(results[0]) == 2
    top = results[0][0]
    assert top["id"] == "b"
    assert top["metadata"] == {"lang": "en"}
    assert top["vector"] == [2.0, 2.0]
    assert top["distance"] == pytest.approx(0.0)

    filtered = client.post(
        "/collections/c/query",
        json={"vectors": [[2.0, 2.0]], "k": 5, "filter": {"lang": "zh"}},
    )
    ids = [hit["id"] for hit in filtered.json()["results"][0]]
    assert ids == ["a"]
    assert filtered.json()["results"][0][0]["vector"] is None

    got = client.post("/collections/c/get", json={"ids": ["a", "zzz"]})
    assert got.status_code == 200
    items = got.json()["items"]
    assert items[0]["id"] == "a" and items[0]["distance"] == 0.0
    assert items[0]["vector"] is None
    assert items[1] is None

    deleted = client.post("/collections/c/delete", json={"ids": ["a"]})
    assert deleted.json() == {"deleted": 1}
    assert client.post("/collections/c/delete", json={}).status_code == 400
    assert client.get("/collections/c").json()["count"] == 1

    assert client.post("/collections/c/train", json={}).json() == {"status": "ok"}
    assert client.post("/collections/c/train").json() == {"status": "ok"}
    assert client.post("/collections/c/flush").json() == {"status": "ok"}

    assert client.post("/collections/missing/add", json={"ids": [], "vectors": []}).status_code == 404
    assert client.get("/collections/missing").status_code == 404
    assert client.delete("/collections/nope").status_code == 404

    assert client.delete("/collections/c").status_code == 204
    assert client.get("/collections").json() == {"collections": []}
    assert client.get("/collections/c").status_code == 404


def test_http_add_empty_batch_and_flat_query(client):
    client.post("/collections", json={"name": "c", "dim": 2})
    empty = client.post("/collections/c/add", json={"ids": [], "vectors": []})
    assert empty.status_code == 200 and empty.json() == {"count": 0}
    client.post(
        "/collections/c/add", json={"ids": ["a"], "vectors": [[3.0, 4.0]]}
    )
    flat = client.post("/collections/c/query", json={"vectors": [3.0, 4.0]})
    assert flat.status_code == 200
    assert flat.json()["results"][0][0]["id"] == "a"
    empty_query = client.post("/collections/c/query", json={"vectors": []})
    assert empty_query.status_code == 200
    assert empty_query.json() == {"results": []}


def test_http_hnsw_search_params(client):
    rng = np.random.default_rng(7)
    data = rng.normal(size=(50, 4)).astype(np.float32)
    created = client.post(
        "/collections",
        json={
            "name": "h",
            "dim": 4,
            "index_type": "hnsw",
            "index_params": {"M": 8, "ef_search": 32},
        },
    )
    assert created.status_code == 201
    assert created.json()["index_params"] == {"M": 8, "ef_search": 32}
    client.post(
        "/collections/h/add",
        json={"ids": [f"i{i}" for i in range(50)], "vectors": data.tolist()},
    )
    r = client.post(
        "/collections/h/query",
        json={"vectors": data[:2].tolist(), "k": 3, "params": {"ef": 64}},
    )
    assert r.status_code == 200
    rows = r.json()["results"]
    assert len(rows) == 2 and all(len(row) == 3 for row in rows)


def test_http_error_mapping(client):
    client.post("/collections", json={"name": "c", "dim": 2})
    bad_name = client.post("/collections", json={"name": "bad name!", "dim": 2})
    assert bad_name.status_code == 400 and "error" in bad_name.json()
    duplicate = client.post("/collections", json={"name": "c", "dim": 2})
    assert duplicate.status_code == 400
    bad_metric = client.post(
        "/collections", json={"name": "d", "dim": 2, "metric": "hamming"}
    )
    assert bad_metric.status_code == 400
    bad_filter = client.post(
        "/collections/c/query",
        json={"vectors": [[1.0, 2.0]], "k": 1, "filter": {"a": {"$nope": 1}}},
    )
    assert bad_filter.status_code == 400
    no_body = client.post("/collections/c/query", json={})
    assert no_body.status_code in (400, 422)


def test_http_runtime_error_maps_to_409(client, monkeypatch):
    client.post("/collections", json={"name": "c", "dim": 2})

    def boom(*args, **kwargs):
        raise RuntimeError("index is not trained")

    monkeypatch.setattr(Collection, "query", boom)
    r = client.post("/collections/c/query", json={"vectors": [[1.0, 2.0]]})
    assert r.status_code == 409
    assert r.json() == {"error": "index is not trained"}


def test_http_train_too_few_samples_is_400(client):
    client.post(
        "/collections",
        json={
            "name": "ivf",
            "dim": 4,
            "index_type": "ivfpq",
            "index_params": {"nlist": 2, "m": 2, "nbits": 2},
        },
    )
    r = client.post(
        "/collections/ivf/add",
        json={"ids": ["a"], "vectors": [[1.0, 2.0, 3.0, 4.0]]},
    )
    assert r.status_code == 200
    # not trained yet, but the buffered records are searchable
    r = client.post("/collections/ivf/query", json={"vectors": [[1.0, 2.0, 3.0, 4.0]]})
    assert r.status_code == 200
    r = client.post(
        "/collections/ivf/train",
        json={"sample": [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]]},
    )
    assert r.status_code == 400
    assert "error" in r.json()


def test_http_ivfpq_train_endpoint(client):
    rng = np.random.default_rng(3)
    data = rng.normal(size=(200, 8)).astype(np.float32)
    client.post(
        "/collections",
        json={
            "name": "ivf",
            "dim": 8,
            "index_type": "ivfpq",
            "index_params": {"nlist": 4, "m": 2, "nbits": 4, "nprobe": 2},
        },
    )
    client.post(
        "/collections/ivf/add",
        json={"ids": [f"id{i}" for i in range(200)], "vectors": data.tolist()},
    )
    assert client.post("/collections/ivf/train").json() == {"status": "ok"}
    r = client.post(
        "/collections/ivf/query",
        json={"vectors": [data[7].tolist()], "k": 3, "params": {"rerank": 2}},
    )
    assert r.status_code == 200
    assert len(r.json()["results"][0]) == 3


def test_http_concurrent_access(tmp_path):
    from fastapi.testclient import TestClient

    from minivec.server.app import create_app

    with TestClient(create_app(str(tmp_path / "db"))) as client:
        client.post("/collections", json={"name": "c", "dim": 4})
        errors: list[BaseException] = []
        vector = [1.0, 0.0, 0.0, 0.0]

        def worker(wid: int) -> None:
            try:
                for step in range(15):
                    key = f"w{wid}x{step}"
                    r = client.post(
                        "/collections/c/add",
                        json={"ids": [key], "vectors": [vector], "metadatas": [{"w": wid}]},
                    )
                    assert r.status_code == 200, r.text
                    r = client.post(
                        "/collections/c/query",
                        json={"vectors": [vector], "k": 3},
                    )
                    assert r.status_code == 200, r.text
                    hits = r.json()["results"][0]
                    assert 1 <= len(hits) <= 3
                    assert all(h["distance"] >= 0 for h in hits)
                    ids = [h["id"] for h in hits]
                    assert len(set(ids)) == len(ids)
                    if step % 3 == 0:
                        r = client.post(
                            "/collections/c/delete", json={"ids": [key]}
                        )
                        assert r.status_code == 200, r.text
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        # 8 workers x 15 steps, every third step deletes -> 8 x 10 records left
        assert client.get("/collections/c").json()["count"] == 80


def test_http_concurrent_mixed_registry_operations():
    """Concurrent create/drop/info must not deadlock the registry lock."""
    from fastapi.testclient import TestClient

    from minivec.server.app import create_app

    with TestClient(create_app()) as client:
        client.post("/collections", json={"name": "main", "dim": 2})
        errors: list[BaseException] = []

        def worker(wid: int) -> None:
            try:
                for step in range(8):
                    r = client.post(
                        "/collections/main/add",
                        json={"ids": [f"w{wid}-{step}"], "vectors": [[1.0, 0.0]]},
                    )
                    assert r.status_code == 200, r.text
                    assert client.get("/collections/main").status_code == 200
                    other = f"tmp{wid}"
                    assert (
                        client.post(
                            "/collections", json={"name": other, "dim": 2}
                        ).status_code
                        == 201
                    )
                    assert client.delete(f"/collections/{other}").status_code == 204
                    r = client.post(
                        "/collections/main/query",
                        json={"vectors": [[1.0, 0.0]], "k": 2},
                    )
                    assert r.status_code == 200, r.text
                    assert client.get("/collections").status_code == 200
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(i,), daemon=True)
            for i in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        alive = [t for t in threads if t.is_alive()]
        assert alive == [], "concurrent requests deadlocked"
        assert errors == []


def test_http_persists_across_apps(tmp_path):
    from fastapi.testclient import TestClient

    from minivec.server.app import create_app

    db_path = str(tmp_path / "db")
    with TestClient(create_app(db_path)) as client:
        client.post("/collections", json={"name": "c", "dim": 2})
        client.post(
            "/collections/c/add",
            json={"ids": ["a"], "vectors": [[1.0, 2.0]], "metadatas": [{"k": 1}]},
        )
    with TestClient(create_app(db_path)) as client:
        assert client.get("/collections").json() == {"collections": ["c"]}
        info = client.get("/collections/c").json()
        assert info["count"] == 1
        items = client.post("/collections/c/get", json={"ids": ["a"]}).json()["items"]
        assert items[0]["metadata"] == {"k": 1}


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def test_cli_info_prints_collections(tmp_path, capsys):
    db_path = tmp_path / "db"
    with Database(db_path) as db:
        db.create_collection("alpha", 2)
        db.get_collection("alpha").add(["a"], np.array([[1.0, 1.0]], np.float32))
        db.create_collection("beta", 3)
    capsys.readouterr()
    assert main(["info", "--path", str(db_path)]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    names = [entry["name"] for entry in payload["collections"]]
    assert names == ["alpha", "beta"]
    assert "alpha" in out


def test_cli_no_command_returns_error_code(capsys):
    assert main([]) == 2


def test_cli_bench_is_wired(capsys):
    code = main(["bench", "--n", "20", "--dim", "4", "--index", "flat"])
    assert code in (0, 1)  # the bench module lands in M6
