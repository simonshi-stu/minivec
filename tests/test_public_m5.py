"""Public sample tests for M5."""
import numpy as np

from minivec.collection import Collection
from minivec.storage.wal import WriteAheadLog


def test_wal_roundtrip(tmp_path):
    wal = WriteAheadLog(tmp_path / "wal.log")
    assert wal.append({"op": "delete", "ids": ["a"]}) == 1
    assert [(s, op["op"]) for s, op in wal.replay()] == [(1, "delete")]
    wal.close()


def test_collection_reopen(tmp_path):
    col = Collection("c", 2, path=tmp_path / "c")
    col.add(["a", "b"], np.array([[0, 0], [1, 1]], dtype=np.float32), [{"k": 1}, None])
    col.close()
    again = Collection.open(tmp_path / "c")
    assert again.count() == 2 and again.get(["a"])[0].metadata == {"k": 1}
    again.close()


def test_http_smoke():
    from fastapi.testclient import TestClient

    from minivec.server.app import create_app
    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/collections", json={"name": "c", "dim": 2}).status_code == 201
        assert client.post("/collections/c/add", json={"ids": ["a"], "vectors": [[0.0, 1.0]]}).json() == {"count": 1}
        r = client.post("/collections/c/query", json={"vectors": [[0.0, 1.0]], "k": 1})
        assert r.json()["results"][0][0]["id"] == "a"
        assert client.get("/collections/missing").status_code == 404
