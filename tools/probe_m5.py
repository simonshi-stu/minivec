"""Manual probe for the M5 persistence plumbing (not a pytest test).

Run with ``python tools/probe_m5.py`` from the project root.  The real
assertions live in ``tests/test_m5_extras.py``; this script is a quick way to
see the snapshot / WAL behaviour on a scratch directory.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from minivec.collection import Collection
from minivec.storage.snapshot import load_snapshot, save_snapshot
from minivec.storage.wal import WriteAheadLog


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="minivec_probe_"))
    try:
        snap_dir = tmp / "snap"
        arrays = {
            "index:dim": np.array(4, dtype=np.int64),
            "records.ids": np.asarray(["a", "b"], dtype=np.str_),
            "records.vectors": np.arange(8, dtype=np.float32).reshape(2, 4),
        }
        save_snapshot(snap_dir, arrays, {"wal_seq": 7, "name": "c"})
        loaded = load_snapshot(snap_dir)
        assert loaded is not None
        got, meta = loaded
        print("snapshot meta:", meta)
        for key, value in arrays.items():
            assert np.array_equal(got[key], value), key
        print("snapshot roundtrip ok")

        wal_path = tmp / "wal.log"
        wal = WriteAheadLog(wal_path)
        vec = np.arange(2, dtype=np.float32).reshape(1, 2)
        print("append ->", wal.append({"op": "add", "ids": ["a"], "vectors": vec}))
        print("append ->", wal.append({"op": "delete", "ids": ["a"]}))
        print("replay:", [(s, op["op"]) for s, op in wal.replay()])
        wal.close()

        raw = wal_path.read_bytes()
        for cut in range(len(raw) + 1):
            part = tmp / f"cut{cut}.log"
            part.write_bytes(raw[:cut])
            probe = WriteAheadLog(part, sync=False)
            seqs = [s for s, _ in probe.replay()]
            assert seqs == list(range(1, len(seqs) + 1)), (cut, seqs)
            probe.close()
            part.unlink()
        print("truncation scan ok")

        col_path = tmp / "col"
        col = Collection("col", 2, path=col_path)
        col.add(["a", "b"], np.array([[0.0, 1.0], [1.0, 0.0]], np.float32), [{"k": 1}, None])
        col.close()
        again = Collection.open(col_path)
        print("reopened:", again.info())
        assert again.count() == 2
        assert again.get(["a"])[0].metadata == {"k": 1}
        again.close()
        print("collection reopen ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
