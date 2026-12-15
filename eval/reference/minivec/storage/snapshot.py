"""Atomic snapshots: arrays in snapshot.npz, metadata in snapshot.json."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np

_NPZ = "snapshot.npz"
_JSON = "snapshot.json"
_META_KEY = "__meta__"


def _atomic_write(path: Path, data: bytes) -> None:
    """Write to a temp file, fsync, then rename over the target."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def save_snapshot(dir_: Path, arrays: dict[str, np.ndarray], meta: dict) -> None:
    """Persist arrays and meta so that a crash leaves either the old or the new snapshot.

    The npz file is the single commit point: it embeds the meta JSON, so the two can
    never disagree. snapshot.json is a readable copy written afterwards.
    """
    dir_ = Path(dir_)
    dir_.mkdir(parents=True, exist_ok=True)
    meta_bytes = json.dumps(meta).encode("utf-8")
    buf = io.BytesIO()
    np.savez(buf, **arrays, **{_META_KEY: np.frombuffer(meta_bytes, dtype=np.uint8)})
    _atomic_write(dir_ / _NPZ, buf.getvalue())
    _atomic_write(dir_ / _JSON, meta_bytes)


def load_snapshot(dir_: Path) -> tuple[dict[str, np.ndarray], dict] | None:
    """Load the latest complete snapshot, or None when there is none."""
    dir_ = Path(dir_)
    if dir_.exists():
        for leftover in dir_.glob("*.tmp"):
            try:
                leftover.unlink()
            except OSError:
                pass
    npz = dir_ / _NPZ
    if not npz.exists():
        return None
    with np.load(npz, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files if k != _META_KEY}
        meta = json.loads(bytes(data[_META_KEY]).decode("utf-8"))
    return arrays, meta
