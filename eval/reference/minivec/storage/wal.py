"""Write-ahead log: | length uint32 | crc32 uint32 | payload | (little endian)."""
from __future__ import annotations

import json
import os
import struct
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np

_HEAD = struct.Struct("<II")


def _encode(seq: int, op: dict) -> bytes:
    plain: dict[str, object] = {}
    arrays: list[tuple[str, str, list[int]]] = []
    blobs: list[bytes] = []
    for key, value in op.items():
        if isinstance(value, np.ndarray):
            arrays.append((key, value.dtype.str, list(value.shape)))
            blobs.append(np.ascontiguousarray(value).tobytes())
        else:
            plain[key] = value
    header = json.dumps({"seq": seq, "plain": plain, "arrays": arrays}).encode("utf-8")
    return struct.pack("<I", len(header)) + header + b"".join(blobs)


def _decode(payload: bytes) -> tuple[int, dict]:
    (hlen,) = struct.unpack_from("<I", payload, 0)
    header = json.loads(payload[4: 4 + hlen].decode("utf-8"))
    op: dict = dict(header["plain"])
    pos = 4 + hlen
    for key, dtype, shape in header["arrays"]:
        dt = np.dtype(dtype)
        size = int(np.prod(shape)) * dt.itemsize
        op[key] = np.frombuffer(payload[pos: pos + size], dtype=dt).reshape(shape).copy()
        pos += size
    return int(header["seq"]), op


class WriteAheadLog:
    """Append-only log of operations with per-record checksums."""

    def __init__(self, path: str | Path, sync: bool = True) -> None:
        self.path = Path(path)
        self.sync = sync
        self._seq = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_bytes(b"")
        self.truncate_corrupt_tail()
        self._fh = open(self.path, "ab")

    def _scan(self) -> Iterator[tuple[int, int, dict]]:
        """Yield (end_offset, seq, op) for every intact record."""
        data = self.path.read_bytes()
        pos = 0
        while pos + _HEAD.size <= len(data):
            length, crc = _HEAD.unpack_from(data, pos)
            end = pos + _HEAD.size + length
            if end > len(data):
                return
            payload = data[pos + _HEAD.size: end]
            if zlib.crc32(payload) != crc:
                return
            try:
                seq, op = _decode(payload)
            except Exception:
                return
            yield end, seq, op
            pos = end

    @property
    def last_seq(self) -> int:
        """Sequence number of the last intact record written or seen."""
        return self._seq

    def set_floor(self, seq: int) -> None:
        """Make sure future sequence numbers are greater than `seq`."""
        self._seq = max(self._seq, int(seq))

    def append(self, op: dict) -> int:
        """Append one operation and return its sequence number."""
        seq = self._seq + 1
        payload = _encode(seq, op)
        self._fh.write(_HEAD.pack(len(payload), zlib.crc32(payload)) + payload)
        self._fh.flush()
        if self.sync:
            os.fsync(self._fh.fileno())
        self._seq = seq
        return seq

    def replay(self, after_seq: int = 0) -> Iterator[tuple[int, dict]]:
        """Yield (seq, op) for intact records with seq > after_seq; stop at corruption."""
        if getattr(self, "_fh", None) is not None and not self._fh.closed:
            self._fh.flush()
        for _, seq, op in self._scan():
            if seq > after_seq:
                yield seq, op

    def truncate_corrupt_tail(self) -> int:
        """Cut the file back to the last intact record; returns bytes dropped."""
        good = 0
        for end, seq, _ in self._scan():
            good = end
            self._seq = max(self._seq, seq)
        size = self.path.stat().st_size
        if size > good:
            with open(self.path, "r+b") as fh:
                fh.truncate(good)
        return size - good

    def reset(self) -> None:
        """Empty the log; sequence numbers keep increasing."""
        self._fh.close()
        with open(self.path, "wb") as fh:
            fh.flush()
            os.fsync(fh.fileno())
        self._fh = open(self.path, "ab")

    def close(self) -> None:
        """Close the file handle."""
        if not self._fh.closed:
            self._fh.close()
