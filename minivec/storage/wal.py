"""Write-ahead log with CRC32 checksums and torn-tail recovery.

File layout (little endian)::

    | length uint32 | crc32 uint32 | payload (length bytes) |

Every record is written with a single append and, when ``sync`` is enabled,
flushed with :func:`os.fsync` before the caller mutates its in-memory state.
The log never keeps the file open between operations, which keeps it safe to
truncate, copy or delete the file from outside (and avoids locking the file on
Windows).

The payload encoding is private to this module: a four byte header length, a
JSON header and the raw little endian ``float32`` bytes of the vectors.  That
round-trips ``float32`` vectors and JSON metadata losslessly.

The log tolerates a torn tail: :meth:`WriteAheadLog.replay` simply stops at the
first record whose length is incomplete or whose checksum does not match, and
:meth:`WriteAheadLog.truncate_corrupt_tail` cuts the file back to the last
complete record.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

__all__ = ["WriteAheadLog", "encode_payload", "decode_payload"]

#: Size of the per-record header: ``length`` + ``crc32``.
_HEADER = struct.Struct("<II")

#: Serialisation used for every ``float32`` vector payload.
_VECTOR_DTYPE = np.dtype("<f4")


def _json_default(value: Any) -> Any:
    """Convert numpy scalars and arrays for :func:`json.dumps`.

    Args:
        value: Object the JSON encoder could not handle itself.

    Returns:
        A JSON serialisable replacement.

    Raises:
        TypeError: If ``value`` has no JSON representation.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(
        f"object of type {type(value).__name__} is not JSON serialisable"
    )


def encode_payload(op: Mapping[str, Any], seq: int) -> bytes:
    """Encode one operation into the on-disk payload format.

    Args:
        op: Operation dictionary, for example
            ``{"op": "add", "ids": ["a"], "vectors": array, "metadatas": [...]}``.
            A ``"vectors"`` entry, when present and not ``None``, is stored as
            raw ``float32`` bytes; every other entry is stored as JSON.
        seq: Sequence number stored alongside the operation.

    Returns:
        The payload bytes.

    Raises:
        ValueError: If ``op`` is not a mapping or cannot be serialised.
    """
    if not isinstance(op, Mapping):
        raise ValueError(f"operation must be a dict, got {type(op).__name__}")
    body: dict[str, Any] = {}
    for key, value in op.items():
        if key == "vectors" and value is not None:
            continue
        body[str(key)] = value
    header: dict[str, Any] = {"seq": int(seq), "op": body}
    vector_bytes = b""
    vectors = op.get("vectors")
    if vectors is not None:
        arr = np.asarray(vectors, dtype=np.float32)
        arr = np.ascontiguousarray(arr, dtype=_VECTOR_DTYPE)
        header["vectors"] = {
            "shape": list(arr.shape),
            "dtype": "float32",
            "as": "ndarray" if isinstance(vectors, np.ndarray) else "list",
        }
        vector_bytes = arr.tobytes()
    try:
        header_bytes = json.dumps(
            header, default=_json_default, allow_nan=True
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"operation is not serialisable: {exc}") from exc
    return struct.pack("<I", len(header_bytes)) + header_bytes + vector_bytes


def decode_payload(payload: bytes) -> tuple[int, dict[str, Any]]:
    """Decode a payload produced by :func:`encode_payload`.

    Args:
        payload: Raw payload bytes.

    Returns:
        A tuple ``(seq, op)``.  ``op["vectors"]``, when present, is a
        ``float32`` :class:`numpy.ndarray`.

    Raises:
        ValueError: If the payload is malformed.
    """
    if len(payload) < 4:
        raise ValueError("payload is too short")
    (header_len,) = struct.unpack("<I", payload[:4])
    if header_len + 4 > len(payload):
        raise ValueError("payload header is truncated")
    try:
        header = json.loads(payload[4 : 4 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"payload header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict) or "seq" not in header or "op" not in header:
        raise ValueError("payload header is missing required keys")
    seq = int(header["seq"])
    body = header["op"]
    if not isinstance(body, dict):
        raise ValueError("payload operation must be a dict")
    op: dict[str, Any] = dict(body)
    vector_spec = header.get("vectors")
    if vector_spec:
        shape = tuple(int(n) for n in vector_spec["shape"])
        raw = payload[4 + header_len :]
        count = 1
        for dim in shape:
            count *= dim
        if len(raw) != count * _VECTOR_DTYPE.itemsize:
            raise ValueError("vector payload has the wrong length")
        arr = np.frombuffer(raw, dtype=_VECTOR_DTYPE).reshape(shape)
        vectors = np.ascontiguousarray(arr, dtype=np.float32)
        if vector_spec.get("as") == "list":
            op["vectors"] = vectors.tolist()
        else:
            op["vectors"] = vectors
    return seq, op


class WriteAheadLog:
    """An append-only log of operations with crash tolerant recovery.

    Args:
        path: Path of the log file.  Missing parent directories are created and
            a missing file is created empty.
        sync: When ``True`` (the default) every append is flushed and
            ``os.fsync``-ed before returning.

    Raises:
        ValueError: If ``path`` is empty.
    """

    def __init__(self, path: str | Path, sync: bool = True) -> None:
        """Open (or create) the log file (see the class docstring)."""
        if not isinstance(path, (str, Path)) or str(path) == "":
            raise ValueError("path must be a non-empty string or Path")
        self.path: Path = Path(path)
        self.sync: bool = bool(sync)
        self._last_seq: int = 0
        self._size: int = 0
        self._closed: bool = False
        if self.path.parent and not self.path.parent.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_bytes(b"")
        # An existing file may end with a torn record; cut it back before
        # anything else so that the next append starts on a clean boundary.
        self.truncate_corrupt_tail()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _check_open(self) -> None:
        """Raise when the log has been closed.

        Raises:
            ValueError: If :meth:`close` was called on this log.
        """
        if self._closed:
            raise ValueError("write-ahead log is closed")

    def _sync_handle(self, handle: BinaryIO) -> None:
        """Flush ``handle`` and, when ``sync`` is set, fsync it.

        Args:
            handle: Open file handle.
        """
        handle.flush()
        if self.sync:
            os.fsync(handle.fileno())

    # ------------------------------------------------------------------
    # writing
    # ------------------------------------------------------------------
    def append(self, op: dict) -> int:
        """Append one operation record.

        Args:
            op: Operation dictionary.  The value of ``"op"`` is ``"add"``,
                ``"upsert"`` or ``"delete"``; any additional JSON serialisable
                entries (plus an optional ``float32`` ``"vectors"`` array) are
                stored alongside it.

        Returns:
            The sequence number of the new record (starting at ``1``).

        Raises:
            ValueError: If ``op`` is not a mapping, cannot be serialised, or
                the log has been closed.
        """
        self._check_open()
        self._resync()
        seq = self._last_seq + 1
        payload = encode_payload(op, seq)
        frame = _HEADER.pack(len(payload), zlib.crc32(payload) & 0xFFFFFFFF)
        start = self._size
        try:
            with open(self.path, "ab") as handle:
                handle.write(frame)
                handle.write(payload)
                self._sync_handle(handle)
        except Exception:
            # Roll the partial record back so the log stays well formed.
            try:
                os.truncate(self.path, start)
            except OSError:  # pragma: no cover - best effort
                pass
            raise
        self._last_seq = seq
        self._size = start + _HEADER.size + len(payload)
        return seq

    def _resync(self) -> None:
        """Bring the cached sequence counter and size back in line with disk.

        The log keeps no file handle open, so another object (or a test) may
        have appended to, truncated or cut the tail of the file since the last
        operation.  Comparing the size catches that cheaply; only a mismatch
        triggers a full scan.
        """
        try:
            size = self.path.stat().st_size
        except OSError:  # pragma: no cover - file vanished
            size = 0
        if size == self._size:
            return
        with open(self.path, "rb") as handle:
            valid_end, last_seq = self._scan(handle)
        if valid_end != size:
            with open(self.path, "r+b") as handle:
                handle.truncate(valid_end)
                self._sync_handle(handle)
        if last_seq > self._last_seq:
            self._last_seq = last_seq
        self._size = valid_end

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------
    def replay(self, after_seq: int = 0) -> Iterator[tuple[int, dict]]:
        """Iterate over the records with a sequence number above ``after_seq``.

        Iteration stops silently at the first incomplete or corrupt record.

        Args:
            after_seq: Only yield records whose sequence number is greater
                than this value.

        Returns:
            An iterator of ``(seq, op)`` tuples in file order.
        """
        after = int(after_seq)

        def _iter() -> Iterator[tuple[int, dict]]:
            try:
                handle = open(self.path, "rb")
            except FileNotFoundError:  # pragma: no cover - defensively
                return
            with handle:
                while True:
                    head = handle.read(_HEADER.size)
                    if len(head) < _HEADER.size:
                        return
                    length, crc = _HEADER.unpack(head)
                    payload = handle.read(length)
                    if len(payload) < length:
                        return
                    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
                        return
                    try:
                        seq, op = decode_payload(payload)
                    except ValueError:
                        return
                    if seq > after:
                        yield seq, op

        return _iter()

    @staticmethod
    def _scan(handle: BinaryIO) -> tuple[int, int]:
        """Find the end of the last complete record.

        Args:
            handle: Open file handle.

        Returns:
            A tuple ``(valid_end, last_seq)`` where ``valid_end`` is the byte
            offset just after the last complete record and ``last_seq`` is its
            sequence number (``0`` when the log holds no complete record).
        """
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(0)
        valid_end = 0
        last_seq = 0
        while True:
            head = handle.read(_HEADER.size)
            if len(head) < _HEADER.size:
                break
            length, crc = _HEADER.unpack(head)
            if length > size:
                break
            payload = handle.read(length)
            if len(payload) < length:
                break
            if zlib.crc32(payload) & 0xFFFFFFFF != crc:
                break
            try:
                seq, _op = decode_payload(payload)
            except ValueError:
                break
            valid_end += _HEADER.size + length
            last_seq = seq
        return valid_end, last_seq

    def truncate_corrupt_tail(self) -> int:
        """Cut the file back to the last complete record.

        Returns:
            The number of bytes that were discarded.

        Raises:
            ValueError: If the log has been closed.
        """
        self._check_open()
        if not self.path.exists():  # pragma: no cover - defensive
            return 0
        with open(self.path, "rb") as handle:
            valid_end, last_seq = self._scan(handle)
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
        discarded = size - valid_end
        if discarded > 0:
            with open(self.path, "r+b") as handle:
                handle.truncate(valid_end)
                self._sync_handle(handle)
        if last_seq > self._last_seq:
            self._last_seq = last_seq
        self._size = valid_end
        return int(discarded)

    def reset(self) -> None:
        """Empty the log while keeping the sequence counter running.

        The next :meth:`append` continues after the last sequence number ever
        handed out, so sequence numbers stay unique across resets.

        Raises:
            ValueError: If the log has been closed.
        """
        self._check_open()
        with open(self.path, "wb") as handle:
            self._sync_handle(handle)
        self._size = 0

    # ------------------------------------------------------------------
    # properties / lifecycle
    # ------------------------------------------------------------------
    @property
    def last_seq(self) -> int:
        """The sequence number of the last complete record in the log."""
        return int(self._last_seq)

    def advance_to(self, seq: int) -> int:
        """Raise the sequence counter to at least ``seq``.

        Recovery uses this after loading a snapshot: the log has been emptied
        by :meth:`reset`, so without it the next record would reuse a sequence
        number that the snapshot already covers.

        Args:
            seq: Sequence number that must not be handed out again.

        Returns:
            The resulting last sequence number.
        """
        if int(seq) > self._last_seq:
            self._last_seq = int(seq)
        return self._last_seq

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has been called on this log."""
        return bool(self._closed)

    def close(self) -> None:
        """Release the log (idempotent).

        No file handle is held between operations, so this only marks the log
        as closed; further writes raise :class:`ValueError`.
        """
        self._closed = True

    def __enter__(self) -> "WriteAheadLog":
        """Enter a ``with`` block and return the log."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close the log when leaving a ``with`` block."""
        self.close()

    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"WriteAheadLog(path={str(self.path)!r}, sync={self.sync!r}, "
            f"last_seq={self._last_seq})"
        )
