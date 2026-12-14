"""Durable storage helpers: a write-ahead log and atomic snapshots.

The storage layer only deals with bytes: it knows nothing about vectors,
collections or metadata semantics.  :class:`WriteAheadLog` appends checksummed
records and tolerates a torn tail; :func:`save_snapshot` /
:func:`load_snapshot` store a set of numpy arrays plus a JSON sidecar
atomically.
"""

from __future__ import annotations

from .snapshot import _atomic_write, load_snapshot, save_snapshot
from .wal import WriteAheadLog, decode_payload, encode_payload

__all__ = [
    "WriteAheadLog",
    "encode_payload",
    "decode_payload",
    "save_snapshot",
    "load_snapshot",
    "_atomic_write",
]
