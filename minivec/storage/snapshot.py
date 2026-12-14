"""Atomic snapshot storage: numpy arrays plus a JSON metadata sidecar.

A snapshot directory holds two committed files::

    snapshot.npz    the arrays (state dict of the index, id maps, ...)
    snapshot.json   the metadata, including ``wal_seq``

Both are written through :func:`_atomic_write` (temporary file, ``fsync``,
:func:`os.replace`), so a crash never leaves a half written file behind.  The
commit point is ``snapshot.json``: it records the SHA-256 of the committed
``snapshot.npz``, and the previously committed arrays are kept in
``snapshot.npz.prev`` until the metadata has been replaced.  A reader that
finds a mismatching hash rolls back to ``snapshot.npz.prev``, which means a
crash in the middle of a save always leaves a complete, self consistent
snapshot behind (the old one or the new one).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "NPZ_FILENAME",
    "META_FILENAME",
    "PREV_FILENAME",
    "_atomic_write",
    "save_snapshot",
    "load_snapshot",
]

#: Name of the array file inside a snapshot directory.
NPZ_FILENAME = "snapshot.npz"

#: Name of the metadata file inside a snapshot directory.
META_FILENAME = "snapshot.json"

#: Backup of the last committed array file, kept only while a save is running.
PREV_FILENAME = "snapshot.npz.prev"

#: Suffix of every temporary file written by :func:`_atomic_write`.
TMP_SUFFIX = ".tmp"

#: Key used inside the metadata file to store the array file checksum.
_SHA_KEY = "__minivec_npz_sha256__"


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


def _atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically.

    The bytes are written to a sibling temporary file, flushed and
    ``fsync``-ed, and only then moved into place with :func:`os.replace`.  A
    crash at any point leaves the previous file untouched.

    Args:
        path: Destination file.
        data: Bytes to write.

    Raises:
        OSError: If the file cannot be written.
    """
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + TMP_SUFFIX)
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)
    _sync_directory(target.parent)


def _sync_directory(directory: Path) -> None:
    """Best effort ``fsync`` of a directory so the rename is durable.

    Args:
        directory: Directory to flush.  Errors are ignored because not every
            platform allows a directory to be opened for syncing.
    """
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - platform dependent
        pass
    finally:
        os.close(fd)


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """Serialise a mapping of arrays into the bytes of an ``.npz`` file.

    Args:
        arrays: Mapping of name to array-like.

    Returns:
        The bytes of a zip archive readable by :func:`numpy.load`.

    Raises:
        ValueError: If a value cannot be stored without pickle.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as archive:
        for name, value in arrays.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"array names must be non-empty strings: {name!r}")
            arr = np.asanyarray(value)
            if arr.dtype == object:
                raise ValueError(
                    f"array {name!r} has dtype object, which cannot be stored"
                )
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            with archive.open(info, "w") as handle:
                np.lib.format.write_array(handle, arr, allow_pickle=False)
    return buffer.getvalue()


def _read_npz_bytes(data: bytes) -> dict[str, np.ndarray]:
    """Read the arrays out of the bytes of an ``.npz`` file.

    Args:
        data: Bytes previously produced by :func:`_npz_bytes`.

    Returns:
        A dictionary mapping each stored name to its array.

    Raises:
        ValueError: If the archive is malformed.
    """
    out: dict[str, np.ndarray] = {}
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            for key in archive.files:
                out[key] = np.asarray(archive[key])
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        raise ValueError(f"snapshot arrays are unreadable: {exc}") from exc
    return out


def _cleanup_temp_files(directory: Path) -> list[Path]:
    """Remove leftover temporary files from an interrupted save.

    Args:
        directory: Snapshot directory.

    Returns:
        The list of paths that were removed.
    """
    removed: list[Path] = []
    try:
        candidates = sorted(directory.glob("*" + TMP_SUFFIX))
    except OSError:  # pragma: no cover - directory vanished
        return removed
    for path in candidates:
        try:
            path.unlink()
            removed.append(path)
        except OSError:  # pragma: no cover - best effort
            pass
    return removed


def save_snapshot(
    dir_: Path, arrays: dict[str, np.ndarray], meta: dict
) -> None:
    """Atomically write a snapshot.

    Args:
        dir_: Directory holding the snapshot files (created when missing).
        arrays: Mapping of name to array-like; stored in ``snapshot.npz``.
        meta: JSON serialisable metadata stored in ``snapshot.json``.  It
            should carry the key ``wal_seq``, the last write-ahead log
            sequence number included in the snapshot.

    Raises:
        ValueError: If ``arrays`` or ``meta`` cannot be serialised.
        OSError: If the files cannot be written.
    """
    directory = Path(dir_)
    directory.mkdir(parents=True, exist_ok=True)
    npz_path = directory / NPZ_FILENAME
    json_path = directory / META_FILENAME
    prev_path = directory / PREV_FILENAME

    if not isinstance(meta, dict):
        raise ValueError(f"meta must be a dict, got {type(meta).__name__}")
    npz_bytes = _npz_bytes(arrays)
    checksum = hashlib.sha256(npz_bytes).hexdigest()
    payload_meta: dict[str, Any] = {
        key: value for key, value in meta.items() if key != _SHA_KEY
    }
    payload_meta[_SHA_KEY] = checksum
    try:
        json_bytes = json.dumps(
            payload_meta, default=_json_default, ensure_ascii=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"snapshot metadata is not serialisable: {exc}") from exc

    # Keep the currently committed arrays around so that a crash between the
    # two replaces below can be rolled back to the previous complete snapshot.
    if npz_path.is_file() and json_path.is_file():
        current_sha = _committed_checksum(json_path)
        if current_sha is not None:
            try:
                current = npz_path.read_bytes()
            except OSError:  # pragma: no cover - unreadable file
                current = b""
            if hashlib.sha256(current).hexdigest() == current_sha:
                _atomic_write(prev_path, current)

    _atomic_write(npz_path, npz_bytes)
    _atomic_write(json_path, json_bytes)
    # Commit complete: the rollback copy and any stale temp files are garbage.
    try:
        if prev_path.is_file():
            prev_path.unlink()
    except OSError:  # pragma: no cover - best effort
        pass
    _cleanup_temp_files(directory)


def _committed_checksum(json_path: Path) -> str | None:
    """Return the array checksum stored in a committed metadata file.

    Args:
        json_path: Path of ``snapshot.json``.

    Returns:
        The stored SHA-256 hex digest, or ``None`` when the file is missing,
        unreadable or was not written by this module.
    """
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    value = raw.get(_SHA_KEY)
    return value if isinstance(value, str) else None


def load_snapshot(
    dir_: Path,
) -> tuple[dict[str, np.ndarray], dict] | None:
    """Load a snapshot from a directory.

    Leftover temporary files from an interrupted save are ignored and removed.
    When a crash happened between replacing the array file and replacing the
    metadata file, the previously committed array file is used instead, so the
    returned pair is always self consistent (either the old or the new
    snapshot).

    Args:
        dir_: Snapshot directory.

    Returns:
        A tuple ``(arrays, meta)``, or ``None`` when the directory holds no
        usable snapshot.

    Raises:
        OSError: If the directory cannot be read.
    """
    directory = Path(dir_)
    if not directory.is_dir():
        return None
    _cleanup_temp_files(directory)
    json_path = directory / META_FILENAME
    npz_path = directory / NPZ_FILENAME
    if not json_path.is_file():
        return None
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    meta = dict(raw)
    expected = meta.pop(_SHA_KEY, None)

    arrays: dict[str, np.ndarray] | None = None
    if npz_path.is_file():
        arrays = _load_arrays_if_matching(npz_path, expected)
    if arrays is None:
        arrays = _load_arrays_if_matching(directory / PREV_FILENAME, expected)
    if arrays is None:
        return None
    return arrays, meta


def _load_arrays_if_matching(
    path: Path, expected_sha: str | None
) -> dict[str, np.ndarray] | None:
    """Read an array file when it matches the expected checksum.

    Args:
        path: Candidate array file.
        expected_sha: SHA-256 hex digest recorded in the metadata, or ``None``
            when the metadata did not record one.

    Returns:
        The arrays, or ``None`` when the file is missing, unreadable or does
        not match the checksum.
    """
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if expected_sha is not None:
        if hashlib.sha256(data).hexdigest() != expected_sha:
            return None
    try:
        return _read_npz_bytes(data)
    except ValueError:
        return None
