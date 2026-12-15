"""Database: a directory of collections."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from .collection import Collection

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class Database:
    """Owns a set of named collections, optionally persisted under a directory."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._collections: dict[str, Collection] = {}
        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            for sub in sorted(self.path.iterdir()):
                if sub.is_dir() and (sub / "config.json").exists():
                    self._collections[sub.name] = Collection.open(sub)

    def create_collection(self, name: str, dim: int, metric: str = "l2", index_type: str = "flat",
                          index_params: dict | None = None, exist_ok: bool = False) -> Collection:
        """Create a collection, or return the existing one when exist_ok is set."""
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"invalid collection name: {name!r}")
        if name in self._collections:
            if exist_ok:
                return self._collections[name]
            raise ValueError(f"collection already exists: {name}")
        path = self.path / name if self.path is not None else None
        col = Collection(name, dim, metric, index_type, index_params, path)
        self._collections[name] = col
        return col

    def get_collection(self, name: str) -> Collection:
        """Look up a collection by name."""
        if name not in self._collections:
            raise KeyError(f"no such collection: {name}")
        return self._collections[name]

    def list_collections(self) -> list[str]:
        """Collection names in alphabetical order."""
        return sorted(self._collections)

    def drop_collection(self, name: str) -> None:
        """Close a collection and delete its files."""
        col = self.get_collection(name)
        col.close()
        del self._collections[name]
        if col.path is not None:
            shutil.rmtree(col.path, ignore_errors=True)

    def close(self) -> None:
        """Close every collection."""
        for col in self._collections.values():
            col.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
