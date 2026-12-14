"""Database: manages a directory of collections.

A :class:`Database` is a thin registry on top of :class:`~minivec.collection.Collection`.
Each collection lives in its own sub-directory named after the collection, so
``path`` is optional: ``Database()`` keeps everything in memory.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .collection import Collection, validate_collection_name

__all__ = ["Database"]

#: Name of the per-collection configuration file inside a collection directory.
CONFIG_FILENAME = "config.json"


class Database:
    """A collection of named :class:`~minivec.collection.Collection` objects.

    Args:
        path: Optional directory holding the collections.  When given, all
            existing collections found in the directory are opened.  ``None``
            keeps every collection in memory.

    Raises:
        ValueError: If ``path`` is not ``None`` and cannot be used as a
            directory.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._path: Path | None = Path(path) if path is not None else None
        self._collections: dict[str, Collection] = {}
        if self._path is not None:
            self._path.mkdir(parents=True, exist_ok=True)
            self._open_existing()

    # ------------------------------------------------------------------
    # startup
    # ------------------------------------------------------------------
    def _open_existing(self) -> None:
        """Open every collection directory found under the database path.

        A directory is treated as a collection when it contains the
        configuration file written by :class:`~minivec.collection.Collection`.
        """
        if self._path is None:
            return
        for child in sorted(self._path.iterdir()):
            if not child.is_dir():
                continue
            if not (child / CONFIG_FILENAME).is_file():
                continue
            collection = Collection.open(child)
            self._collections[collection.name] = collection

    # ------------------------------------------------------------------
    # collection management
    # ------------------------------------------------------------------
    def create_collection(
        self,
        name: str,
        dim: int,
        metric: str = "l2",
        index_type: str = "flat",
        index_params: dict | None = None,
        exist_ok: bool = False,
    ) -> Collection:
        """Create (or fetch) a collection.

        Args:
            name: Collection name, ``^[A-Za-z0-9_-]{1,64}$``.
            dim: Vector dimensionality.
            metric: Distance metric (``"l2"``, ``"ip"`` or ``"cosine"``).
            index_type: One of ``"flat"``, ``"hnsw"``, ``"ivfpq"``.
            index_params: Extra keyword arguments forwarded to the index.
            exist_ok: Return the existing collection instead of raising when
                the name is already taken.

        Returns:
            The new (or existing) :class:`~minivec.collection.Collection`.

        Raises:
            ValueError: If the name or any other argument is invalid, or the
                collection already exists and ``exist_ok`` is ``False``.
        """
        validate_collection_name(name)
        existing = self._collections.get(name)
        if existing is not None:
            if exist_ok:
                return existing
            raise ValueError(f"collection already exists: {name!r}")
        path = self._path / name if self._path is not None else None
        collection = Collection(
            name=name,
            dim=dim,
            metric=metric,
            index_type=index_type,
            index_params=index_params,
            path=path,
        )
        self._collections[name] = collection
        return collection

    def get_collection(self, name: str) -> Collection:
        """Return a collection by name.

        Args:
            name: Collection name.

        Returns:
            The :class:`~minivec.collection.Collection`.

        Raises:
            KeyError: If no collection with that name exists.
        """
        try:
            return self._collections[name]
        except (KeyError, TypeError):
            raise KeyError(f"collection not found: {name!r}") from None

    def list_collections(self) -> list[str]:
        """List the collection names in alphabetical order.

        Returns:
            A sorted list of collection names.
        """
        return sorted(self._collections)

    def drop_collection(self, name: str) -> None:
        """Close and delete a collection.

        Args:
            name: Collection name.

        Raises:
            KeyError: If no collection with that name exists.
        """
        collection = self.get_collection(name)
        collection.close()
        self._collections.pop(name, None)
        path = collection.path
        if path is not None and path.exists():
            shutil.rmtree(path, ignore_errors=True)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Close every open collection."""
        for collection in list(self._collections.values()):
            collection.close()

    def __enter__(self) -> "Database":
        """Enter a ``with`` block and return the database."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close the database when leaving a ``with`` block."""
        self.close()

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def __contains__(self, name: object) -> bool:
        """Return whether a collection with that name exists.

        Args:
            name: Candidate collection name.

        Returns:
            ``True`` if the collection exists.
        """
        return isinstance(name, str) and name in self._collections

    def __len__(self) -> int:
        """Return the number of collections."""
        return len(self._collections)

    def __repr__(self) -> str:
        """Return a readable representation."""
        return (
            f"Database(path={str(self._path) if self._path else None!r}, "
            f"collections={sorted(self._collections)!r})"
        )
