"""A read/write lock with writer preference.

Readers may run concurrently with each other, writers run alone.  When a
writer is waiting, newly arriving readers queue up behind it so that a steady
stream of reads cannot starve the writers.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["RWLock"]


class RWLock:
    """A reentrant-free read/write lock with writer priority.

    Use it through the :meth:`read` and :meth:`write` context managers::

        lock = RWLock()
        with lock.read():
            ...
        with lock.write():
            ...

    The lock is not reentrant: a thread that already holds the write lock must
    not acquire it again, and a thread holding a read lock must not ask for the
    write lock.
    """

    def __init__(self) -> None:
        """Create an unlocked reader/writer lock."""
        self._cond = threading.Condition(threading.Lock())
        self._readers: int = 0
        self._writer: bool = False
        self._waiting_writers: int = 0

    @contextmanager
    def read(self) -> Iterator[None]:
        """Hold the lock for reading.

        Yields:
            ``None`` once the read lock is held.
        """
        with self._cond:
            while self._writer or self._waiting_writers > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        """Hold the lock exclusively.

        Yields:
            ``None`` once the write lock is held.
        """
        with self._cond:
            self._waiting_writers += 1
            try:
                while self._writer or self._readers > 0:
                    self._cond.wait()
            finally:
                self._waiting_writers -= 1
            self._writer = True
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()

    def __repr__(self) -> str:
        """Return a readable representation of the lock state."""
        return (
            f"RWLock(readers={self._readers}, writer={self._writer}, "
            f"waiting_writers={self._waiting_writers})"
        )


