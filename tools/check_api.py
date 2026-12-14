"""Print the public API surface of every module for a manual spec cross-check."""
from __future__ import annotations

import importlib
import inspect

MODULES = [
    "minivec",
    "minivec.distance",
    "minivec.topk",
    "minivec.filter",
    "minivec.index",
    "minivec.index.base",
    "minivec.index.flat",
    "minivec.index.hnsw",
    "minivec.index.kmeans",
    "minivec.index.pq",
    "minivec.index.ivfpq",
    "minivec.storage.wal",
    "minivec.storage.snapshot",
    "minivec.collection",
    "minivec.db",
    "minivec.cli",
    "minivec.server.rwlock",
    "minivec.server.schemas",
    "minivec.server.app",
    "minivec.bench.datasets",
    "minivec.bench.metrics",
    "minivec.bench.run",
    "minivec.bench",
]


def main() -> int:
    missing_doc: list[str] = []
    for name in MODULES:
        mod = importlib.import_module(name)
        print(f"== {name}")
        names = getattr(mod, "__all__", None)
        if names is None:
            names = [n for n in vars(mod) if not n.startswith("_")]
        for attr in names:
            obj = getattr(mod, attr, None)
            if obj is None:
                continue
            if inspect.isfunction(obj):
                print(f"   {attr}{inspect.signature(obj)}")
                if not (obj.__doc__ or "").strip():
                    missing_doc.append(f"{name}.{attr}")
            elif inspect.isclass(obj):
                print(f"   class {attr}{inspect.signature(obj.__init__)}")
                if not (obj.__doc__ or "").strip():
                    missing_doc.append(f"{name}.{attr}")
                for mname, member in vars(obj).items():
                    if mname.startswith("_") and mname != "__init__":
                        continue
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if inspect.isfunction(member):
                        print(f"       {mname}{inspect.signature(member)}")
                        if not (member.__doc__ or "").strip():
                            missing_doc.append(f"{name}.{attr}.{mname}")
                    elif isinstance(member, property):
                        print(f"       {mname} (property)")
                        if not (member.__doc__ or "").strip():
                            missing_doc.append(f"{name}.{attr}.{mname}")
    print("\nMISSING DOCSTRINGS:", missing_doc or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
