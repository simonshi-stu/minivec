"""Verify the M6 packaging deliverables (README length, pyproject entry point)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    print("README chars:", len(readme))
    for needle in ("HNSW", "IVF-PQ", "WAL", "快照", "recall", "Flat"):
        print(f"  mentions {needle}: {needle in readme}")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    print("pyproject has script entry:", 'minivec = "minivec.cli:main"' in pyproject)
    print("pyproject mentions forbidden deps:",
          [d for d in ("faiss", "hnswlib", "annoy", "scikit-learn", "scipy")
           if re.search(rf"\b{d}\b", pyproject + readme)])
    report = {
        "build_seconds": 1.0,
        "recall": 1.0,
        "avg_distance_computations": 1.0,
        "qps": 1.0,
        "latency_ms": {"p50": 1.0, "p95": 1.0, "p99": 1.0},
    }
    print("json ok:", bool(json.dumps(report)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
