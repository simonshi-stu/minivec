"""Small environment probe used during development (kept for convenience)."""
from __future__ import annotations

import sys


def main() -> int:
    print("python", sys.version)
    for name in ("numpy", "fastapi", "starlette", "pydantic", "httpx", "uvicorn", "pytest"):
        try:
            mod = __import__(name)
        except Exception as exc:  # pragma: no cover
            print(name, "MISSING", exc)
            continue
        print(name, getattr(mod, "__version__", "?"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
