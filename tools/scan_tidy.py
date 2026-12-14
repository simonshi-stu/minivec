"""Scan the package for leftovers: debug prints, TODO markers, long lines."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "minivec"


def main() -> int:
    issues = 0
    for path in sorted(ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") and any(
                word in stripped.upper() for word in ("TODO", "FIXME", "XXX", "HACK")
            ):
                print(f"{path.relative_to(ROOT.parent)}:{lineno}: marker: {stripped}")
                issues += 1
            if len(line) > 100:
                print(f"{path.relative_to(ROOT.parent)}:{lineno}: long line ({len(line)})")
                issues += 1
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                print(f"{path.relative_to(ROOT.parent)}:{node.lineno}: print() call")
                issues += 1
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                "breakpoint",
                "set_trace",
            ):
                print(f"{path.relative_to(ROOT.parent)}:{node.lineno}: debugger call")
                issues += 1
    print("issues:", issues)
    return 0 if issues == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
