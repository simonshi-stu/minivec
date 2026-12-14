"""Report imported names that are never used inside their module."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "minivec"


def main() -> int:
    total = 0
    for path in sorted(ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        imported: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    imported[name] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                for alias in node.names:
                    name = alias.asname or alias.name
                    imported[name] = node.lineno
        used: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                pass
        # names appearing as attribute bases are ast.Name too, so `used` is enough
        # plus names referenced in string annotations / __all__
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for token in node.value.replace("[", " ").replace("]", " ").replace(",", " ").replace("|", " ").split():
                    used.add(token.strip("'\""))
        for name in sorted(imported):
            if name not in used:
                print(f"{path.relative_to(ROOT.parent)}:{imported[name]}: unused import {name}")
                total += 1
    print("unused imports:", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
