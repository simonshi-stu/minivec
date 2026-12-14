"""Check docstrings and annotations of every public function/class in the package."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "minivec"


def main() -> int:
    problems: list[str] = []
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT.parent)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith("_") and node.name != "__init__":
                    continue
                if ast.get_docstring(node) is None:
                    problems.append(f"{rel}:{node.lineno} {node.name} has no docstring")
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = node.args
                    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                        if arg.arg in ("self", "cls"):
                            continue
                        if arg.annotation is None:
                            problems.append(
                                f"{rel}:{node.lineno} {node.name}({arg.arg}) lacks annotation"
                            )
                    if node.returns is None:
                        problems.append(
                            f"{rel}:{node.lineno} {node.name} lacks return annotation"
                        )
                    if args.vararg is not None and args.vararg.annotation is None:
                        problems.append(f"{rel}:{node.lineno} {node.name} *args unannotated")
                    if args.kwarg is not None and args.kwarg.annotation is None:
                        problems.append(f"{rel}:{node.lineno} {node.name} **kwargs unannotated")
    print("problems:", len(problems))
    for line in problems:
        print("  ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
