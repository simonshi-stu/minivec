"""Check that every public class/function in the M4 modules is documented."""

from __future__ import annotations

import ast
import inspect
import io
from pathlib import Path

MODULES = [
    "minivec/index/kmeans.py",
    "minivec/index/pq.py",
    "minivec/index/ivfpq.py",
]

problems: list[str] = []
for name in MODULES:
    tree = ast.parse(Path(name).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("_") and node.name != "__init__":
                continue
            if ast.get_docstring(node) is None:
                problems.append(f"{name}:{node.lineno} {node.name} has no docstring")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                    if arg.arg in ("self", "cls"):
                        continue
                    if arg.annotation is None:
                        problems.append(
                            f"{name}:{node.lineno} {node.name}({arg.arg}) lacks annotation"
                        )
                if node.returns is None:
                    problems.append(f"{name}:{node.lineno} {node.name} lacks return annotation")

# runtime check of the public API
import minivec  # noqa: E402
from minivec.index import ivfpq, kmeans, pq  # noqa: E402

for module in (kmeans, pq, ivfpq):
    for attr in module.__all__:
        obj = getattr(module, attr)
        assert inspect.getdoc(obj), f"{attr} has no docstring"

print("problems:", problems or "none")
