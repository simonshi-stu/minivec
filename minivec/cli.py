"""Command line interface for MiniVec.

Three sub-commands are available::

    minivec serve --path DIR --host H --port P
    minivec info --path DIR
    minivec bench --n N --dim D --index TYPE --out FILE

``main`` uses :mod:`argparse` and returns a process exit code instead of
calling :func:`sys.exit` itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the ``minivec`` command.

    Returns:
        The configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="minivec",
        description="MiniVec: a small from-scratch vector database.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    serve = sub.add_parser("serve", help="start the HTTP service")
    serve.add_argument(
        "--path",
        required=True,
        help="directory holding the collections",
    )
    serve.add_argument("--host", default="127.0.0.1", help="bind address")
    serve.add_argument("--port", type=int, default=8000, help="bind port")

    info = sub.add_parser("info", help="print the collections of a directory")
    info.add_argument(
        "--path",
        required=True,
        help="directory holding the collections",
    )

    bench = sub.add_parser("bench", help="run a benchmark and print JSON")
    bench.add_argument("--n", type=int, default=1000, help="number of vectors")
    bench.add_argument("--dim", type=int, default=32, help="dimensionality")
    bench.add_argument(
        "--index",
        default="flat",
        help="index type: flat, hnsw or ivfpq",
    )
    bench.add_argument(
        "--out",
        default=None,
        help="file to write the JSON report to (default: stdout)",
    )
    bench.add_argument(
        "--queries", type=int, default=200, help="number of query vectors"
    )
    bench.add_argument("--k", type=int, default=10, help="number of neighbours")
    bench.add_argument("--seed", type=int, default=0, help="random seed")
    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    """Start the HTTP service.

    Args:
        args: Parsed arguments (``path``, ``host`` and ``port``).

    Returns:
        ``0`` when the server stopped normally.
    """
    import uvicorn

    from .server.app import create_app

    app = create_app(args.path)
    uvicorn.run(app, host=args.host, port=int(args.port))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    """Print a summary of every collection stored in a directory.

    The collections are opened without flushing them back, so ``info`` is
    read-only.

    Args:
        args: Parsed arguments (``path``).

    Returns:
        ``0`` on success.
    """
    from .db import Database

    directory = Path(args.path)
    if not directory.is_dir():
        print(json.dumps({"collections": []}))
        return 0
    database = Database(directory)
    collections: list[dict[str, Any]] = [
        database.get_collection(name).info()
        for name in database.list_collections()
    ]
    print(json.dumps({"collections": collections}, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    """Run a benchmark and print or write its JSON report.

    Args:
        args: Parsed arguments (``n``, ``dim``, ``index``, ``out``, ...).

    Returns:
        ``0`` on success, ``1`` when the benchmark entry point is unavailable.
    """
    try:
        from .bench.run import run_benchmark
    except ImportError as exc:  # pragma: no cover - bench lands in M6
        print(f"benchmark support is unavailable: {exc}", file=sys.stderr)
        return 1
    report = run_benchmark(
        index_type=args.index,
        n=int(args.n),
        dim=int(args.dim),
        n_queries=int(args.queries),
        k=int(args.k),
        seed=int(args.seed),
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        if out.parent and not out.parent.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface.

    Args:
        argv: Argument list without the program name.  ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        The process exit code: ``0`` on success, ``2`` when no command was
        given, ``1`` for an unsupported benchmark.
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command is None:
        parser.print_help()
        return 2
    handlers = {
        "serve": _cmd_serve,
        "info": _cmd_info,
        "bench": _cmd_bench,
    }
    handler = handlers.get(args.command)
    if handler is None:  # pragma: no cover - argparse rejects unknown commands
        parser.print_help()
        return 2
    return int(handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
