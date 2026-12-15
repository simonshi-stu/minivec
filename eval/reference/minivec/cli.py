"""Command line interface."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(prog="minivec", description="MiniVec vector database")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="start the HTTP server")
    serve.add_argument("--path", default=None)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    info = sub.add_parser("info", help="print collection information")
    info.add_argument("--path", required=True)

    bench = sub.add_parser("bench", help="run a benchmark")
    bench.add_argument("--n", type=int, default=2000)
    bench.add_argument("--dim", type=int, default=32)
    bench.add_argument("--index", default="hnsw")
    bench.add_argument("--out", default=None)

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    if args.command is None:
        parser.print_help()
        return 2

    if args.command == "serve":
        import uvicorn

        from .server import create_app
        uvicorn.run(create_app(args.path), host=args.host, port=args.port)
        return 0
    if args.command == "info":
        from .db import Database
        with Database(args.path) as db:
            print(json.dumps([db.get_collection(n).info() for n in db.list_collections()], indent=2))
        return 0
    from .bench import run_benchmark
    try:
        report = run_benchmark(args.index, args.n, args.dim)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
