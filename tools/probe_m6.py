"""Sanity check of the CLI bench subcommand for all three index types."""
from __future__ import annotations

import json

from minivec.cli import main


def main_() -> int:
    for index_type, n, dim in (("flat", 150, 8), ("hnsw", 150, 8), ("ivfpq", 300, 8)):
        code = main(["bench", "--n", str(n), "--dim", str(dim), "--index", index_type,
                     "--queries", "5", "--k", "3"])
        print(index_type, "exit:", code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
