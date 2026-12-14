"""Benchmark helpers for MiniVec.

The package bundles three modules:

``datasets``
    Synthetic clustered data and brute-force ground truth.
``metrics``
    Recall and latency statistics.
``run``
    The :func:`~minivec.bench.run.run_benchmark` entry point and the
    :func:`~minivec.bench.run.sweep` parameter sweep.

Every benchmark uses the ``"l2"`` metric so that results are comparable
between index types.
"""

from __future__ import annotations

from .datasets import ground_truth, make_clustered
from .metrics import latency_percentiles, recall_at_k
from .run import run_benchmark, sweep

__all__ = [
    "ground_truth",
    "make_clustered",
    "latency_percentiles",
    "recall_at_k",
    "run_benchmark",
    "sweep",
]
