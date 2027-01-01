"""Curated benchmark ODE models and realistic PDF generator."""

from reprolab.benchmarks.catalog import (
    BENCHMARK_IDS,
    generate_benchmark_pdf,
    get_benchmark_model,
    list_benchmarks,
)

__all__ = [
    "BENCHMARK_IDS",
    "list_benchmarks",
    "get_benchmark_model",
    "generate_benchmark_pdf",
]
