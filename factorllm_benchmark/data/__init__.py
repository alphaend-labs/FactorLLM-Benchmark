"""Benchmark data loaders."""

from .easy import load_easy_benchmark
from .hard import load_hard_benchmark
from .medium import load_medium_benchmark

__all__ = ["load_easy_benchmark", "load_medium_benchmark", "load_hard_benchmark"]
