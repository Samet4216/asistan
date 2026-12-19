"""Evaluation metrics and benchmark suite for custom Transformers (Milestone B5)."""

from neural_network.evaluation.benchmark import (
    BenchmarkCase,
    BenchmarkCaseResult,
    BenchmarkReport,
    run_benchmark,
)
from neural_network.evaluation.metrics import PerplexityReport, compute_perplexity

__all__ = [
    "BenchmarkCase",
    "BenchmarkCaseResult",
    "BenchmarkReport",
    "PerplexityReport",
    "compute_perplexity",
    "run_benchmark",
]
