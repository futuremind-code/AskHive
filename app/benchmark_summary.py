"""Deterministic aggregation for Ask Hive benchmark results."""

import math
import statistics
from dataclasses import dataclass

from app.benchmark_contract import BenchmarkResult


@dataclass(frozen=True)
class CategorySummary:
    total: int
    passed: int
    failed: int
    execution_errors: int
    pass_rate: float


@dataclass(frozen=True)
class LatencySummary:
    count: int
    mean: float
    median: float
    minimum: float
    maximum: float


@dataclass(frozen=True)
class BenchmarkSummary:
    total: int
    passed: int
    failed: int
    execution_errors: int
    pass_rate: float
    categories: dict[str, CategorySummary]
    latency: LatencySummary


def _validate_results(results):
    if not isinstance(results, (list, tuple)):
        raise ValueError(
            "Benchmark results must be a list or tuple."
        )

    if not results:
        raise ValueError(
            "Benchmark results must not be empty."
        )

    for result in results:
        if not isinstance(result, BenchmarkResult):
            raise ValueError(
                "Benchmark results must contain only "
                "BenchmarkResult objects."
            )

        latency = result.latency_seconds

        # bool is intentionally rejected even though bool subclasses int.
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
        ):
            raise ValueError(
                "Benchmark latency must be numeric."
            )

        if not math.isfinite(latency):
            raise ValueError(
                "Benchmark latency must be finite."
            )

        if latency < 0:
            raise ValueError(
                "Benchmark latency must not be negative."
            )


def _category_summary(results):
    grouped = {}

    for result in results:
        grouped.setdefault(
            result.category,
            [],
        ).append(result)

    summaries = {}

    for category in sorted(grouped):
        items = grouped[category]

        total = len(items)
        passed = sum(
            1
            for item in items
            if item.passed
        )
        failed = total - passed
        execution_errors = sum(
            1
            for item in items
            if item.error is not None
        )

        summaries[category] = CategorySummary(
            total=total,
            passed=passed,
            failed=failed,
            execution_errors=execution_errors,
            pass_rate=passed / total,
        )

    return summaries


def summarize_results(results):
    """
    Derive capability and performance metrics from benchmark results.

    Execution errors remain failures. Latency is measured independently
    and includes successful, failed, and errored target executions.
    """

    _validate_results(results)

    total = len(results)
    passed = sum(
        1
        for result in results
        if result.passed
    )
    failed = total - passed
    execution_errors = sum(
        1
        for result in results
        if result.error is not None
    )

    latencies = [
        float(result.latency_seconds)
        for result in results
    ]

    return BenchmarkSummary(
        total=total,
        passed=passed,
        failed=failed,
        execution_errors=execution_errors,
        pass_rate=passed / total,
        categories=_category_summary(results),
        latency=LatencySummary(
            count=len(latencies),
            mean=float(statistics.fmean(latencies)),
            median=float(statistics.median(latencies)),
            minimum=min(latencies),
            maximum=max(latencies),
        ),
    )
