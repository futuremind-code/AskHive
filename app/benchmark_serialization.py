"""JSON-safe serialization for Ask Hive benchmark run reports."""

import copy
import json

from app.benchmark_runner import BenchmarkRunReport


def _check_to_dict(check):
    return {
        "name": check.name,
        "passed": check.passed,
        "expected": copy.deepcopy(check.expected),
        "actual": copy.deepcopy(check.actual),
    }


def _result_to_dict(result):
    return {
        "case_id": result.case_id,
        "category": result.category,
        "suite": result.suite,
        "latency_seconds": float(
            result.latency_seconds
        ),
        "response": copy.deepcopy(result.response),
        "checks": [
            _check_to_dict(check)
            for check in result.checks
        ],
        "error": result.error,
        "passed": result.passed,
    }


def _category_to_dict(category):
    return {
        "total": category.total,
        "passed": category.passed,
        "failed": category.failed,
        "execution_errors": category.execution_errors,
        "pass_rate": float(category.pass_rate),
    }


def _latency_to_dict(latency):
    return {
        "count": latency.count,
        "mean": float(latency.mean),
        "median": float(latency.median),
        "minimum": float(latency.minimum),
        "maximum": float(latency.maximum),
    }


def _summary_to_dict(summary):
    return {
        "total": summary.total,
        "passed": summary.passed,
        "failed": summary.failed,
        "execution_errors": summary.execution_errors,
        "pass_rate": float(summary.pass_rate),
        "categories": {
            name: _category_to_dict(category)
            for name, category in summary.categories.items()
        },
        "latency": _latency_to_dict(
            summary.latency
        ),
    }


def report_to_dict(report):
    """
    Convert a benchmark report into an independent JSON-safe structure.
    """

    if not isinstance(report, BenchmarkRunReport):
        raise ValueError(
            "Expected a BenchmarkRunReport."
        )

    return {
        "run_id": report.run_id,
        "benchmark_version": report.benchmark_version,
        "schema_version": report.schema_version,
        "git_commit": report.git_commit,
        "model_identifier": report.model_identifier,
        "started_at": report.started_at,
        "finished_at": report.finished_at,
        "case_count": report.case_count,
        "results": [
            _result_to_dict(result)
            for result in report.results
        ],
        "summary": _summary_to_dict(
            report.summary
        ),
    }


def report_to_json(report):
    """
    Serialize a benchmark report as deterministic UTF-8-friendly JSON.
    """

    if not isinstance(report, BenchmarkRunReport):
        raise ValueError(
            "Expected a BenchmarkRunReport."
        )

    return json.dumps(
        report_to_dict(report),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    )
