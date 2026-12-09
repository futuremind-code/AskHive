"""Deterministic evaluation for Ask Hive benchmark results."""

from app.benchmark_contract import (
    BenchmarkCase,
    BenchmarkCheck,
    BenchmarkResult,
)


def _contains(answer, phrase):
    return phrase.casefold() in answer.casefold()


def evaluate_response(
    case: BenchmarkCase,
    response,
    *,
    latency_seconds,
):
    """
    Evaluate one Ask Hive response against a benchmark case.

    Only expectations explicitly defined by the case are scored.
    """

    if not isinstance(response, dict):
        return BenchmarkResult(
            case_id=case.case_id,
            category=case.category,
            suite=case.suite,
            latency_seconds=float(latency_seconds),
            response={},
            error="Ask Hive returned a non-dictionary response.",
        )

    expectation = case.expectation
    checks = []

    if expectation.status is not None:
        actual = response.get("status")
        checks.append(
            BenchmarkCheck(
                name="status",
                passed=actual == expectation.status,
                expected=expectation.status,
                actual=actual,
            )
        )

    if expectation.grounded is not None:
        actual = response.get("grounded")
        checks.append(
            BenchmarkCheck(
                name="grounded",
                passed=actual is expectation.grounded,
                expected=expectation.grounded,
                actual=actual,
            )
        )

    if expectation.retrieval_type is not None:
        actual = response.get("retrieval_type")
        checks.append(
            BenchmarkCheck(
                name="retrieval_type",
                passed=actual == expectation.retrieval_type,
                expected=expectation.retrieval_type,
                actual=actual,
            )
        )

    raw_answer = response.get("answer")
    answer = raw_answer if isinstance(raw_answer, str) else ""

    for phrase in expectation.answer_contains:
        checks.append(
            BenchmarkCheck(
                name=f"answer_contains:{phrase}",
                passed=_contains(answer, phrase),
                expected=phrase,
                actual=answer,
            )
        )

    for phrase in expectation.answer_excludes:
        checks.append(
            BenchmarkCheck(
                name=f"answer_excludes:{phrase}",
                passed=not _contains(answer, phrase),
                expected=f"not present: {phrase}",
                actual=answer,
            )
        )

    return BenchmarkResult(
        case_id=case.case_id,
        category=case.category,
        suite=case.suite,
        latency_seconds=float(latency_seconds),
        response=dict(response),
        checks=checks,
    )
