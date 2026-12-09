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

    has_tool_expectation = any((
        bool(expectation.tools_used_contains),
        bool(expectation.tools_used_excludes),
        expectation.tools_used_exact is not None,
    ))

    if has_tool_expectation:
        raw_tools_used = response.get("tools_used")
        tools_valid = (
            isinstance(raw_tools_used, list)
            and all(
                isinstance(tool, str)
                for tool in raw_tools_used
            )
        )

        if tools_valid:
            tools_used = tuple(raw_tools_used)
            folded_tools = {
                tool.casefold()
                for tool in tools_used
            }
        else:
            tools_used = None
            folded_tools = set()

        for tool in expectation.tools_used_contains:
            checks.append(
                BenchmarkCheck(
                    name=f"tools_used_contains:{tool}",
                    passed=(
                        tools_valid
                        and tool.casefold() in folded_tools
                    ),
                    expected=tool,
                    actual=(
                        tools_used
                        if tools_valid
                        else raw_tools_used
                    ),
                )
            )

        for tool in expectation.tools_used_excludes:
            checks.append(
                BenchmarkCheck(
                    name=f"tools_used_excludes:{tool}",
                    passed=(
                        tools_valid
                        and tool.casefold() not in folded_tools
                    ),
                    expected=f"not present: {tool}",
                    actual=(
                        tools_used
                        if tools_valid
                        else raw_tools_used
                    ),
                )
            )

        if expectation.tools_used_exact is not None:
            checks.append(
                BenchmarkCheck(
                    name="tools_used_exact",
                    passed=(
                        tools_valid
                        and tools_used
                        == expectation.tools_used_exact
                    ),
                    expected=expectation.tools_used_exact,
                    actual=(
                        tools_used
                        if tools_valid
                        else raw_tools_used
                    ),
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
