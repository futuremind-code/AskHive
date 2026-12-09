import math

import pytest

from app.benchmark_contract import (
    BenchmarkCheck,
    BenchmarkResult,
)
from app.benchmark_summary import summarize_results


def make_result(
    case_id,
    *,
    category="hive_protocol",
    passed=True,
    latency=1.0,
    error=None,
):
    return BenchmarkResult(
        case_id=case_id,
        category=category,
        suite="frozen",
        latency_seconds=latency,
        response={"status": "ok"},
        checks=[
            BenchmarkCheck(
                name="controlled",
                passed=passed,
            )
        ],
        error=error,
    )


@pytest.fixture
def mixed_results():
    return [
        make_result(
            "case-001",
            category="hive_protocol",
            passed=True,
            latency=1.0,
        ),
        make_result(
            "case-002",
            category="hive_protocol",
            passed=True,
            latency=2.0,
        ),
        make_result(
            "case-003",
            category="hive_protocol",
            passed=False,
            latency=3.0,
        ),
        make_result(
            "case-004",
            category="reasoning",
            passed=False,
            latency=4.0,
            error="RuntimeError: model failed",
        ),
        make_result(
            "case-005",
            category="reasoning",
            passed=True,
            latency=5.0,
        ),
    ]


def test_summary_counts_total_cases(mixed_results):
    assert summarize_results(mixed_results).total == 5


def test_summary_counts_passes(mixed_results):
    assert summarize_results(mixed_results).passed == 3


def test_summary_counts_failures(mixed_results):
    assert summarize_results(mixed_results).failed == 2


def test_summary_counts_execution_errors(mixed_results):
    assert summarize_results(mixed_results).execution_errors == 1


def test_execution_error_is_also_failed_case():
    summary = summarize_results([
        make_result(
            "error-001",
            passed=False,
            error="RuntimeError: boom",
        )
    ])

    assert summary.total == 1
    assert summary.passed == 0
    assert summary.failed == 1
    assert summary.execution_errors == 1


def test_pass_plus_fail_equals_total(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.passed + summary.failed == summary.total


def test_summary_pass_rate_is_correct(mixed_results):
    assert summarize_results(
        mixed_results
    ).pass_rate == pytest.approx(3 / 5)


def test_zero_passes_reports_zero_pass_rate():
    summary = summarize_results([
        make_result("fail-001", passed=False),
        make_result("fail-002", passed=False),
    ])

    assert summary.pass_rate == pytest.approx(0.0)


def test_all_passes_reports_full_pass_rate():
    summary = summarize_results([
        make_result("pass-001"),
        make_result("pass-002"),
        make_result("pass-003"),
    ])

    assert summary.pass_rate == pytest.approx(1.0)


def test_pass_rate_is_numeric(mixed_results):
    assert isinstance(
        summarize_results(mixed_results).pass_rate,
        float,
    )


def test_execution_errors_reduce_pass_rate():
    summary = summarize_results([
        make_result("pass-001"),
        make_result(
            "error-002",
            passed=False,
            error="RuntimeError: unavailable",
        ),
    ])

    assert summary.pass_rate == pytest.approx(0.5)


def test_latency_does_not_affect_pass_rate():
    fast = [
        make_result("pass", latency=0.01),
        make_result(
            "fail",
            passed=False,
            latency=0.02,
        ),
    ]

    slow = [
        make_result("pass", latency=1000.0),
        make_result(
            "fail",
            passed=False,
            latency=2000.0,
        ),
    ]

    assert (
        summarize_results(fast).pass_rate
        == summarize_results(slow).pass_rate
    )


# ------------------------------------------------------------------
# Category aggregation
# ------------------------------------------------------------------


def test_summary_groups_results_by_category(mixed_results):
    summary = summarize_results(mixed_results)

    assert set(summary.categories) == {
        "hive_protocol",
        "reasoning",
    }


def test_category_total_is_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.categories["hive_protocol"].total == 3
    assert summary.categories["reasoning"].total == 2


def test_category_passed_is_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.categories["hive_protocol"].passed == 2
    assert summary.categories["reasoning"].passed == 1


def test_category_failed_is_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.categories["hive_protocol"].failed == 1
    assert summary.categories["reasoning"].failed == 1


def test_category_execution_errors_are_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert (
        summary.categories["hive_protocol"].execution_errors
        == 0
    )
    assert (
        summary.categories["reasoning"].execution_errors
        == 1
    )


def test_category_pass_rate_is_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert (
        summary.categories["hive_protocol"].pass_rate
        == pytest.approx(2 / 3)
    )
    assert (
        summary.categories["reasoning"].pass_rate
        == pytest.approx(1 / 2)
    )


def test_multiple_categories_remain_separate():
    results = [
        make_result(
            "protocol",
            category="hive_protocol",
        ),
        make_result(
            "retrieval",
            category="hive_retrieval",
        ),
        make_result(
            "reasoning",
            category="reasoning",
        ),
        make_result(
            "reliability",
            category="reliability",
        ),
    ]

    summary = summarize_results(results)

    assert len(summary.categories) == 4

    for category in (
        "hive_protocol",
        "hive_retrieval",
        "reasoning",
        "reliability",
    ):
        assert summary.categories[category].total == 1


def test_category_order_is_deterministic():
    results = [
        make_result(
            "z",
            category="reasoning",
        ),
        make_result(
            "a",
            category="hive_protocol",
        ),
        make_result(
            "m",
            category="conversation",
        ),
    ]

    summary = summarize_results(results)

    assert list(summary.categories) == sorted(
        summary.categories
    )


# ------------------------------------------------------------------
# Latency aggregation
# ------------------------------------------------------------------


def test_latency_count_matches_results(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.latency.count == 5


def test_latency_mean_is_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.latency.mean == pytest.approx(3.0)


def test_latency_median_single_result():
    summary = summarize_results([
        make_result(
            "single",
            latency=7.25,
        )
    ])

    assert summary.latency.median == pytest.approx(
        7.25
    )


def test_latency_median_odd_count():
    results = [
        make_result("one", latency=9.0),
        make_result("two", latency=1.0),
        make_result("three", latency=5.0),
    ]

    summary = summarize_results(results)

    assert summary.latency.median == pytest.approx(
        5.0
    )


def test_latency_median_even_count():
    results = [
        make_result("one", latency=8.0),
        make_result("two", latency=2.0),
        make_result("three", latency=4.0),
        make_result("four", latency=6.0),
    ]

    summary = summarize_results(results)

    assert summary.latency.median == pytest.approx(
        5.0
    )


def test_latency_minimum_is_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.latency.minimum == pytest.approx(
        1.0
    )


def test_latency_maximum_is_correct(mixed_results):
    summary = summarize_results(mixed_results)

    assert summary.latency.maximum == pytest.approx(
        5.0
    )


def test_zero_latency_is_retained():
    results = [
        make_result(
            "zero",
            latency=0.0,
        ),
        make_result(
            "nonzero",
            latency=2.0,
        ),
    ]

    summary = summarize_results(results)

    assert summary.latency.count == 2
    assert summary.latency.minimum == pytest.approx(
        0.0
    )
    assert summary.latency.mean == pytest.approx(
        1.0
    )


def test_failed_case_latency_is_included():
    results = [
        make_result(
            "pass",
            passed=True,
            latency=1.0,
        ),
        make_result(
            "fail",
            passed=False,
            latency=9.0,
        ),
    ]

    summary = summarize_results(results)

    assert summary.latency.count == 2
    assert summary.latency.mean == pytest.approx(
        5.0
    )
    assert summary.latency.maximum == pytest.approx(
        9.0
    )


def test_execution_error_latency_is_included():
    results = [
        make_result(
            "pass",
            passed=True,
            latency=1.0,
        ),
        make_result(
            "error",
            passed=False,
            latency=19.0,
            error="RuntimeError: model crashed",
        ),
    ]

    summary = summarize_results(results)

    assert summary.latency.count == 2
    assert summary.latency.mean == pytest.approx(
        10.0
    )
    assert summary.latency.maximum == pytest.approx(
        19.0
    )


# ------------------------------------------------------------------
# Invalid latency and aggregation integrity
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "latency",
    [
        -1.0,
        -0.001,
    ],
)
def test_summary_rejects_negative_latency(latency):
    results = [
        make_result(
            "invalid-negative",
            latency=latency,
        )
    ]

    with pytest.raises(ValueError):
        summarize_results(results)


def test_summary_rejects_nan_latency():
    results = [
        make_result(
            "invalid-nan",
            latency=math.nan,
        )
    ]

    with pytest.raises(ValueError):
        summarize_results(results)


@pytest.mark.parametrize(
    "latency",
    [
        math.inf,
        -math.inf,
    ],
)
def test_summary_rejects_infinite_latency(latency):
    results = [
        make_result(
            "invalid-infinite",
            latency=latency,
        )
    ]

    with pytest.raises(ValueError):
        summarize_results(results)


@pytest.mark.parametrize(
    "latency",
    [
        "1.25",
        None,
        [],
        {},
        True,
    ],
)
def test_summary_rejects_wrong_latency_type(latency):
    results = [
        make_result(
            "invalid-type",
            latency=latency,
        )
    ]

    with pytest.raises(ValueError):
        summarize_results(results)


def test_empty_results_are_rejected():
    with pytest.raises(ValueError):
        summarize_results([])


def test_summary_rejects_non_result_element():
    results = [
        make_result("valid"),
        {
            "case_id": "fake",
        },
    ]

    with pytest.raises(ValueError):
        summarize_results(results)


def test_summary_rejects_none_result_element():
    results = [
        make_result("valid"),
        None,
    ]

    with pytest.raises(ValueError):
        summarize_results(results)


def test_summary_does_not_mutate_results(mixed_results):
    before = [
        (
            result.case_id,
            result.category,
            result.latency_seconds,
            result.error,
            result.passed,
        )
        for result in mixed_results
    ]

    summarize_results(mixed_results)

    after = [
        (
            result.case_id,
            result.category,
            result.latency_seconds,
            result.error,
            result.passed,
        )
        for result in mixed_results
    ]

    assert after == before


def test_reordering_results_does_not_change_overall_metrics(
    mixed_results,
):
    forward = summarize_results(mixed_results)
    reverse = summarize_results(
        list(reversed(mixed_results))
    )

    assert forward.total == reverse.total
    assert forward.passed == reverse.passed
    assert forward.failed == reverse.failed
    assert (
        forward.execution_errors
        == reverse.execution_errors
    )
    assert forward.pass_rate == pytest.approx(
        reverse.pass_rate
    )

    assert forward.latency.count == reverse.latency.count
    assert forward.latency.mean == pytest.approx(
        reverse.latency.mean
    )
    assert forward.latency.median == pytest.approx(
        reverse.latency.median
    )
    assert forward.latency.minimum == pytest.approx(
        reverse.latency.minimum
    )
    assert forward.latency.maximum == pytest.approx(
        reverse.latency.maximum
    )


def test_reordering_results_does_not_change_category_metrics(
    mixed_results,
):
    forward = summarize_results(mixed_results)
    reverse = summarize_results(
        list(reversed(mixed_results))
    )

    assert list(forward.categories) == list(
        reverse.categories
    )

    for category in forward.categories:
        first = forward.categories[category]
        second = reverse.categories[category]

        assert first.total == second.total
        assert first.passed == second.passed
        assert first.failed == second.failed
        assert (
            first.execution_errors
            == second.execution_errors
        )
        assert first.pass_rate == pytest.approx(
            second.pass_rate
        )


def test_summary_is_derived_from_result_pass_state():
    passing = make_result(
        "pass",
        passed=True,
    )
    failing = make_result(
        "fail",
        passed=False,
    )

    summary = summarize_results([
        passing,
        failing,
    ])

    assert summary.total == 2
    assert summary.passed == 1
    assert summary.failed == 1
    assert summary.pass_rate == pytest.approx(0.5)


def test_execution_error_cannot_increment_pass_count():
    result = make_result(
        "error",
        passed=False,
        error="RuntimeError: model unavailable",
    )

    summary = summarize_results([result])

    assert summary.passed == 0
    assert summary.failed == 1
    assert summary.execution_errors == 1
    assert summary.pass_rate == pytest.approx(0.0)


def test_failed_evaluation_cannot_increment_pass_count():
    result = make_result(
        "failed-check",
        passed=False,
        error=None,
    )

    summary = summarize_results([result])

    assert summary.passed == 0
    assert summary.failed == 1
    assert summary.execution_errors == 0
    assert summary.pass_rate == pytest.approx(0.0)
