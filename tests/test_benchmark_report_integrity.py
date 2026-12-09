from dataclasses import fields

import pytest

from app.benchmark_contract import (
    BenchmarkCheck,
    BenchmarkResult,
)
from app.benchmark_runner import (
    BenchmarkRunReport,
    BenchmarkRunner,
    load_benchmark_suite,
)
from app.benchmark_summary import summarize_results

from tests.test_benchmark_runner import (
    FakeClock,
    RecordingEngine,
    make_case,
    make_suite,
    write_json,
)
from tests.test_benchmark_provenance import (
    CountingProvider,
    TimestampProvider,
)


def make_result(
    case_id,
    *,
    passed=True,
    category="hive_protocol",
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
def integrity_suite(tmp_path):
    path = write_json(
        tmp_path / "integrity.json",
        make_suite([
            make_case("integrity-001"),
            make_case(
                "integrity-002",
                category="reasoning",
            ),
            make_case("integrity-003"),
        ]),
    )

    return load_benchmark_suite(path)


def integrity_runner(
    *,
    engine=None,
    git_commit="69624ac",
    model_identifier="qwen3:8b",
    timestamps=None,
):
    return BenchmarkRunner(
        answer_engine=engine or RecordingEngine(),
        clock=FakeClock([
            1.0, 2.0,
            3.0, 4.0,
            5.0, 6.0,
        ]),
        git_commit_provider=CountingProvider(
            git_commit
        ),
        model_identifier_provider=CountingProvider(
            model_identifier
        ),
        timestamp_provider=TimestampProvider(
            timestamps or [
                "start",
                "finish",
            ]
        ),
    )


# ------------------------------------------------------------------
# Summary attachment
# ------------------------------------------------------------------


def test_report_contains_summary(integrity_suite):
    report = integrity_runner().run(
        integrity_suite
    )

    assert report.summary is not None


def test_report_summary_matches_results(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )
    expected = summarize_results(
        list(report.results)
    )

    assert report.summary == expected


def test_report_summary_total_matches_case_count(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )

    assert report.summary.total == report.case_count


def test_report_summary_passed_matches_results(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )

    expected = sum(
        1
        for result in report.results
        if result.passed
    )

    assert report.summary.passed == expected


def test_report_summary_failed_matches_results(
    integrity_suite,
):
    engine = RecordingEngine(
        responses=[
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
            RuntimeError("middle failure"),
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
        ]
    )

    report = integrity_runner(
        engine=engine,
    ).run(integrity_suite)

    expected = sum(
        1
        for result in report.results
        if not result.passed
    )

    assert report.summary.failed == expected


def test_report_summary_execution_errors_match_results(
    integrity_suite,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("first failure"),
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
            RuntimeError("third failure"),
        ]
    )

    report = integrity_runner(
        engine=engine,
    ).run(integrity_suite)

    expected = sum(
        1
        for result in report.results
        if result.error is not None
    )

    assert (
        report.summary.execution_errors
        == expected
    )


# ------------------------------------------------------------------
# Summary cannot be caller-supplied
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "field_name",
    [
        "total",
        "passed",
        "failed",
        "execution_errors",
        "pass_rate",
        "latency_mean",
    ],
)
def test_report_has_no_caller_supplied_summary_fields(
    field_name,
):
    report_fields = {
        field.name
        for field in fields(BenchmarkRunReport)
    }

    assert field_name not in report_fields


def test_report_has_exactly_one_summary_field():
    report_fields = [
        field.name
        for field in fields(BenchmarkRunReport)
        if field.name == "summary"
    ]

    assert report_fields == ["summary"]


# ------------------------------------------------------------------
# Result completeness
# ------------------------------------------------------------------


def test_every_suite_case_has_exactly_one_result(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )

    assert len(report.results) == len(
        integrity_suite.cases
    )


def test_report_case_ids_match_suite_case_ids(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )

    assert [
        result.case_id
        for result in report.results
    ] == [
        case.case_id
        for case in integrity_suite.cases
    ]


def test_report_result_order_matches_suite_order(
    tmp_path,
):
    path = write_json(
        tmp_path / "ordering.json",
        make_suite([
            make_case("z-last-name-first"),
            make_case("a-first-name-second"),
            make_case("m-middle-name-third"),
        ]),
    )

    suite = load_benchmark_suite(path)

    report = integrity_runner().run(suite)

    assert [
        result.case_id
        for result in report.results
    ] == [
        "z-last-name-first",
        "a-first-name-second",
        "m-middle-name-third",
    ]


def test_report_contains_no_duplicate_case_ids(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )

    case_ids = [
        result.case_id
        for result in report.results
    ]

    assert len(case_ids) == len(set(case_ids))


def test_report_contains_no_unknown_case_ids(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )

    allowed = {
        case.case_id
        for case in integrity_suite.cases
    }

    assert all(
        result.case_id in allowed
        for result in report.results
    )


# ------------------------------------------------------------------
# Failure and error visibility
# ------------------------------------------------------------------


def test_failed_result_remains_in_report(
    integrity_suite,
):
    engine = RecordingEngine(
        responses=[
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
            RuntimeError("must remain"),
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
        ]
    )

    report = integrity_runner(
        engine=engine,
    ).run(integrity_suite)

    assert len(report.results) == 3

    failed = report.results[1]

    assert failed.case_id == "integrity-002"
    assert failed.passed is False
    assert "must remain" in failed.error


def test_execution_error_remains_in_summary(
    integrity_suite,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("visible error"),
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
        ]
    )

    report = integrity_runner(
        engine=engine,
    ).run(integrity_suite)

    assert report.summary.execution_errors == 1
    assert report.summary.failed >= 1


def test_failed_evaluation_remains_in_summary(
    integrity_suite,
):
    engine = RecordingEngine(
        responses=[
            {
                "status": "ok",
                "answer": "Wrong answer.",
            },
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
        ]
    )

    report = integrity_runner(
        engine=engine,
    ).run(integrity_suite)

    assert report.results[0].passed is False
    assert report.results[0].error is None
    assert report.summary.failed >= 1


# ------------------------------------------------------------------
# Summary determinism
# ------------------------------------------------------------------


def test_same_results_produce_same_summary():
    results = [
        make_result(
            "summary-001",
            passed=True,
            latency=1.0,
        ),
        make_result(
            "summary-002",
            passed=False,
            latency=3.0,
        ),
        make_result(
            "summary-003",
            passed=False,
            latency=5.0,
            error="RuntimeError: failed",
        ),
    ]

    first = summarize_results(results)
    second = summarize_results(results)

    assert first == second


def test_result_reordering_does_not_change_totals():
    results = [
        make_result(
            "order-001",
            passed=True,
            latency=1.0,
        ),
        make_result(
            "order-002",
            passed=False,
            latency=3.0,
        ),
        make_result(
            "order-003",
            passed=True,
            latency=5.0,
        ),
    ]

    first = summarize_results(results)
    second = summarize_results(
        list(reversed(results))
    )

    assert first.total == second.total
    assert first.passed == second.passed
    assert first.failed == second.failed
    assert first.pass_rate == pytest.approx(
        second.pass_rate
    )


def test_result_reordering_does_not_change_latency():
    results = [
        make_result("latency-001", latency=9.0),
        make_result("latency-002", latency=1.0),
        make_result("latency-003", latency=5.0),
    ]

    first = summarize_results(results)
    second = summarize_results(
        list(reversed(results))
    )

    assert first.latency == second.latency


def test_result_reordering_does_not_change_categories():
    results = [
        make_result(
            "cat-001",
            category="reasoning",
        ),
        make_result(
            "cat-002",
            category="hive_protocol",
            passed=False,
        ),
        make_result(
            "cat-003",
            category="reasoning",
            passed=False,
        ),
    ]

    first = summarize_results(results)
    second = summarize_results(
        list(reversed(results))
    )

    assert first.categories == second.categories


# ------------------------------------------------------------------
# Provenance cannot change capability metrics
# ------------------------------------------------------------------


def test_git_commit_does_not_change_summary(
    integrity_suite,
):
    first = integrity_runner(
        git_commit="commit-a",
    ).run(integrity_suite)

    second = integrity_runner(
        git_commit="commit-b",
    ).run(integrity_suite)

    assert first.git_commit != second.git_commit
    assert first.summary == second.summary


def test_model_identifier_does_not_change_summary(
    integrity_suite,
):
    first = integrity_runner(
        model_identifier="model-a",
    ).run(integrity_suite)

    second = integrity_runner(
        model_identifier="model-b",
    ).run(integrity_suite)

    assert (
        first.model_identifier
        != second.model_identifier
    )
    assert first.summary == second.summary


def test_timestamps_do_not_change_summary(
    integrity_suite,
):
    first = integrity_runner(
        timestamps=[
            "first-start",
            "first-finish",
        ],
    ).run(integrity_suite)

    second = integrity_runner(
        timestamps=[
            "second-start",
            "second-finish",
        ],
    ).run(integrity_suite)

    assert first.started_at != second.started_at
    assert first.finished_at != second.finished_at
    assert first.summary == second.summary


# ------------------------------------------------------------------
# Report-level summary integrity
# ------------------------------------------------------------------


def test_report_pass_rate_is_derived_from_results(
    integrity_suite,
):
    engine = RecordingEngine(
        responses=[
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
            RuntimeError("failed"),
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
        ]
    )

    report = integrity_runner(
        engine=engine,
    ).run(integrity_suite)

    expected = (
        sum(
            1
            for result in report.results
            if result.passed
        )
        / len(report.results)
    )

    assert report.summary.pass_rate == pytest.approx(
        expected
    )


def test_error_result_never_increments_report_pass_count(
    integrity_suite,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("error"),
            RuntimeError("error"),
            RuntimeError("error"),
        ]
    )

    report = integrity_runner(
        engine=engine,
    ).run(integrity_suite)

    assert report.summary.passed == 0
    assert report.summary.failed == 3
    assert report.summary.execution_errors == 3
    assert report.summary.pass_rate == pytest.approx(
        0.0
    )


def test_report_latency_is_derived_from_results(
    integrity_suite,
):
    report = integrity_runner().run(
        integrity_suite
    )

    expected = summarize_results(
        list(report.results)
    )

    assert report.summary.latency == expected.latency
