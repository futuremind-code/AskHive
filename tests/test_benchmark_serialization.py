import json

import pytest

from app.benchmark_contract import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkCheck,
    BenchmarkResult,
)
from app.benchmark_runner import BenchmarkRunReport
from app.benchmark_serialization import (
    report_to_dict,
    report_to_json,
)
from app.benchmark_summary import summarize_results


def make_result(
    case_id="serialization-001",
    *,
    passed=True,
    category="hive_protocol",
    latency=1.25,
    answer="Resource Credits regulate Hive activity.",
    error=None,
):
    return BenchmarkResult(
        case_id=case_id,
        category=category,
        suite="frozen",
        latency_seconds=latency,
        response={
            "status": "ok",
            "grounded": True,
            "answer": answer,
        },
        checks=[
            BenchmarkCheck(
                name="status",
                passed=passed,
                expected="ok",
                actual="ok" if passed else "error",
            ),
            BenchmarkCheck(
                name="answer_contains:Resource Credits",
                passed=passed,
                expected="Resource Credits",
                actual=answer,
            ),
        ],
        error=error,
    )


def make_report(results=None):
    results = tuple(
        results
        or [
            make_result(),
        ]
    )

    return BenchmarkRunReport(
        run_id="run-serialization-001",
        benchmark_version="smoke-v1",
        schema_version=BENCHMARK_SCHEMA_VERSION,
        git_commit="ccc566a",
        model_identifier="qwen3:8b",
        started_at="2026-12-08T23:00:00-05:00",
        finished_at="2026-12-08T23:00:05-05:00",
        results=results,
        summary=summarize_results(results),
    )


@pytest.fixture
def report():
    return make_report()


# ------------------------------------------------------------------
# Top-level provenance
# ------------------------------------------------------------------


def test_report_to_dict_returns_dictionary(report):
    value = report_to_dict(report)

    assert isinstance(value, dict)


def test_serializes_run_id(report):
    value = report_to_dict(report)

    assert value["run_id"] == report.run_id


def test_serializes_benchmark_version(report):
    value = report_to_dict(report)

    assert (
        value["benchmark_version"]
        == report.benchmark_version
    )


def test_serializes_schema_version(report):
    value = report_to_dict(report)

    assert (
        value["schema_version"]
        == BENCHMARK_SCHEMA_VERSION
    )
    assert isinstance(
        value["schema_version"],
        int,
    )


def test_serializes_git_commit(report):
    value = report_to_dict(report)

    assert value["git_commit"] == "ccc566a"


def test_serializes_model_identifier(report):
    value = report_to_dict(report)

    assert value["model_identifier"] == "qwen3:8b"


def test_serializes_timestamps(report):
    value = report_to_dict(report)

    assert value["started_at"] == report.started_at
    assert value["finished_at"] == report.finished_at


# ------------------------------------------------------------------
# Result serialization
# ------------------------------------------------------------------


def test_serializes_every_result():
    results = (
        make_result("one"),
        make_result("two"),
        make_result("three"),
    )
    value = report_to_dict(
        make_report(results)
    )

    assert len(value["results"]) == 3
    assert [
        item["case_id"]
        for item in value["results"]
    ] == [
        "one",
        "two",
        "three",
    ]


def test_serializes_result_identity(report):
    result = report_to_dict(report)["results"][0]

    assert result["case_id"] == "serialization-001"
    assert result["category"] == "hive_protocol"
    assert result["suite"] == "frozen"


def test_serializes_result_latency(report):
    result = report_to_dict(report)["results"][0]

    assert result["latency_seconds"] == pytest.approx(
        1.25
    )
    assert isinstance(
        result["latency_seconds"],
        float,
    )


def test_serializes_result_pass_state(report):
    result = report_to_dict(report)["results"][0]

    assert result["passed"] is True
    assert isinstance(result["passed"], bool)


def test_serializes_failed_result():
    result = make_result(
        "failed",
        passed=False,
    )
    value = report_to_dict(
        make_report((result,))
    )

    serialized = value["results"][0]

    assert serialized["passed"] is False


def test_serializes_execution_error():
    result = make_result(
        "error",
        passed=False,
        error="RuntimeError: model unavailable",
    )
    value = report_to_dict(
        make_report((result,))
    )

    serialized = value["results"][0]

    assert serialized["error"] == (
        "RuntimeError: model unavailable"
    )


def test_serializes_null_error(report):
    serialized = report_to_dict(
        report
    )["results"][0]

    assert serialized["error"] is None


def test_serializes_response_without_mutation(report):
    serialized = report_to_dict(
        report
    )["results"][0]

    assert serialized["response"] == (
        report.results[0].response
    )


# ------------------------------------------------------------------
# Check serialization
# ------------------------------------------------------------------


def test_serializes_all_checks(report):
    serialized = report_to_dict(
        report
    )["results"][0]

    assert len(serialized["checks"]) == 2


def test_serializes_check_fields(report):
    check = report_to_dict(
        report
    )["results"][0]["checks"][0]

    assert check == {
        "name": "status",
        "passed": True,
        "expected": "ok",
        "actual": "ok",
    }


def test_check_pass_state_remains_boolean(report):
    check = report_to_dict(
        report
    )["results"][0]["checks"][0]

    assert isinstance(check["passed"], bool)
    assert check["passed"] is True


# ------------------------------------------------------------------
# Summary serialization
# ------------------------------------------------------------------


def test_serializes_summary_totals(report):
    summary = report_to_dict(report)["summary"]

    assert summary["total"] == 1
    assert summary["passed"] == 1
    assert summary["failed"] == 0
    assert summary["execution_errors"] == 0


def test_serializes_numeric_pass_rate(report):
    summary = report_to_dict(report)["summary"]

    assert summary["pass_rate"] == pytest.approx(1.0)
    assert isinstance(summary["pass_rate"], float)


def test_serializes_category_summary(report):
    category = report_to_dict(
        report
    )["summary"]["categories"]["hive_protocol"]

    assert category["total"] == 1
    assert category["passed"] == 1
    assert category["failed"] == 0
    assert category["execution_errors"] == 0
    assert category["pass_rate"] == pytest.approx(1.0)


def test_serializes_latency_summary(report):
    latency = report_to_dict(
        report
    )["summary"]["latency"]

    assert latency["count"] == 1
    assert latency["mean"] == pytest.approx(1.25)
    assert latency["median"] == pytest.approx(1.25)
    assert latency["minimum"] == pytest.approx(1.25)
    assert latency["maximum"] == pytest.approx(1.25)


# ------------------------------------------------------------------
# Text fidelity
# ------------------------------------------------------------------


def test_unicode_answer_survives_serialization():
    answer = "Hive 🐝 — こんにちは — Привет — café"

    report = make_report((
        make_result(
            answer=answer,
        ),
    ))

    value = report_to_dict(report)

    assert (
        value["results"][0]["response"]["answer"]
        == answer
    )


def test_multiline_answer_survives_serialization():
    answer = "Line one.\nLine two.\nLine three."

    report = make_report((
        make_result(
            answer=answer,
        ),
    ))

    value = report_to_dict(report)

    assert (
        value["results"][0]["response"]["answer"]
        == answer
    )


def test_quotes_and_backslashes_survive_serialization():
    answer = (
        'Ask Hive said "hello". '
        'Path: C:\\benchmark\\results'
    )

    report = make_report((
        make_result(
            answer=answer,
        ),
    ))

    value = report_to_dict(report)

    assert (
        value["results"][0]["response"]["answer"]
        == answer
    )


# ------------------------------------------------------------------
# JSON output
# ------------------------------------------------------------------


def test_report_to_json_returns_string(report):
    serialized = report_to_json(report)

    assert isinstance(serialized, str)


def test_report_to_json_is_valid_json(report):
    serialized = report_to_json(report)

    parsed = json.loads(serialized)

    assert isinstance(parsed, dict)


def test_json_round_trip_matches_report_dict(report):
    dictionary = report_to_dict(report)
    serialized = report_to_json(report)
    parsed = json.loads(serialized)

    assert parsed == dictionary


def test_json_preserves_unicode_characters():
    answer = "Hive 🐝 日本語 café"

    report = make_report((
        make_result(answer=answer),
    ))

    serialized = report_to_json(report)
    parsed = json.loads(serialized)

    assert (
        parsed["results"][0]["response"]["answer"]
        == answer
    )


def test_json_preserves_multiline_answer():
    answer = "First\nSecond\nThird"

    report = make_report((
        make_result(answer=answer),
    ))

    parsed = json.loads(
        report_to_json(report)
    )

    assert (
        parsed["results"][0]["response"]["answer"]
        == answer
    )


def test_json_preserves_quotes_and_backslashes():
    answer = '"quoted" \\ escaped \\ text'

    report = make_report((
        make_result(answer=answer),
    ))

    parsed = json.loads(
        report_to_json(report)
    )

    assert (
        parsed["results"][0]["response"]["answer"]
        == answer
    )


# ------------------------------------------------------------------
# Determinism and mutation defense
# ------------------------------------------------------------------


def test_repeated_dict_serialization_is_deterministic(report):
    first = report_to_dict(report)
    second = report_to_dict(report)

    assert first == second


def test_repeated_json_serialization_is_deterministic(report):
    first = report_to_json(report)
    second = report_to_json(report)

    assert first == second


def test_serialization_does_not_mutate_report(report):
    before_results = report.results
    before_summary = report.summary

    report_to_dict(report)
    report_to_json(report)

    assert report.results is before_results
    assert report.summary is before_summary


def test_serialized_response_is_independent_copy(report):
    serialized = report_to_dict(report)

    serialized["results"][0]["response"]["answer"] = (
        "modified serialized copy"
    )

    assert (
        report.results[0].response["answer"]
        == "Resource Credits regulate Hive activity."
    )


# ------------------------------------------------------------------
# Type safety
# ------------------------------------------------------------------


def test_rejects_non_report_dictionary_input():
    with pytest.raises(ValueError):
        report_to_dict({})


def test_rejects_none_report_dictionary_input():
    with pytest.raises(ValueError):
        report_to_dict(None)


def test_rejects_non_report_json_input():
    with pytest.raises(ValueError):
        report_to_json({})


def test_rejects_none_report_json_input():
    with pytest.raises(ValueError):
        report_to_json(None)
