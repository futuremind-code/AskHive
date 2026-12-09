import pytest

from app.benchmark_contract import (
    BENCHMARK_SCHEMA_VERSION,
)
from app.benchmark_runner import (
    BenchmarkRunReport,
    BenchmarkRunner,
    load_benchmark_suite,
)

from tests.test_benchmark_runner import (
    FakeClock,
    RecordingEngine,
    make_case,
    make_suite,
    write_json,
)


class CountingProvider:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.value


class TimestampProvider:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return next(self.values)


@pytest.fixture
def provenance_suite(tmp_path):
    path = write_json(
        tmp_path / "provenance.json",
        make_suite([
            make_case("provenance-001"),
        ]),
    )

    return load_benchmark_suite(path)


@pytest.fixture
def git_provider():
    return CountingProvider("69624ac")


@pytest.fixture
def model_provider():
    return CountingProvider("qwen3:8b")


@pytest.fixture
def timestamp_provider():
    return TimestampProvider([
        "2026-12-08T23:00:00-05:00",
        "2026-12-08T23:00:05-05:00",
    ])


def make_runner(
    *,
    engine=None,
    git_provider=None,
    model_provider=None,
    timestamp_provider=None,
):
    return BenchmarkRunner(
        answer_engine=engine or RecordingEngine(),
        clock=FakeClock([
            10.0,
            11.0,
        ]),
        git_commit_provider=(
            git_provider
            or CountingProvider("69624ac")
        ),
        model_identifier_provider=(
            model_provider
            or CountingProvider("qwen3:8b")
        ),
        timestamp_provider=(
            timestamp_provider
            or TimestampProvider([
                "2026-12-08T23:00:00-05:00",
                "2026-12-08T23:00:05-05:00",
            ])
        ),
    )


# ------------------------------------------------------------------
# Report contract
# ------------------------------------------------------------------


def test_run_returns_report(provenance_suite):
    report = make_runner().run(
        provenance_suite
    )

    assert isinstance(report, BenchmarkRunReport)


def test_report_contains_results(provenance_suite):
    report = make_runner().run(
        provenance_suite
    )

    assert len(report.results) == 1
    assert (
        report.results[0].case_id
        == "provenance-001"
    )


def test_report_case_count_matches_results(
    provenance_suite,
):
    report = make_runner().run(
        provenance_suite
    )

    assert report.case_count == len(
        report.results
    )


def test_report_contains_benchmark_version(
    provenance_suite,
):
    report = make_runner().run(
        provenance_suite
    )

    assert (
        report.benchmark_version
        == provenance_suite.benchmark_version
    )


def test_report_contains_schema_version(
    provenance_suite,
):
    report = make_runner().run(
        provenance_suite
    )

    assert (
        report.schema_version
        == BENCHMARK_SCHEMA_VERSION
    )


def test_report_contains_nonempty_run_id(
    provenance_suite,
):
    report = make_runner().run(
        provenance_suite
    )

    assert isinstance(report.run_id, str)
    assert report.run_id.strip()


def test_each_run_gets_unique_run_id(
    provenance_suite,
):
    runner = BenchmarkRunner(
        answer_engine=RecordingEngine(),
        clock=FakeClock([
            10.0,
            11.0,
            20.0,
            21.0,
        ]),
        git_commit_provider=CountingProvider(
            "69624ac"
        ),
        model_identifier_provider=CountingProvider(
            "qwen3:8b"
        ),
        timestamp_provider=TimestampProvider([
            "start-1",
            "finish-1",
            "start-2",
            "finish-2",
        ]),
    )

    first = runner.run(provenance_suite)
    second = runner.run(provenance_suite)

    assert first.run_id != second.run_id


# ------------------------------------------------------------------
# Git provenance
# ------------------------------------------------------------------


def test_report_contains_git_commit(
    provenance_suite,
    git_provider,
):
    report = make_runner(
        git_provider=git_provider,
    ).run(provenance_suite)

    assert report.git_commit == "69624ac"


def test_git_provider_called_once_per_run(
    provenance_suite,
    git_provider,
):
    make_runner(
        git_provider=git_provider,
    ).run(provenance_suite)

    assert git_provider.calls == 1


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        None,
        123,
        [],
    ],
)
def test_rejects_invalid_git_commit(
    provenance_suite,
    value,
):
    runner = make_runner(
        git_provider=CountingProvider(value),
    )

    with pytest.raises(ValueError):
        runner.run(provenance_suite)


def test_git_commit_is_trimmed(
    provenance_suite,
):
    report = make_runner(
        git_provider=CountingProvider(
            "  69624ac  "
        ),
    ).run(provenance_suite)

    assert report.git_commit == "69624ac"


# ------------------------------------------------------------------
# Model provenance
# ------------------------------------------------------------------


def test_report_contains_model_identifier(
    provenance_suite,
    model_provider,
):
    report = make_runner(
        model_provider=model_provider,
    ).run(provenance_suite)

    assert report.model_identifier == "qwen3:8b"


def test_model_provider_called_once_per_run(
    provenance_suite,
    model_provider,
):
    make_runner(
        model_provider=model_provider,
    ).run(provenance_suite)

    assert model_provider.calls == 1


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        None,
        123,
        [],
    ],
)
def test_rejects_invalid_model_identifier(
    provenance_suite,
    value,
):
    runner = make_runner(
        model_provider=CountingProvider(value),
    )

    with pytest.raises(ValueError):
        runner.run(provenance_suite)


def test_model_identifier_is_trimmed(
    provenance_suite,
):
    report = make_runner(
        model_provider=CountingProvider(
            "  qwen3:8b  "
        ),
    ).run(provenance_suite)

    assert (
        report.model_identifier
        == "qwen3:8b"
    )


# ------------------------------------------------------------------
# Run timestamps
# ------------------------------------------------------------------


def test_report_records_started_timestamp(
    provenance_suite,
    timestamp_provider,
):
    report = make_runner(
        timestamp_provider=timestamp_provider,
    ).run(provenance_suite)

    assert report.started_at == (
        "2026-12-08T23:00:00-05:00"
    )


def test_report_records_finished_timestamp(
    provenance_suite,
    timestamp_provider,
):
    report = make_runner(
        timestamp_provider=timestamp_provider,
    ).run(provenance_suite)

    assert report.finished_at == (
        "2026-12-08T23:00:05-05:00"
    )


def test_timestamp_provider_called_twice(
    provenance_suite,
    timestamp_provider,
):
    make_runner(
        timestamp_provider=timestamp_provider,
    ).run(provenance_suite)

    assert timestamp_provider.calls == 2


@pytest.mark.parametrize(
    "values",
    [
        ["", "finish"],
        ["start", ""],
        ["   ", "finish"],
        ["start", "   "],
        [None, "finish"],
        ["start", None],
        [123, "finish"],
        ["start", 456],
    ],
)
def test_rejects_invalid_timestamps(
    provenance_suite,
    values,
):
    runner = make_runner(
        timestamp_provider=TimestampProvider(
            values
        ),
    )

    with pytest.raises(ValueError):
        runner.run(provenance_suite)


def test_timestamps_are_trimmed(
    provenance_suite,
):
    report = make_runner(
        timestamp_provider=TimestampProvider([
            "  start  ",
            "  finish  ",
        ]),
    ).run(provenance_suite)

    assert report.started_at == "start"
    assert report.finished_at == "finish"


# ------------------------------------------------------------------
# Provenance does not corrupt target measurement
# ------------------------------------------------------------------


def test_target_latency_remains_monotonic_clock_value(
    provenance_suite,
):
    report = make_runner(
        timestamp_provider=TimestampProvider([
            "wall-start",
            "wall-finish",
        ]),
    ).run(provenance_suite)

    assert (
        report.results[0].latency_seconds
        == pytest.approx(1.0)
    )


def test_wall_timestamp_values_do_not_change_latency(
    provenance_suite,
):
    first = make_runner(
        timestamp_provider=TimestampProvider([
            "A",
            "B",
        ]),
    ).run(provenance_suite)

    second = make_runner(
        timestamp_provider=TimestampProvider([
            "totally-different-start",
            "totally-different-finish",
        ]),
    ).run(provenance_suite)

    assert (
        first.results[0].latency_seconds
        == second.results[0].latency_seconds
    )


def test_git_and_model_providers_called_before_no_case_mutation(
    provenance_suite,
):
    original_case = provenance_suite.cases[0]

    report = make_runner().run(
        provenance_suite
    )

    assert provenance_suite.cases[0] is original_case
    assert (
        provenance_suite.cases[0].case_id
        == "provenance-001"
    )
    assert (
        report.results[0].case_id
        == "provenance-001"
    )
