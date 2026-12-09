"""Execution runner for Ask Hive intelligence benchmarks."""

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.benchmark_contract import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkCase,
    BenchmarkResult,
)
from app.benchmark_evaluator import evaluate_response
from app.benchmark_summary import (
    BenchmarkSummary,
    summarize_results,
)


SUITE_KEYS = frozenset({
    "benchmark_version",
    "cases",
})


@dataclass(frozen=True)
class BenchmarkSuite:
    benchmark_version: str
    cases: tuple[BenchmarkCase, ...]


@dataclass(frozen=True)
class BenchmarkRunReport:
    run_id: str
    benchmark_version: str
    schema_version: int
    git_commit: str
    model_identifier: str
    started_at: str
    finished_at: str
    results: tuple[BenchmarkResult, ...]
    summary: BenchmarkSummary

    @property
    def case_count(self):
        return len(self.results)

    def __len__(self):
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, index):
        return self.results[index]


def load_benchmark_suite(path):
    """
    Load and completely validate a benchmark suite before execution.
    """

    path = Path(path)

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            value = json.load(handle)
    except (
        json.JSONDecodeError,
        OSError,
        TypeError,
    ) as exc:
        raise ValueError(
            f"Could not load benchmark suite: {exc}"
        ) from exc

    if not isinstance(value, dict):
        raise ValueError(
            "Benchmark suite root must be an object."
        )

    unknown_keys = set(value) - SUITE_KEYS

    if unknown_keys:
        names = ", ".join(sorted(unknown_keys))
        raise ValueError(
            f"Unknown benchmark suite key(s): {names}"
        )

    version = value.get("benchmark_version")

    if not isinstance(version, str):
        raise ValueError(
            "Benchmark version must be a string."
        )

    version = version.strip()

    if not version:
        raise ValueError(
            "Benchmark version must not be empty."
        )

    cases_value = value.get("cases")

    if not isinstance(cases_value, list):
        raise ValueError(
            "Benchmark cases must be a list."
        )

    if not cases_value:
        raise ValueError(
            "Benchmark suite must contain at least one case."
        )

    cases = tuple(
        BenchmarkCase.from_dict(case)
        for case in cases_value
    )

    seen = set()

    for case in cases:
        if case.case_id in seen:
            raise ValueError(
                f"Duplicate benchmark case_id: {case.case_id}"
            )

        seen.add(case.case_id)

    return BenchmarkSuite(
        benchmark_version=version,
        cases=cases,
    )


class BenchmarkRunner:
    """
    Execute validated benchmark cases using an injected answer engine.
    """

    def __init__(
        self,
        *,
        answer_engine,
        evaluator=evaluate_response,
        clock=time.monotonic,
        git_commit_provider=lambda: "unknown",
        model_identifier_provider=lambda: "unknown",
        timestamp_provider=lambda: "unknown",
    ):
        if not callable(answer_engine):
            raise ValueError(
                "Benchmark answer_engine must be callable."
            )

        if not callable(evaluator):
            raise ValueError(
                "Benchmark evaluator must be callable."
            )

        if not callable(clock):
            raise ValueError(
                "Benchmark clock must be callable."
            )

        if not callable(git_commit_provider):
            raise ValueError(
                "git_commit_provider must be callable."
            )

        if not callable(model_identifier_provider):
            raise ValueError(
                "model_identifier_provider must be callable."
            )

        if not callable(timestamp_provider):
            raise ValueError(
                "timestamp_provider must be callable."
            )

        self.answer_engine = answer_engine
        self.evaluator = evaluator
        self.clock = clock
        self.git_commit_provider = git_commit_provider
        self.model_identifier_provider = (
            model_identifier_provider
        )
        self.timestamp_provider = timestamp_provider

    @staticmethod
    def _provenance_string(value, field_name):
        if not isinstance(value, str):
            raise ValueError(
                f"Benchmark {field_name} must be a string."
            )

        value = value.strip()

        if not value:
            raise ValueError(
                f"Benchmark {field_name} must not be empty."
            )

        return value

    @staticmethod
    def _new_run_id():
        return uuid.uuid4().hex

    @staticmethod
    def _session_id(run_id, case_index):
        return (
            f"benchmark_{run_id}_{case_index:04d}"
        )

    def _setup_failure_result(
        self,
        case,
        exc,
    ):
        return BenchmarkResult(
            case_id=case.case_id,
            category=case.category,
            suite=case.suite,
            latency_seconds=0.0,
            response={},
            error=(
                f"Setup failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        )

    def _execute_case(
        self,
        case,
        *,
        session_id,
    ):
        for turn in case.session_turns:
            try:
                self.answer_engine(
                    turn,
                    session_id=session_id,
                    progress_id=None,
                )
            except Exception as exc:
                return self._setup_failure_result(
                    case,
                    exc,
                )

        started = self.clock()

        try:
            response = self.answer_engine(
                case.question,
                session_id=session_id,
                progress_id=None,
            )
        except Exception as exc:
            finished = self.clock()

            return BenchmarkResult(
                case_id=case.case_id,
                category=case.category,
                suite=case.suite,
                latency_seconds=max(
                    0.0,
                    float(finished - started),
                ),
                response={},
                error=(
                    f"{type(exc).__name__}: {exc}"
                ),
            )

        finished = self.clock()
        latency = max(
            0.0,
            float(finished - started),
        )

        return self.evaluator(
            case,
            response,
            latency_seconds=latency,
        )

    def run(self, suite):
        if not isinstance(suite, BenchmarkSuite):
            raise ValueError(
                "BenchmarkRunner.run requires a BenchmarkSuite."
            )

        run_id = self._new_run_id()

        started_at = self._provenance_string(
            self.timestamp_provider(),
            "started timestamp",
        )
        git_commit = self._provenance_string(
            self.git_commit_provider(),
            "git commit",
        )
        model_identifier = self._provenance_string(
            self.model_identifier_provider(),
            "model identifier",
        )

        results = []

        for index, case in enumerate(
            suite.cases,
            start=1,
        ):
            session_id = self._session_id(
                run_id,
                index,
            )

            result = self._execute_case(
                case,
                session_id=session_id,
            )

            results.append(result)

        finished_at = self._provenance_string(
            self.timestamp_provider(),
            "finished timestamp",
        )

        result_tuple = tuple(results)
        summary = summarize_results(result_tuple)

        return BenchmarkRunReport(
            run_id=run_id,
            benchmark_version=suite.benchmark_version,
            schema_version=BENCHMARK_SCHEMA_VERSION,
            git_commit=git_commit,
            model_identifier=model_identifier,
            started_at=started_at,
            finished_at=finished_at,
            results=result_tuple,
            summary=summary,
        )
