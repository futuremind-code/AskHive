"""Execution runner for Ask Hive intelligence benchmarks."""

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.benchmark_contract import (
    BenchmarkCase,
    BenchmarkResult,
)
from app.benchmark_evaluator import evaluate_response


SUITE_KEYS = frozenset({
    "benchmark_version",
    "cases",
})


@dataclass(frozen=True)
class BenchmarkSuite:
    benchmark_version: str
    cases: tuple[BenchmarkCase, ...]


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

        self.answer_engine = answer_engine
        self.evaluator = evaluator
        self.clock = clock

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

        return results
