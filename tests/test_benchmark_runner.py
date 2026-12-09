import json

import pytest

from app.benchmark_runner import (
    BenchmarkRunner,
    BenchmarkSuite,
    load_benchmark_suite,
)


def make_case(
    case_id="case-001",
    *,
    question="What are Hive Resource Credits?",
    session_turns=None,
    category="hive_protocol",
):
    value = {
        "case_id": case_id,
        "suite": "frozen",
        "category": category,
        "question": question,
        "expectation": {
            "status": "ok",
            "answer_contains": [
                "Resource Credits",
            ],
        },
        "tags": [
            "benchmark",
        ],
    }

    if session_turns is not None:
        value["session_turns"] = session_turns

    return value


def make_suite(cases=None, **extra):
    value = {
        "benchmark_version": "smoke-v1",
        "cases": (
            cases
            if cases is not None
            else [make_case()]
        ),
    }
    value.update(extra)
    return value


def write_json(path, value):
    path.write_text(
        json.dumps(value),
        encoding="utf-8",
    )
    return path


class RecordingEngine:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = list(responses or [])

    def __call__(
        self,
        question,
        *,
        session_id=None,
        progress_id=None,
    ):
        self.calls.append(
            {
                "question": question,
                "session_id": session_id,
                "progress_id": progress_id,
            }
        )

        if self.responses:
            response = self.responses.pop(0)

            if isinstance(response, BaseException):
                raise response

            return response

        return {
            "status": "ok",
            "grounded": True,
            "retrieval_type": "hive_protocol",
            "answer": (
                "Resource Credits regulate activity "
                "on the Hive network."
            ),
        }


@pytest.fixture
def valid_suite_dict():
    return make_suite()


@pytest.fixture
def valid_suite_file(tmp_path, valid_suite_dict):
    return write_json(
        tmp_path / "suite.json",
        valid_suite_dict,
    )


@pytest.fixture
def fake_engine():
    return RecordingEngine()


# ------------------------------------------------------------------
# Suite loading
# ------------------------------------------------------------------


def test_loads_valid_suite(valid_suite_file):
    suite = load_benchmark_suite(valid_suite_file)

    assert isinstance(suite, BenchmarkSuite)
    assert suite.benchmark_version == "smoke-v1"
    assert len(suite.cases) == 1
    assert suite.cases[0].case_id == "case-001"


def test_preserves_case_order(tmp_path):
    path = write_json(
        tmp_path / "ordered.json",
        make_suite(
            [
                make_case("case-003"),
                make_case("case-001"),
                make_case("case-002"),
            ]
        ),
    )

    suite = load_benchmark_suite(path)

    assert [
        case.case_id
        for case in suite.cases
    ] == [
        "case-003",
        "case-001",
        "case-002",
    ]


def test_rejects_malformed_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(
        '{"benchmark_version": ',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


@pytest.mark.parametrize(
    "root",
    [
        [],
        "suite",
        123,
        None,
        True,
    ],
)
def test_rejects_non_object_root(tmp_path, root):
    path = write_json(
        tmp_path / "root.json",
        root,
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


def test_requires_benchmark_version(tmp_path):
    value = make_suite()
    value.pop("benchmark_version")

    path = write_json(
        tmp_path / "missing-version.json",
        value,
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


@pytest.mark.parametrize(
    "version",
    [
        "",
        "   ",
        123,
        [],
        None,
    ],
)
def test_rejects_invalid_benchmark_version(
    tmp_path,
    version,
):
    path = write_json(
        tmp_path / "bad-version.json",
        {
            "benchmark_version": version,
            "cases": [make_case()],
        },
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


@pytest.mark.parametrize(
    "cases",
    [
        None,
        {},
        "case",
        123,
    ],
)
def test_requires_cases_list(tmp_path, cases):
    path = write_json(
        tmp_path / "bad-cases.json",
        {
            "benchmark_version": "smoke-v1",
            "cases": cases,
        },
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


def test_rejects_empty_case_list(tmp_path):
    path = write_json(
        tmp_path / "empty.json",
        make_suite([]),
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


def test_rejects_duplicate_case_ids(tmp_path):
    path = write_json(
        tmp_path / "duplicates.json",
        make_suite(
            [
                make_case("duplicate"),
                make_case("duplicate"),
            ]
        ),
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


def test_invalid_case_aborts_complete_preflight(
    tmp_path,
):
    value = make_suite(
        [
            make_case("valid-001"),
            make_case("invalid-002"),
            make_case("valid-003"),
        ]
    )
    value["cases"][1]["question"] = 123

    path = write_json(
        tmp_path / "invalid-case.json",
        value,
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


def test_rejects_unknown_suite_metadata_key(
    tmp_path,
):
    value = make_suite()
    value["benchmrk_version"] = "typo"

    path = write_json(
        tmp_path / "unknown-key.json",
        value,
    )

    with pytest.raises(ValueError):
        load_benchmark_suite(path)


# ------------------------------------------------------------------
# Engine injection and target execution
# ------------------------------------------------------------------


def test_runner_accepts_injected_answer_engine(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    results = runner.run(suite)

    assert len(results) == 1


def test_target_calls_engine_once(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert len(fake_engine.calls) == 1


def test_engine_receives_exact_question(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert fake_engine.calls[0]["question"] == (
        "What are Hive Resource Credits?"
    )


def test_engine_receives_session_id(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert fake_engine.calls[0]["session_id"]
    assert isinstance(
        fake_engine.calls[0]["session_id"],
        str,
    )


def test_engine_receives_progress_id_none(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert (
        fake_engine.calls[0]["progress_id"]
        is None
    )


def test_runner_does_not_modify_question(
    tmp_path,
    fake_engine,
):
    question = "  Explain Hive exactly as written?  "
    value = make_case(
        "exact-question",
        question=question,
    )

    path = write_json(
        tmp_path / "exact.json",
        make_suite([value]),
    )

    suite = load_benchmark_suite(path)
    loaded_question = suite.cases[0].question

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )
    runner.run(suite)

    assert fake_engine.calls[0]["question"] == (
        loaded_question
    )


# ------------------------------------------------------------------
# Session isolation
# ------------------------------------------------------------------


def test_each_case_gets_unique_session_id(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "sessions.json",
        make_suite(
            [
                make_case("case-001"),
                make_case("case-002"),
                make_case("case-003"),
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    session_ids = [
        call["session_id"]
        for call in fake_engine.calls
    ]

    assert len(session_ids) == 3
    assert len(set(session_ids)) == 3


def test_different_cases_never_share_session_id(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "isolated.json",
        make_suite(
            [
                make_case("first"),
                make_case("second"),
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert (
        fake_engine.calls[0]["session_id"]
        != fake_engine.calls[1]["session_id"]
    )


def test_session_ids_are_answer_question_safe(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    session_id = fake_engine.calls[0]["session_id"]

    assert 16 <= len(session_id) <= 128
    assert all(
        char.isalnum() or char in "_-"
        for char in session_id
    )


def test_repeated_run_uses_new_run_namespace(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)
    first_session = fake_engine.calls[-1][
        "session_id"
    ]

    runner.run(suite)
    second_session = fake_engine.calls[-1][
        "session_id"
    ]

    assert first_session != second_session


# ------------------------------------------------------------------
# Conversation setup turns
# ------------------------------------------------------------------


def test_setup_turns_execute_before_target(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "conversation.json",
        make_suite(
            [
                make_case(
                    "conversation-001",
                    question="What about the comments?",
                    session_turns=[
                        "Tell me about @futuremind.",
                        "What has that account posted?",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert [
        call["question"]
        for call in fake_engine.calls
    ] == [
        "Tell me about @futuremind.",
        "What has that account posted?",
        "What about the comments?",
    ]


def test_setup_turns_preserve_declared_order(
    tmp_path,
    fake_engine,
):
    turns = [
        "First setup turn.",
        "Second setup turn.",
        "Third setup turn.",
    ]

    path = write_json(
        tmp_path / "ordered-turns.json",
        make_suite(
            [
                make_case(
                    "conversation-002",
                    question="Target question.",
                    session_turns=turns,
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert [
        call["question"]
        for call in fake_engine.calls[:-1]
    ] == turns


def test_setup_and_target_share_session(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "shared-session.json",
        make_suite(
            [
                make_case(
                    "conversation-003",
                    question="Target.",
                    session_turns=[
                        "Setup one.",
                        "Setup two.",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    session_ids = {
        call["session_id"]
        for call in fake_engine.calls
    }

    assert len(session_ids) == 1


def test_session_id_is_stable_within_case(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "stable-session.json",
        make_suite(
            [
                make_case(
                    "conversation-004",
                    question="Target.",
                    session_turns=[
                        "One.",
                        "Two.",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    first = fake_engine.calls[0]["session_id"]

    assert all(
        call["session_id"] == first
        for call in fake_engine.calls
    )


def test_setup_turns_use_progress_id_none(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "progress.json",
        make_suite(
            [
                make_case(
                    "conversation-005",
                    question="Target.",
                    session_turns=[
                        "Setup.",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert all(
        call["progress_id"] is None
        for call in fake_engine.calls
    )


def test_setup_turns_are_not_returned_as_results(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "one-result.json",
        make_suite(
            [
                make_case(
                    "conversation-006",
                    question="Target.",
                    session_turns=[
                        "Setup one.",
                        "Setup two.",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    results = runner.run(suite)

    assert len(fake_engine.calls) == 3
    assert len(results) == 1
    assert results[0].case_id == (
        "conversation-006"
    )


def test_no_setup_calls_when_session_turns_empty(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
    )

    runner.run(suite)

    assert len(fake_engine.calls) == 1


def test_setup_exception_prevents_target_execution(
    tmp_path,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("setup failed"),
        ]
    )

    path = write_json(
        tmp_path / "setup-failure.json",
        make_suite(
            [
                make_case(
                    "conversation-007",
                    question=(
                        "TARGET MUST NOT EXECUTE"
                    ),
                    session_turns=[
                        "Setup that fails.",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
    )

    runner.run(suite)

    assert len(engine.calls) == 1
    assert all(
        call["question"]
        != "TARGET MUST NOT EXECUTE"
        for call in engine.calls
    )


def test_setup_failure_produces_failed_result(
    tmp_path,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("setup failed"),
        ]
    )

    path = write_json(
        tmp_path / "setup-result.json",
        make_suite(
            [
                make_case(
                    "conversation-008",
                    question="Target.",
                    session_turns=[
                        "Setup.",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
    )

    results = runner.run(suite)

    assert len(results) == 1
    assert results[0].case_id == (
        "conversation-008"
    )
    assert results[0].passed is False
    assert results[0].error
    assert "setup failed" in results[0].error


# ------------------------------------------------------------------
# Batch 2: Timing, evaluator integration, and failure isolation
# ------------------------------------------------------------------


class FakeClock:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return next(self.values)


class RecordingEvaluator:
    def __init__(self, result_factory=None):
        self.calls = []
        self.result_factory = result_factory

    def __call__(
        self,
        case,
        response,
        *,
        latency_seconds,
    ):
        self.calls.append(
            {
                "case": case,
                "response": response,
                "latency_seconds": latency_seconds,
            }
        )

        if self.result_factory is not None:
            return self.result_factory(
                case,
                response,
                latency_seconds,
            )

        return BenchmarkResult(
            case_id=case.case_id,
            category=case.category,
            suite=case.suite,
            latency_seconds=latency_seconds,
            response=response,
            checks=[
                BenchmarkCheck(
                    name="fake-check",
                    passed=True,
                )
            ],
        )


# These imports are intentionally here near the Batch 2 specifications.
from app.benchmark_contract import (
    BenchmarkCheck,
    BenchmarkResult,
)


# ------------------------------------------------------------------
# Target timing
# ------------------------------------------------------------------


def test_target_latency_uses_injected_clock(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    clock = FakeClock([
        100.0,
        102.5,
    ])

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        clock=clock,
    )

    results = runner.run(suite)

    assert clock.calls == 2
    assert results[0].latency_seconds == pytest.approx(
        2.5
    )


def test_target_latency_records_elapsed_time(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        clock=FakeClock([
            10.25,
            14.75,
        ]),
    )

    result = runner.run(suite)[0]

    assert result.latency_seconds == pytest.approx(
        4.5
    )


def test_setup_turns_do_not_consume_target_clock(
    tmp_path,
    fake_engine,
):
    path = write_json(
        tmp_path / "setup-timing.json",
        make_suite(
            [
                make_case(
                    "conversation-timing",
                    question="Measured target.",
                    session_turns=[
                        "Setup one.",
                        "Setup two.",
                    ],
                    category="conversation",
                )
            ]
        ),
    )

    suite = load_benchmark_suite(path)
    clock = FakeClock([
        20.0,
        23.0,
    ])

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        clock=clock,
    )

    result = runner.run(suite)[0]

    assert len(fake_engine.calls) == 3
    assert clock.calls == 2
    assert result.latency_seconds == pytest.approx(
        3.0
    )


def test_evaluator_time_is_not_in_target_latency(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    evaluator = RecordingEvaluator()
    clock = FakeClock([
        50.0,
        51.25,
    ])

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        evaluator=evaluator,
        clock=clock,
    )

    result = runner.run(suite)[0]

    assert clock.calls == 2
    assert result.latency_seconds == pytest.approx(
        1.25
    )
    assert evaluator.calls[0][
        "latency_seconds"
    ] == pytest.approx(1.25)


def test_target_exception_records_elapsed_time(
    valid_suite_file,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("target exploded"),
        ]
    )
    clock = FakeClock([
        100.0,
        107.75,
    ])

    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=clock,
    )

    result = runner.run(suite)[0]

    assert result.passed is False
    assert result.latency_seconds == pytest.approx(
        7.75
    )


def test_negative_elapsed_time_is_not_reported(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        clock=FakeClock([
            10.0,
            9.0,
        ]),
    )

    result = runner.run(suite)[0]

    assert result.latency_seconds >= 0.0


# ------------------------------------------------------------------
# Evaluator integration
# ------------------------------------------------------------------


def test_target_response_passed_to_evaluator_unchanged(
    valid_suite_file,
):
    response = {
        "status": "ok",
        "grounded": True,
        "retrieval_type": "hive_protocol",
        "answer": "Exact response object.",
        "custom_field": {
            "keep": "me",
        },
    }

    engine = RecordingEngine(
        responses=[response]
    )
    evaluator = RecordingEvaluator()

    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=engine,
        evaluator=evaluator,
        clock=FakeClock([
            1.0,
            2.0,
        ]),
    )

    runner.run(suite)

    assert len(evaluator.calls) == 1
    assert evaluator.calls[0]["response"] is response


def test_case_passed_to_evaluator_unchanged(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    original_case = suite.cases[0]
    evaluator = RecordingEvaluator()

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        evaluator=evaluator,
        clock=FakeClock([
            1.0,
            2.0,
        ]),
    )

    runner.run(suite)

    assert evaluator.calls[0]["case"] is original_case


def test_exact_latency_passed_to_evaluator(
    valid_suite_file,
    fake_engine,
):
    suite = load_benchmark_suite(
        valid_suite_file
    )
    evaluator = RecordingEvaluator()

    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        evaluator=evaluator,
        clock=FakeClock([
            40.0,
            43.125,
        ]),
    )

    runner.run(suite)

    assert evaluator.calls[0][
        "latency_seconds"
    ] == pytest.approx(3.125)


def test_runner_returns_evaluator_result_object(
    valid_suite_file,
    fake_engine,
):
    sentinel = BenchmarkResult(
        case_id="sentinel",
        category="reasoning",
        suite="frozen",
        latency_seconds=123.0,
        response={"sentinel": True},
        checks=[
            BenchmarkCheck(
                name="sentinel",
                passed=True,
            )
        ],
    )

    def evaluator(
        case,
        response,
        *,
        latency_seconds,
    ):
        return sentinel

    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        evaluator=evaluator,
        clock=FakeClock([
            1.0,
            2.0,
        ]),
    )

    results = runner.run(suite)

    assert results[0] is sentinel


@pytest.mark.parametrize(
    "passed",
    [
        True,
        False,
    ],
)
def test_runner_does_not_override_evaluator_outcome(
    valid_suite_file,
    fake_engine,
    passed,
):
    checks = [
        BenchmarkCheck(
            name="controlled",
            passed=passed,
        )
    ]

    sentinel = BenchmarkResult(
        case_id="case-001",
        category="hive_protocol",
        suite="frozen",
        latency_seconds=1.0,
        response={"status": "ok"},
        checks=checks,
    )

    def evaluator(
        case,
        response,
        *,
        latency_seconds,
    ):
        return sentinel

    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=fake_engine,
        evaluator=evaluator,
        clock=FakeClock([
            1.0,
            2.0,
        ]),
    )

    result = runner.run(suite)[0]

    assert result.passed is passed


def test_evaluator_called_once_per_successful_target(
    tmp_path,
):
    path = write_json(
        tmp_path / "three-cases.json",
        make_suite(
            [
                make_case("eval-001"),
                make_case("eval-002"),
                make_case("eval-003"),
            ]
        ),
    )

    engine = RecordingEngine()
    evaluator = RecordingEvaluator()

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
        evaluator=evaluator,
        clock=FakeClock([
            1.0, 2.0,
            3.0, 4.0,
            5.0, 6.0,
        ]),
    )

    results = runner.run(suite)

    assert len(results) == 3
    assert len(evaluator.calls) == 3


def test_evaluator_not_called_when_target_engine_raises(
    valid_suite_file,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("target failed"),
        ]
    )
    evaluator = RecordingEvaluator()

    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=engine,
        evaluator=evaluator,
        clock=FakeClock([
            1.0,
            2.0,
        ]),
    )

    result = runner.run(suite)[0]

    assert result.passed is False
    assert evaluator.calls == []


# ------------------------------------------------------------------
# Malformed response handoff
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "response",
    [
        None,
        "",
        [],
        123,
        True,
        {},
    ],
)
def test_malformed_engine_response_reaches_evaluator(
    valid_suite_file,
    response,
):
    engine = RecordingEngine(
        responses=[response]
    )
    evaluator = RecordingEvaluator()

    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=engine,
        evaluator=evaluator,
        clock=FakeClock([
            1.0,
            2.0,
        ]),
    )

    runner.run(suite)

    assert len(evaluator.calls) == 1
    assert evaluator.calls[0]["response"] is response


# ------------------------------------------------------------------
# Failure isolation
# ------------------------------------------------------------------


def test_target_engine_exception_becomes_failed_result(
    valid_suite_file,
):
    engine = RecordingEngine(
        responses=[
            RuntimeError("model unavailable"),
        ]
    )

    suite = load_benchmark_suite(
        valid_suite_file
    )
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=FakeClock([
            2.0,
            3.5,
        ]),
    )

    result = runner.run(suite)[0]

    assert result.passed is False
    assert result.error
    assert "RuntimeError" in result.error
    assert "model unavailable" in result.error


def test_one_case_exception_does_not_abort_remaining_cases(
    tmp_path,
):
    path = write_json(
        tmp_path / "isolated-failure.json",
        make_suite(
            [
                make_case("failure-001"),
                make_case("failure-002"),
                make_case("failure-003"),
            ]
        ),
    )

    engine = RecordingEngine(
        responses=[
            {
                "status": "ok",
                "answer": "Resource Credits first.",
            },
            RuntimeError("middle failed"),
            {
                "status": "ok",
                "answer": "Resource Credits third.",
            },
        ]
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=FakeClock([
            1.0, 2.0,
            3.0, 4.0,
            5.0, 6.0,
        ]),
    )

    results = runner.run(suite)

    assert len(results) == 3
    assert results[0].case_id == "failure-001"
    assert results[1].case_id == "failure-002"
    assert results[2].case_id == "failure-003"
    assert results[1].passed is False
    assert "middle failed" in results[1].error
    assert len(engine.calls) == 3


def test_multiple_failed_cases_are_all_recorded(
    tmp_path,
):
    path = write_json(
        tmp_path / "multiple-failures.json",
        make_suite(
            [
                make_case("multi-001"),
                make_case("multi-002"),
                make_case("multi-003"),
            ]
        ),
    )

    engine = RecordingEngine(
        responses=[
            RuntimeError("first failure"),
            RuntimeError("second failure"),
            RuntimeError("third failure"),
        ]
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=FakeClock([
            1.0, 2.0,
            3.0, 4.0,
            5.0, 6.0,
        ]),
    )

    results = runner.run(suite)

    assert len(results) == 3
    assert all(
        result.passed is False
        for result in results
    )
    assert [
        result.case_id
        for result in results
    ] == [
        "multi-001",
        "multi-002",
        "multi-003",
    ]


def test_target_error_does_not_contaminate_next_session(
    tmp_path,
):
    path = write_json(
        tmp_path / "error-session.json",
        make_suite(
            [
                make_case("error-session-001"),
                make_case("error-session-002"),
            ]
        ),
    )

    engine = RecordingEngine(
        responses=[
            RuntimeError("first failed"),
            {
                "status": "ok",
                "answer": "Resource Credits recovered.",
            },
        ]
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=FakeClock([
            1.0, 2.0,
            3.0, 4.0,
        ]),
    )

    runner.run(suite)

    assert len(engine.calls) == 2
    assert (
        engine.calls[0]["session_id"]
        != engine.calls[1]["session_id"]
    )


def test_setup_failure_does_not_abort_later_case(
    tmp_path,
):
    path = write_json(
        tmp_path / "setup-isolation.json",
        make_suite(
            [
                make_case(
                    "setup-fail",
                    question="Do not execute target.",
                    session_turns=[
                        "Failing setup.",
                    ],
                    category="conversation",
                ),
                make_case(
                    "after-setup-fail",
                ),
            ]
        ),
    )

    engine = RecordingEngine(
        responses=[
            RuntimeError("setup exploded"),
            {
                "status": "ok",
                "answer": "Resource Credits recovered.",
            },
        ]
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=FakeClock([
            10.0,
            11.0,
        ]),
    )

    results = runner.run(suite)

    assert len(results) == 2
    assert results[0].passed is False
    assert "setup exploded" in results[0].error
    assert results[1].case_id == (
        "after-setup-fail"
    )
    assert len(engine.calls) == 2
    assert (
        engine.calls[1]["question"]
        == "What are Hive Resource Credits?"
    )


def test_every_case_produces_exactly_one_result(
    tmp_path,
):
    path = write_json(
        tmp_path / "complete-results.json",
        make_suite(
            [
                make_case("complete-001"),
                make_case("complete-002"),
                make_case("complete-003"),
                make_case("complete-004"),
            ]
        ),
    )

    engine = RecordingEngine(
        responses=[
            {
                "status": "ok",
                "answer": "Resource Credits one.",
            },
            RuntimeError("two failed"),
            {
                "status": "ok",
                "answer": "Resource Credits three.",
            },
            RuntimeError("four failed"),
        ]
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=FakeClock([
            1.0, 2.0,
            3.0, 4.0,
            5.0, 6.0,
            7.0, 8.0,
        ]),
    )

    results = runner.run(suite)

    assert len(results) == len(suite.cases)
    assert [
        result.case_id
        for result in results
    ] == [
        case.case_id
        for case in suite.cases
    ]


def test_failed_case_is_not_silently_omitted(
    tmp_path,
):
    path = write_json(
        tmp_path / "no-omission.json",
        make_suite(
            [
                make_case("keep-001"),
                make_case("keep-002"),
            ]
        ),
    )

    engine = RecordingEngine(
        responses=[
            RuntimeError("must remain visible"),
            {
                "status": "ok",
                "answer": "Resource Credits.",
            },
        ]
    )

    suite = load_benchmark_suite(path)
    runner = BenchmarkRunner(
        answer_engine=engine,
        clock=FakeClock([
            1.0, 2.0,
            3.0, 4.0,
        ]),
    )

    results = runner.run(suite)

    assert len(results) == 2
    assert results[0].case_id == "keep-001"
    assert results[0].passed is False
    assert "must remain visible" in results[0].error
