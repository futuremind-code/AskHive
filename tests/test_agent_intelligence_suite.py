from pathlib import Path

from app.benchmark_runner import load_benchmark_suite


SUITE_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "cases"
    / "agent-intelligence-v1.json"
)


def load_suite():
    return load_benchmark_suite(SUITE_PATH)


def test_agent_intelligence_v1_loads():
    suite = load_suite()

    assert suite.benchmark_version == "agent-intelligence-v1"
    assert len(suite.cases) == 7


def test_all_cases_are_frozen():
    suite = load_suite()

    assert all(
        case.suite == "frozen"
        for case in suite.cases
    )


def test_case_ids_are_unique():
    suite = load_suite()

    case_ids = [
        case.case_id
        for case in suite.cases
    ]

    assert len(case_ids) == len(set(case_ids))


def test_every_case_has_expectations():
    suite = load_suite()

    assert all(
        case.expectation.has_checks
        for case in suite.cases
    )


def test_every_case_has_tags():
    suite = load_suite()

    assert all(
        case.tags
        for case in suite.cases
    )


def test_suite_contains_tool_selection_cases():
    suite = load_suite()

    assert any(
        "tool-selection" in case.tags
        for case in suite.cases
    )


def test_suite_contains_tool_avoidance_cases():
    suite = load_suite()

    assert any(
        "tool-avoidance" in case.tags
        for case in suite.cases
    )


def test_suite_contains_memory_cases():
    suite = load_suite()

    memory_cases = [
        case
        for case in suite.cases
        if "memory" in case.tags
    ]

    assert len(memory_cases) == 2

    assert all(
        case.session_turns
        for case in memory_cases
    )


def test_suite_contains_evidence_boundary_cases():
    suite = load_suite()

    boundary_cases = [
        case
        for case in suite.cases
        if "evidence-boundary" in case.tags
    ]

    assert len(boundary_cases) == 2


def test_no_case_requires_live_suite():
    suite = load_suite()

    assert not any(
        case.suite == "live"
        for case in suite.cases
    )


def test_known_baseline_failure_is_explicitly_tagged():
    suite = load_suite()

    known_failures = [
        case.case_id
        for case in suite.cases
        if "known-baseline-failure" in case.tags
    ]

    assert known_failures == [
        "casual-temporal-001",
    ]


def test_zero_tool_expectations_are_explicit():
    suite = load_suite()

    zero_tool_cases = [
        case
        for case in suite.cases
        if "tool-avoidance" in case.tags
    ]

    assert zero_tool_cases

    assert all(
        case.expectation.tools_used_exact == ()
        for case in zero_tool_cases
    )


def test_protocol_intelligence_cases_use_protocol_tool():
    suite = load_suite()

    protocol_cases = [
        case
        for case in suite.cases
        if (
            case.expectation.retrieval_type
            == "protocol_evidence_contract"
        )
    ]

    assert len(protocol_cases) == 3

    assert all(
        case.expectation.tools_used_exact
        == ("get_hive_protocol_facts",)
        for case in protocol_cases
    )
