from pathlib import Path

from app.benchmark_runner import load_benchmark_suite


SUITE_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "cases"
    / "agent-intelligence-v2.json"
)


def load_suite():
    return load_benchmark_suite(SUITE_PATH)


def test_agent_intelligence_v2_loads():
    suite = load_suite()

    assert suite.benchmark_version == (
        "agent-intelligence-v2"
    )
    assert len(suite.cases) == 8


def test_v2_case_ids_are_unique():
    suite = load_suite()

    case_ids = [
        case.case_id
        for case in suite.cases
    ]

    assert len(case_ids) == len(set(case_ids))


def test_v2_every_case_has_expectations():
    suite = load_suite()

    assert all(
        case.expectation.has_checks
        for case in suite.cases
    )


def test_v2_every_case_is_tagged_v2():
    suite = load_suite()

    assert all(
        "v2" in case.tags
        for case in suite.cases
    )


def test_v2_covers_required_intelligence_categories():
    suite = load_suite()

    categories = {
        case.category
        for case in suite.cases
    }

    assert categories == {
        "reasoning",
        "conversation",
        "hive_retrieval",
        "web_research",
    }


def test_v2_includes_frozen_and_live_cases():
    suite = load_suite()

    suites = {
        case.suite
        for case in suite.cases
    }

    assert suites == {
        "frozen",
        "live",
    }


def test_deep_research_requires_search_then_extract():
    suite = load_suite()

    case = next(
        case
        for case in suite.cases
        if case.case_id
        == "v2-web-deep-research-001"
    )

    assert case.expectation.tools_used_exact == (
        "get_web_search",
        "get_web_extract",
    )


def test_mixed_evidence_requires_all_three_tools():
    suite = load_suite()

    case = next(
        case
        for case in suite.cases
        if case.case_id
        == "v2-mixed-hive-web-evidence-001"
    )

    assert set(
        case.expectation.tools_used_contains
    ) == {
        "get_hive_protocol_facts",
        "get_web_search",
        "get_web_extract",
    }


def test_no_tool_cases_require_exact_empty_trajectory():
    suite = load_suite()

    no_tool_ids = {
        "v2-current-subjective-no-tools-001",
        "v2-research-metaphor-no-tools-001",
        "v2-memory-across-live-route-001",
    }

    selected = [
        case
        for case in suite.cases
        if case.case_id in no_tool_ids
    ]

    assert len(selected) == len(no_tool_ids)

    assert all(
        case.expectation.tools_used_exact == ()
        for case in selected
    )


def test_live_static_witness_case_forbids_web_search():
    suite = load_suite()

    case = next(
        case
        for case in suite.cases
        if case.case_id
        == "v2-live-static-witness-001"
    )

    assert (
        "get_current_hive_witness_state"
        in case.expectation.tools_used_contains
    )
    assert (
        "get_hive_protocol_facts"
        in case.expectation.tools_used_contains
    )
    assert (
        "get_web_search"
        in case.expectation.tools_used_excludes
    )
