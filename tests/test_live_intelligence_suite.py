from pathlib import Path

from app.benchmark_runner import load_benchmark_suite


SUITE_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "cases"
    / "live-intelligence-v1.json"
)


def load_suite():
    return load_benchmark_suite(SUITE_PATH)


def test_live_intelligence_v1_loads():
    suite = load_suite()

    assert suite.benchmark_version == "live-intelligence-v1"
    assert len(suite.cases) == 8


def test_every_case_is_live():
    suite = load_suite()

    assert all(
        case.suite == "live"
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


def test_suite_covers_hive_and_web():
    suite = load_suite()

    categories = {
        case.category
        for case in suite.cases
    }

    assert "hive_retrieval" in categories
    assert "web_research" in categories


def test_live_cases_do_not_freeze_external_content():
    suite = load_suite()

    unstable_phrases = (
        "stoodkev",
        "mahdiyari",
        "Google",
        "OpenAI",
        "Anthropic",
        "Ask Hive - Development",
    )

    for case in suite.cases:
        phrases = (
            case.expectation.answer_contains
            + case.expectation.answer_excludes
        )

        for phrase in phrases:
            assert not any(
                unstable.casefold()
                in phrase.casefold()
                for unstable in unstable_phrases
            )


def test_witness_case_requires_live_hive_tool():
    suite = load_suite()

    case = next(
        case
        for case in suite.cases
        if case.case_id
        == "live-witness-state-001"
    )

    assert (
        case.expectation.retrieval_type
        == "witness_state"
    )
    assert (
        case.expectation.tools_used_exact
        == ("get_current_hive_witness_state",)
    )


def test_current_block_producer_requires_live_hive_tool():
    suite = load_suite()

    case = next(
        case
        for case in suite.cases
        if case.case_id
        == "live-current-block-producer-001"
    )

    assert (
        case.expectation.retrieval_type
        == "witness_state"
    )
    assert (
        case.expectation.tools_used_exact
        == ("get_current_hive_witness_state",)
    )
    assert (
        "get_web_search"
        in case.expectation.tools_used_excludes
    )


def test_known_baseline_failure_is_explicit():
    suite = load_suite()

    known_failures = [
        case.case_id
        for case in suite.cases
        if "known-baseline-failure" in case.tags
    ]

    assert known_failures == [
        "live-current-block-producer-001",
    ]


def test_web_cases_require_web_search():
    suite = load_suite()

    web_cases = [
        case
        for case in suite.cases
        if case.category == "web_research"
    ]

    assert len(web_cases) == 2

    assert all(
        case.expectation.tools_used_exact
        == ("get_web_search",)
        for case in web_cases
    )


def test_web_cases_require_source_presentation():
    suite = load_suite()

    web_cases = [
        case
        for case in suite.cases
        if case.category == "web_research"
    ]

    for case in web_cases:
        assert "Sources:" in (
            case.expectation.answer_contains
        )
        assert "[1]" in (
            case.expectation.answer_contains
        )


def test_live_suite_does_not_grade_latency():
    suite = load_suite()

    for case in suite.cases:
        assert not hasattr(
            case.expectation,
            "max_latency_seconds",
        )


def test_live_suite_contains_bare_and_explicit_rc_cases():
    suite = load_suite()

    case_ids = {
        case.case_id
        for case in suite.cases
    }

    assert "live-rc-bare-account-001" in case_ids
    assert "live-rc-explicit-account-001" in case_ids


def test_rc_account_forms_require_same_live_contract():
    suite = load_suite()

    case_ids = (
        "live-rc-bare-account-001",
        "live-rc-explicit-account-001",
    )

    cases = [
        next(
            case
            for case in suite.cases
            if case.case_id == case_id
        )
        for case_id in case_ids
    ]

    for case in cases:
        assert (
            case.expectation.retrieval_type
            == "resource_credit_state"
        )
        assert (
            case.expectation.tools_used_exact
            == ("get_hive_resource_credits",)
        )

        for phrase in (
            "Available now:",
            "Available RC:",
            "Maximum RC:",
            "Live data: Hive RC API",
        ):
            assert (
                phrase
                in case.expectation.answer_contains
            )


def test_rc_account_forms_differ_only_by_account_syntax():
    suite = load_suite()

    bare = next(
        case
        for case in suite.cases
        if case.case_id
        == "live-rc-bare-account-001"
    )
    explicit = next(
        case
        for case in suite.cases
        if case.case_id
        == "live-rc-explicit-account-001"
    )

    assert bare.question == (
        "How much RC does futuremind have?"
    )
    assert explicit.question == (
        "How much RC does @futuremind have?"
    )

    assert (
        bare.expectation.retrieval_type
        == explicit.expectation.retrieval_type
    )
    assert (
        bare.expectation.tools_used_exact
        == explicit.expectation.tools_used_exact
    )
    assert (
        bare.expectation.answer_contains
        == explicit.expectation.answer_contains
    )
