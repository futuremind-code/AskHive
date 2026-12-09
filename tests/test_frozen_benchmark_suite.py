from pathlib import Path

from app.benchmark_runner import load_benchmark_suite


SUITE_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "cases"
    / "frozen-v1.json"
)


def load_suite():
    return load_benchmark_suite(SUITE_PATH)


def test_frozen_v1_loads():
    suite = load_suite()

    assert suite.benchmark_version == "frozen-v1"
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


def test_every_case_declares_expectations():
    suite = load_suite()

    assert all(
        case.expectation.has_checks
        for case in suite.cases
    )


def test_protocol_cases_require_grounding():
    suite = load_suite()

    protocol_cases = [
        case
        for case in suite.cases
        if case.category == "hive_protocol"
    ]

    assert protocol_cases

    assert all(
        case.expectation.grounded is True
        for case in protocol_cases
    )

    assert all(
        case.expectation.retrieval_type
        == "protocol_evidence_contract"
        for case in protocol_cases
    )


def test_identity_cases_do_not_claim_external_grounding():
    suite = load_suite()

    identity_cases = [
        case
        for case in suite.cases
        if "identity" in case.tags
    ]

    assert identity_cases

    assert all(
        case.expectation.grounded is False
        for case in identity_cases
    )


def test_every_case_has_tags():
    suite = load_suite()

    assert all(case.tags for case in suite.cases)
