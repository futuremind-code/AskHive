import unittest

from app.benchmark_contract import BenchmarkCase
from app.benchmark_evaluator import evaluate_response


class BenchmarkEvaluatorTests(unittest.TestCase):
    def case(self, expectation=None):
        return BenchmarkCase.from_dict(
            {
                "case_id": "test-001",
                "suite": "frozen",
                "category": "hive_protocol",
                "question": "What are Resource Credits?",
                "expectation": expectation or {
                    "status": "ok",
                    "grounded": True,
                    "retrieval_type": "hive_protocol",
                    "answer_contains": [
                        "Resource Credits",
                    ],
                    "answer_excludes": [
                        "cannot browse",
                    ],
                },
            }
        )

    def response(self):
        return {
            "status": "ok",
            "grounded": True,
            "retrieval_type": "hive_protocol",
            "answer": (
                "Resource Credits regulate transaction "
                "activity on Hive."
            ),
        }

    def test_matching_response_passes(self):
        result = evaluate_response(
            self.case(),
            self.response(),
            latency_seconds=1.25,
        )

        self.assertTrue(result.passed)
        self.assertEqual(len(result.checks), 5)

    def test_wrong_status_fails(self):
        response = self.response()
        response["status"] = "error"

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)
        failed = [
            check
            for check in result.checks
            if not check.passed
        ]
        self.assertEqual(failed[0].name, "status")

    def test_wrong_grounding_fails(self):
        response = self.response()
        response["grounded"] = False

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

    def test_wrong_retrieval_type_fails(self):
        response = self.response()
        response["retrieval_type"] = "web_search"

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

    def test_required_phrase_is_case_insensitive(self):
        response = self.response()
        response["answer"] = "RESOURCE CREDITS are available."

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        contains = [
            check
            for check in result.checks
            if check.name.startswith("answer_contains:")
        ][0]

        self.assertTrue(contains.passed)

    def test_missing_required_phrase_fails(self):
        response = self.response()
        response["answer"] = "Hive has transaction capacity."

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

    def test_forbidden_phrase_fails(self):
        response = self.response()
        response["answer"] = (
            "Resource Credits exist, but I cannot browse."
        )

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        excluded = [
            check
            for check in result.checks
            if check.name.startswith("answer_excludes:")
        ][0]

        self.assertFalse(excluded.passed)

    def test_non_dictionary_response_becomes_error(self):
        result = evaluate_response(
            self.case(),
            "not a dictionary",
            latency_seconds=0.2,
        )

        self.assertFalse(result.passed)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.response, {})

    def test_latency_is_recorded_but_not_scored(self):
        fast = evaluate_response(
            self.case(),
            self.response(),
            latency_seconds=0.1,
        )
        slow = evaluate_response(
            self.case(),
            self.response(),
            latency_seconds=99.0,
        )

        self.assertTrue(fast.passed)
        self.assertTrue(slow.passed)
        self.assertEqual(fast.latency_seconds, 0.1)
        self.assertEqual(slow.latency_seconds, 99.0)

    def test_only_declared_expectations_are_scored(self):
        case = self.case(
            {
                "answer_contains": [
                    "Resource Credits",
                ],
            }
        )

        result = evaluate_response(
            case,
            {
                "answer": "Resource Credits exist.",
            },
            latency_seconds=0.5,
        )

        self.assertTrue(result.passed)
        self.assertEqual(len(result.checks), 1)
        self.assertTrue(
            result.checks[0].name.startswith(
                "answer_contains:"
            )
        )

    def test_missing_status_fails_when_status_is_expected(self):
        response = self.response()
        response.pop("status")

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        status = next(
            check
            for check in result.checks
            if check.name == "status"
        )

        self.assertFalse(status.passed)
        self.assertEqual(status.expected, "ok")
        self.assertIsNone(status.actual)

    def test_missing_grounded_fails_when_grounded_is_expected(self):
        response = self.response()
        response.pop("grounded")

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        grounded = next(
            check
            for check in result.checks
            if check.name == "grounded"
        )

        self.assertFalse(grounded.passed)
        self.assertTrue(grounded.expected)
        self.assertIsNone(grounded.actual)

    def test_missing_retrieval_type_fails_when_expected(self):
        response = self.response()
        response.pop("retrieval_type")

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        retrieval = next(
            check
            for check in result.checks
            if check.name == "retrieval_type"
        )

        self.assertFalse(retrieval.passed)
        self.assertEqual(
            retrieval.expected,
            "hive_protocol",
        )
        self.assertIsNone(retrieval.actual)

    def test_missing_answer_fails_required_phrase_check(self):
        response = self.response()
        response.pop("answer")

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        contains = next(
            check
            for check in result.checks
            if check.name.startswith("answer_contains:")
        )

        self.assertFalse(contains.passed)
        self.assertEqual(contains.actual, "")

    def test_missing_answer_can_pass_exclusion_only_case(self):
        case = self.case(
            {
                "answer_excludes": [
                    "cannot browse",
                ],
            }
        )

        result = evaluate_response(
            case,
            {
                "status": "ok",
            },
            latency_seconds=1.0,
        )

        self.assertTrue(result.passed)
        self.assertEqual(len(result.checks), 1)

    def test_null_status_fails_when_status_is_expected(self):
        response = self.response()
        response["status"] = None

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        status = next(
            check
            for check in result.checks
            if check.name == "status"
        )

        self.assertFalse(status.passed)
        self.assertEqual(status.expected, "ok")
        self.assertIsNone(status.actual)

    def test_null_grounded_fails_when_grounded_is_expected(self):
        response = self.response()
        response["grounded"] = None

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        grounded = next(
            check
            for check in result.checks
            if check.name == "grounded"
        )

        self.assertFalse(grounded.passed)
        self.assertTrue(grounded.expected)
        self.assertIsNone(grounded.actual)

    def test_null_retrieval_type_fails_when_expected(self):
        response = self.response()
        response["retrieval_type"] = None

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        retrieval = next(
            check
            for check in result.checks
            if check.name == "retrieval_type"
        )

        self.assertFalse(retrieval.passed)
        self.assertEqual(
            retrieval.expected,
            "hive_protocol",
        )
        self.assertIsNone(retrieval.actual)

    def test_null_answer_fails_required_phrase_check(self):
        response = self.response()
        response["answer"] = None

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        contains = next(
            check
            for check in result.checks
            if check.name.startswith("answer_contains:")
        )

        self.assertFalse(contains.passed)
        self.assertEqual(contains.actual, "")

    def test_null_answer_can_pass_exclusion_only_case(self):
        case = self.case(
            {
                "answer_excludes": [
                    "cannot browse",
                ],
            }
        )

        result = evaluate_response(
            case,
            {
                "status": "ok",
                "answer": None,
            },
            latency_seconds=1.0,
        )

        self.assertTrue(result.passed)
        self.assertEqual(len(result.checks), 1)

    def test_empty_status_fails_when_status_is_expected(self):
        response = self.response()
        response["status"] = ""

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        status = next(
            check
            for check in result.checks
            if check.name == "status"
        )

        self.assertFalse(status.passed)
        self.assertEqual(status.expected, "ok")
        self.assertEqual(status.actual, "")

    def test_empty_retrieval_type_fails_when_expected(self):
        response = self.response()
        response["retrieval_type"] = ""

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        retrieval = next(
            check
            for check in result.checks
            if check.name == "retrieval_type"
        )

        self.assertFalse(retrieval.passed)
        self.assertEqual(
            retrieval.expected,
            "hive_protocol",
        )
        self.assertEqual(retrieval.actual, "")

    def test_empty_answer_fails_required_phrase_check(self):
        response = self.response()
        response["answer"] = ""

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        contains = next(
            check
            for check in result.checks
            if check.name.startswith("answer_contains:")
        )

        self.assertFalse(contains.passed)
        self.assertEqual(contains.actual, "")

    def test_whitespace_answer_fails_required_phrase_check(self):
        response = self.response()
        response["answer"] = "   "

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        contains = next(
            check
            for check in result.checks
            if check.name.startswith("answer_contains:")
        )

        self.assertFalse(contains.passed)

    def test_empty_answer_can_pass_exclusion_only_case(self):
        case = self.case(
            {
                "answer_excludes": [
                    "cannot browse",
                ],
            }
        )

        result = evaluate_response(
            case,
            {
                "status": "ok",
                "answer": "",
            },
            latency_seconds=1.0,
        )

        self.assertTrue(result.passed)
        self.assertEqual(len(result.checks), 1)

    def test_string_grounded_true_fails_boolean_expectation(self):
        response = self.response()
        response["grounded"] = "true"

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        grounded = next(
            check
            for check in result.checks
            if check.name == "grounded"
        )

        self.assertFalse(grounded.passed)
        self.assertTrue(grounded.expected)
        self.assertEqual(grounded.actual, "true")

    def test_integer_one_grounded_fails_boolean_expectation(self):
        response = self.response()
        response["grounded"] = 1

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        grounded = next(
            check
            for check in result.checks
            if check.name == "grounded"
        )

        self.assertFalse(grounded.passed)
        self.assertIs(grounded.expected, True)
        self.assertEqual(grounded.actual, 1)

    def test_zero_grounded_fails_boolean_expectation(self):
        response = self.response()
        response["grounded"] = 0

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        grounded = next(
            check
            for check in result.checks
            if check.name == "grounded"
        )

        self.assertFalse(grounded.passed)
        self.assertIs(grounded.expected, True)
        self.assertEqual(grounded.actual, 0)

    def test_integer_status_fails_string_expectation(self):
        response = self.response()
        response["status"] = 200

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        status = next(
            check
            for check in result.checks
            if check.name == "status"
        )

        self.assertFalse(status.passed)
        self.assertEqual(status.expected, "ok")
        self.assertEqual(status.actual, 200)

    def test_list_retrieval_type_fails_string_expectation(self):
        response = self.response()
        response["retrieval_type"] = ["hive_protocol"]

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

        retrieval = next(
            check
            for check in result.checks
            if check.name == "retrieval_type"
        )

        self.assertFalse(retrieval.passed)
        self.assertEqual(
            retrieval.actual,
            ["hive_protocol"],
        )

    def test_dictionary_retrieval_type_fails_string_expectation(self):
        response = self.response()
        response["retrieval_type"] = {
            "type": "hive_protocol",
        }

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

    def test_list_answer_does_not_satisfy_required_phrase(self):
        response = self.response()
        response["answer"] = [
            "Resource Credits",
        ]

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)

    def test_dictionary_answer_does_not_satisfy_required_phrase(self):
        response = self.response()
        response["answer"] = {
            "text": "Resource Credits",
        }

        result = evaluate_response(
            self.case(),
            response,
            latency_seconds=1.0,
        )

        self.assertFalse(result.passed)


if __name__ == "__main__":
    unittest.main()


class BenchmarkToolTrajectoryEvaluatorTests(
    BenchmarkEvaluatorTests
):
    def tool_case(self, expectation):
        return self.case(expectation)

    def tool_response(self, tools_used=None):
        response = {
            "status": "ok",
            "grounded": True,
            "retrieval_type": "web_search",
            "answer": "Grounded research answer.",
        }

        if tools_used is not None:
            response["tools_used"] = tools_used

        return response

    def check_named(self, result, name):
        return next(
            check
            for check in result.checks
            if check.name == name
        )

    def test_required_tool_present_passes(self):
        case = self.tool_case({
            "tools_used_contains": [
                "get_web_search",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_search",
                "get_web_extract",
            ]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_contains:get_web_search",
        )

        self.assertTrue(check.passed)
        self.assertTrue(result.passed)

    def test_required_tool_missing_fails(self):
        case = self.tool_case({
            "tools_used_contains": [
                "get_web_extract",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_search",
            ]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_contains:get_web_extract",
        )

        self.assertFalse(check.passed)
        self.assertFalse(result.passed)

    def test_forbidden_tool_absent_passes(self):
        case = self.tool_case({
            "tools_used_excludes": [
                "get_hive_account",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_search",
            ]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_excludes:get_hive_account",
        )

        self.assertTrue(check.passed)
        self.assertTrue(result.passed)

    def test_forbidden_tool_used_fails(self):
        case = self.tool_case({
            "tools_used_excludes": [
                "get_hive_account",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_search",
                "get_hive_account",
            ]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_excludes:get_hive_account",
        )

        self.assertFalse(check.passed)
        self.assertFalse(result.passed)

    def test_exact_ordered_trajectory_passes(self):
        expected = [
            "get_web_search",
            "get_web_extract",
        ]
        case = self.tool_case({
            "tools_used_exact": expected,
        })

        result = evaluate_response(
            case,
            self.tool_response(expected),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_exact",
        )

        self.assertTrue(check.passed)
        self.assertEqual(
            check.expected,
            tuple(expected),
        )
        self.assertEqual(
            check.actual,
            tuple(expected),
        )
        self.assertTrue(result.passed)

    def test_exact_trajectory_wrong_order_fails(self):
        case = self.tool_case({
            "tools_used_exact": [
                "get_web_search",
                "get_web_extract",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_extract",
                "get_web_search",
            ]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_exact",
        )

        self.assertFalse(check.passed)
        self.assertFalse(result.passed)

    def test_exact_trajectory_extra_tool_fails(self):
        case = self.tool_case({
            "tools_used_exact": [
                "get_web_search",
                "get_web_extract",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_search",
                "get_web_extract",
                "get_hive_account",
            ]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_exact",
        )

        self.assertFalse(check.passed)
        self.assertFalse(result.passed)

    def test_explicit_zero_tool_trajectory_passes(self):
        case = self.tool_case({
            "tools_used_exact": [],
        })

        result = evaluate_response(
            case,
            self.tool_response([]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_exact",
        )

        self.assertTrue(check.passed)
        self.assertEqual(check.expected, ())
        self.assertEqual(check.actual, ())
        self.assertTrue(result.passed)

    def test_explicit_zero_tool_trajectory_rejects_tool_use(self):
        case = self.tool_case({
            "tools_used_exact": [],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_search",
            ]),
            latency_seconds=1.0,
        )

        self.assertFalse(
            self.check_named(
                result,
                "tools_used_exact",
            ).passed
        )
        self.assertFalse(result.passed)

    def test_missing_tools_used_fails_contains_expectation(self):
        case = self.tool_case({
            "tools_used_contains": [
                "get_web_search",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response(),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_contains:get_web_search",
        )

        self.assertFalse(check.passed)
        self.assertIsNone(check.actual)
        self.assertFalse(result.passed)

    def test_missing_tools_used_fails_excludes_expectation(self):
        case = self.tool_case({
            "tools_used_excludes": [
                "get_hive_account",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response(),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_excludes:get_hive_account",
        )

        self.assertFalse(check.passed)
        self.assertIsNone(check.actual)
        self.assertFalse(result.passed)

    def test_missing_tools_used_fails_exact_empty_expectation(self):
        case = self.tool_case({
            "tools_used_exact": [],
        })

        result = evaluate_response(
            case,
            self.tool_response(),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_exact",
        )

        self.assertFalse(check.passed)
        self.assertIsNone(check.actual)
        self.assertFalse(result.passed)

    def test_malformed_tools_used_string_fails_tool_expectation(self):
        case = self.tool_case({
            "tools_used_contains": [
                "get_web_search",
            ],
        })

        response = self.tool_response([])
        response["tools_used"] = "get_web_search"

        result = evaluate_response(
            case,
            response,
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_contains:get_web_search",
        )

        self.assertFalse(check.passed)
        self.assertEqual(
            check.actual,
            "get_web_search",
        )
        self.assertFalse(result.passed)

    def test_malformed_tools_used_non_string_element_fails(self):
        case = self.tool_case({
            "tools_used_exact": [
                "get_web_search",
            ],
        })

        result = evaluate_response(
            case,
            self.tool_response([
                "get_web_search",
                123,
            ]),
            latency_seconds=1.0,
        )

        check = self.check_named(
            result,
            "tools_used_exact",
        )

        self.assertFalse(check.passed)
        self.assertEqual(
            check.actual,
            [
                "get_web_search",
                123,
            ],
        )
        self.assertFalse(result.passed)

    def test_no_tool_expectation_does_not_score_tools_used(self):
        case = self.tool_case({
            "status": "ok",
        })

        response = self.tool_response([])
        response["tools_used"] = "malformed"

        result = evaluate_response(
            case,
            response,
            latency_seconds=1.0,
        )

        self.assertTrue(result.passed)
        self.assertEqual(
            [check.name for check in result.checks],
            ["status"],
        )
