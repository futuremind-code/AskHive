import unittest

from app.benchmark_contract import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkCase,
    BenchmarkCheck,
    BenchmarkExpectation,
    BenchmarkResult,
)


class BenchmarkContractTests(unittest.TestCase):
    def valid_case(self):
        return {
            "case_id": "hive-protocol-001",
            "suite": "frozen",
            "category": "hive_protocol",
            "question": "What are Hive Resource Credits?",
            "expectation": {
                "status": "ok",
                "grounded": True,
                "retrieval_type": "hive_protocol",
                "answer_contains": [
                    "Resource Credits",
                ],
                "answer_excludes": [
                    "I cannot browse",
                ],
            },
            "tags": [
                "hive",
                "resource-credits",
            ],
        }

    def test_schema_version_is_frozen_at_one(self):
        self.assertEqual(BENCHMARK_SCHEMA_VERSION, 1)

    def test_loads_valid_case(self):
        case = BenchmarkCase.from_dict(
            self.valid_case()
        )

        self.assertEqual(
            case.case_id,
            "hive-protocol-001",
        )
        self.assertEqual(case.suite, "frozen")
        self.assertEqual(
            case.expectation.answer_contains,
            ("Resource Credits",),
        )

    def test_rejects_missing_case_id(self):
        value = self.valid_case()
        value["case_id"] = ""

        with self.assertRaisesRegex(
            ValueError,
            "case_id",
        ):
            BenchmarkCase.from_dict(value)

    def test_rejects_unknown_suite(self):
        value = self.valid_case()
        value["suite"] = "subjective"

        with self.assertRaisesRegex(
            ValueError,
            "suite",
        ):
            BenchmarkCase.from_dict(value)

    def test_rejects_unknown_category(self):
        value = self.valid_case()
        value["category"] = "magic"

        with self.assertRaisesRegex(
            ValueError,
            "category",
        ):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_question(self):
        value = self.valid_case()
        value["question"] = "   "

        with self.assertRaisesRegex(
            ValueError,
            "question",
        ):
            BenchmarkCase.from_dict(value)

    def test_expectation_defaults_are_safe(self):
        expectation = BenchmarkExpectation.from_dict({})

        self.assertIsNone(expectation.status)
        self.assertIsNone(expectation.grounded)
        self.assertIsNone(
            expectation.retrieval_type
        )
        self.assertEqual(
            expectation.answer_contains,
            (),
        )
        self.assertEqual(
            expectation.answer_excludes,
            (),
        )

    def test_result_passes_when_all_checks_pass(self):
        result = BenchmarkResult(
            case_id="case-001",
            category="reasoning",
            suite="frozen",
            latency_seconds=1.25,
            response={"status": "ok"},
            checks=[
                BenchmarkCheck(
                    name="status",
                    passed=True,
                ),
                BenchmarkCheck(
                    name="answer_contains",
                    passed=True,
                ),
            ],
        )

        self.assertTrue(result.passed)

    def test_result_fails_when_one_check_fails(self):
        result = BenchmarkResult(
            case_id="case-001",
            category="reasoning",
            suite="frozen",
            latency_seconds=1.25,
            response={"status": "ok"},
            checks=[
                BenchmarkCheck(
                    name="status",
                    passed=True,
                ),
                BenchmarkCheck(
                    name="answer_contains",
                    passed=False,
                ),
            ],
        )

        self.assertFalse(result.passed)

    def test_result_fails_on_execution_error(self):
        result = BenchmarkResult(
            case_id="case-001",
            category="reliability",
            suite="frozen",
            latency_seconds=0.01,
            response={},
            error="model unavailable",
        )

        self.assertFalse(result.passed)

    def test_rejects_string_answer_contains(self):
        value = self.valid_case()
        value["expectation"]["answer_contains"] = "Resource Credits"

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_string_answer_excludes(self):
        value = self.valid_case()
        value["expectation"]["answer_excludes"] = "cannot browse"

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_string_status(self):
        value = self.valid_case()
        value["expectation"]["status"] = 200

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_boolean_grounded(self):
        value = self.valid_case()
        value["expectation"]["grounded"] = "true"

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_string_retrieval_type(self):
        value = self.valid_case()
        value["expectation"]["retrieval_type"] = [
            "hive_protocol",
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_string_answer_contains_element(self):
        value = self.valid_case()
        value["expectation"]["answer_contains"] = [
            "Resource Credits",
            123,
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_string_answer_excludes_element(self):
        value = self.valid_case()
        value["expectation"]["answer_excludes"] = [
            "cannot browse",
            None,
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_status_expectation(self):
        value = self.valid_case()
        value["expectation"]["status"] = ""

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_whitespace_status_expectation(self):
        value = self.valid_case()
        value["expectation"]["status"] = "   "

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_retrieval_type_expectation(self):
        value = self.valid_case()
        value["expectation"]["retrieval_type"] = ""

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_whitespace_retrieval_type_expectation(self):
        value = self.valid_case()
        value["expectation"]["retrieval_type"] = "   "

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_required_phrase(self):
        value = self.valid_case()
        value["expectation"]["answer_contains"] = [""]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_whitespace_required_phrase(self):
        value = self.valid_case()
        value["expectation"]["answer_contains"] = ["   "]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_forbidden_phrase(self):
        value = self.valid_case()
        value["expectation"]["answer_excludes"] = [""]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_whitespace_forbidden_phrase(self):
        value = self.valid_case()
        value["expectation"]["answer_excludes"] = ["   "]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_case_insensitive_duplicate_required_phrases(self):
        value = self.valid_case()
        value["expectation"]["answer_contains"] = [
            "Resource Credits",
            "RESOURCE CREDITS",
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_case_insensitive_duplicate_forbidden_phrases(self):
        value = self.valid_case()
        value["expectation"]["answer_excludes"] = [
            "cannot browse",
            "CANNOT BROWSE",
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_required_and_forbidden_phrase_overlap(self):
        value = self.valid_case()
        value["expectation"]["answer_contains"] = [
            "Resource Credits",
        ]
        value["expectation"]["answer_excludes"] = [
            "resource credits",
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_unknown_expectation_key(self):
        value = self.valid_case()
        value["expectation"]["retrival_type"] = "hive_protocol"

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_expectation_object(self):
        value = self.valid_case()
        value["expectation"] = {}

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_tuple_answer_contains_for_json_contract(self):
        value = self.valid_case()
        value["expectation"]["answer_contains"] = (
            "Resource Credits",
        )

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_tuple_answer_excludes_for_json_contract(self):
        value = self.valid_case()
        value["expectation"]["answer_excludes"] = (
            "cannot browse",
        )

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_integer_case_id(self):
        value = self.valid_case()
        value["case_id"] = 123

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_integer_suite(self):
        value = self.valid_case()
        value["suite"] = 123

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_integer_category(self):
        value = self.valid_case()
        value["category"] = 123

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_integer_question(self):
        value = self.valid_case()
        value["question"] = 123

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_string_session_turns(self):
        value = self.valid_case()
        value["session_turns"] = "Earlier question"

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_string_session_turn(self):
        value = self.valid_case()
        value["session_turns"] = [
            "Earlier question",
            123,
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_session_turn(self):
        value = self.valid_case()
        value["session_turns"] = [""]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_whitespace_session_turn(self):
        value = self.valid_case()
        value["session_turns"] = ["   "]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_string_tags(self):
        value = self.valid_case()
        value["tags"] = "hive"

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_string_tag(self):
        value = self.valid_case()
        value["tags"] = [
            "hive",
            123,
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_empty_tag(self):
        value = self.valid_case()
        value["tags"] = [""]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_whitespace_tag(self):
        value = self.valid_case()
        value["tags"] = ["   "]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_unknown_case_key(self):
        value = self.valid_case()
        value["queston"] = "Typo should not be silently ignored."

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_non_string_notes(self):
        value = self.valid_case()
        value["notes"] = 123

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_list_notes(self):
        value = self.valid_case()
        value["notes"] = [
            "note",
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_empty_notes_are_allowed(self):
        value = self.valid_case()
        value["notes"] = ""

        case = BenchmarkCase.from_dict(value)

        self.assertEqual(case.notes, "")

    def test_whitespace_notes_are_trimmed_to_empty(self):
        value = self.valid_case()
        value["notes"] = "   "

        case = BenchmarkCase.from_dict(value)

        self.assertEqual(case.notes, "")

    def test_notes_are_trimmed(self):
        value = self.valid_case()
        value["notes"] = "  Frozen protocol case.  "

        case = BenchmarkCase.from_dict(value)

        self.assertEqual(
            case.notes,
            "Frozen protocol case.",
        )

    def test_rejects_exact_duplicate_tags(self):
        value = self.valid_case()
        value["tags"] = [
            "hive",
            "hive",
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_rejects_case_insensitive_duplicate_tags(self):
        value = self.valid_case()
        value["tags"] = [
            "hive",
            "HIVE",
        ]

        with self.assertRaises(ValueError):
            BenchmarkCase.from_dict(value)

    def test_distinct_tags_are_preserved(self):
        value = self.valid_case()
        value["tags"] = [
            "hive",
            "resource-credits",
        ]

        case = BenchmarkCase.from_dict(value)

        self.assertEqual(
            case.tags,
            (
                "hive",
                "resource-credits",
            ),
        )

    def test_tag_whitespace_is_trimmed(self):
        value = self.valid_case()
        value["tags"] = [
            "  hive  ",
            " resource-credits ",
        ]

        case = BenchmarkCase.from_dict(value)

        self.assertEqual(
            case.tags,
            (
                "hive",
                "resource-credits",
            ),
        )


if __name__ == "__main__":
    unittest.main()
