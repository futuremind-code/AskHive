import unittest

from app.agent_output_validator import (
    AgentOutputValidationError,
    has_usable_web_evidence,
    validate_agent_output,
)


def usable_web_evidence():
    return {
        "source": "Tavily web search",
        "retrieval_type": "web_search",
        "query": "example",
        "results": [
            {
                "title": "Example",
                "url": "https://example.com",
                "content": "Evidence.",
            }
        ],
    }


class AgentOutputValidatorTests(unittest.TestCase):
    def test_detects_usable_web_evidence(self):
        self.assertTrue(
            has_usable_web_evidence(
                usable_web_evidence()
            )
        )

    def test_empty_web_results_are_not_usable(self):
        evidence = usable_web_evidence()
        evidence["results"] = []

        self.assertFalse(
            has_usable_web_evidence(evidence)
        )

    def test_non_web_evidence_is_not_web_evidence(self):
        evidence = {
            "retrieval_type": "account_summary",
            "results": [{"content": "Hive evidence"}],
        }

        self.assertFalse(
            has_usable_web_evidence(evidence)
        )

    def test_valid_grounded_answer_passes(self):
        answer = (
            "Here are the cultivars supported "
            "by the retrieved sources."
        )

        result = validate_agent_output(
            answer,
            usable_web_evidence(),
        )

        self.assertEqual(result, answer)

    def test_output_is_trimmed(self):
        result = validate_agent_output(
            "  Grounded answer.  ",
            usable_web_evidence(),
        )

        self.assertEqual(result, "Grounded answer.")

    def test_empty_output_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                "   ",
                usable_web_evidence(),
            )

    def test_non_string_output_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                None,
                usable_web_evidence(),
            )

    def test_cannot_access_internet_is_rejected(self):
        with self.assertRaisesRegex(
            AgentOutputValidationError,
            "contradicted successful web retrieval",
        ):
            validate_agent_output(
                "I cannot access the internet right now.",
                usable_web_evidence(),
            )

    def test_cant_search_web_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                "I can't search the web for that.",
                usable_web_evidence(),
            )

    def test_cannot_browse_web_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                "I cannot browse the web.",
                usable_web_evidence(),
            )

    def test_no_internet_access_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                "I don't have access to the internet.",
                usable_web_evidence(),
            )

    def test_latest_information_denial_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                "I don't have the latest information.",
                usable_web_evidence(),
            )

    def test_same_phrase_without_web_evidence_is_not_blocked(self):
        evidence = {
            "retrieval_type": "conversation",
        }

        result = validate_agent_output(
            "I cannot browse the web.",
            evidence,
        )

        self.assertEqual(
            result,
            "I cannot browse the web.",
        )


if __name__ == "__main__":
    unittest.main()


class AgentOutputValidatorNaturalWordingTests(unittest.TestCase):
    def test_still_cant_search_web_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                "I still can't search the web.",
                usable_web_evidence(),
            )

    def test_currently_cannot_browse_web_is_rejected(self):
        with self.assertRaises(
            AgentOutputValidationError
        ):
            validate_agent_output(
                "I currently cannot browse the web.",
                usable_web_evidence(),
            )
