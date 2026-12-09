import re
import unittest

from app.tool_agent import GENERAL_FINAL_SYSTEM_PROMPT


def normalized_prompt():
    return re.sub(
        r"\s+",
        " ",
        GENERAL_FINAL_SYSTEM_PROMPT,
    ).strip()


class ModelKnowledgeWordingTests(unittest.TestCase):
    def test_prompt_forbids_internal_tool_evidence_language(self):
        prompt = normalized_prompt().lower()

        self.assertIn(
            'do not tell the user that you lack "tool evidence"',
            prompt,
        )
        self.assertIn(
            '"specific tool evidence"',
            prompt,
        )

    def test_prompt_allows_existing_knowledge_explanation(self):
        prompt = normalized_prompt()

        self.assertIn(
            "I can answer this from my existing knowledge "
            "without searching the web.",
            prompt,
        )

        self.assertIn(
            "If you'd like, I can also search for current "
            "information and sources.",
            prompt,
        )

    def test_prompt_does_not_claim_specific_training_provenance(self):
        prompt = normalized_prompt().lower()

        self.assertIn(
            "do not claim that a specific fact, document, website, "
            "or piece of information was definitely included in "
            "your training data",
            prompt,
        )

    def test_prompt_preserves_grounded_evidence_precedence(self):
        prompt = normalized_prompt().lower()

        self.assertIn(
            "if web or other retrieved evidence is available",
            prompt,
        )
        self.assertIn(
            "retrieved evidence takes precedence",
            prompt,
        )


if __name__ == "__main__":
    unittest.main()
