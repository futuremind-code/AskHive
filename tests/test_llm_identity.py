import unittest

from app.llm import (
    GROUNDED_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
)


class LLMIdentityTests(unittest.TestCase):
    def test_general_prompt_has_ask_hive_identity(self):
        self.assertIn(
            "Your public identity in this application is Ask Hive.",
            SYSTEM_PROMPT,
        )
        self.assertIn(
            "Refer to yourself as Ask Hive, not Qwen.",
            SYSTEM_PROMPT,
        )
        self.assertIn(
            "Qwen3:8B through Ollama",
            SYSTEM_PROMPT,
        )

    def test_grounded_prompt_has_ask_hive_identity(self):
        self.assertIn(
            "Your public identity in this application is Ask Hive.",
            GROUNDED_SYSTEM_PROMPT,
        )
        self.assertIn(
            "Refer to yourself as Ask Hive, not Qwen.",
            GROUNDED_SYSTEM_PROMPT,
        )
        self.assertIn(
            "Qwen3:8B through Ollama",
            GROUNDED_SYSTEM_PROMPT,
        )


if __name__ == "__main__":
    unittest.main()
