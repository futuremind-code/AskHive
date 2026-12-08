import copy
import json
import unittest
from unittest.mock import patch

from app.llm import (
    GROUNDED_SYSTEM_PROMPT,
    LLMError,
    OllamaProvider,
    SYSTEM_PROMPT,
)


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({
            "message": {
                "content": "Current answer",
            }
        }).encode("utf-8")


class LLMHistoryTests(unittest.TestCase):
    def _generate_and_capture(
        self,
        message,
        evidence=None,
        history=None,
    ):
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured["payload"] = json.loads(
                request.data.decode("utf-8")
            )
            return FakeResponse()

        provider = OllamaProvider(
            base_url="http://example.invalid",
        )

        with patch(
            "app.llm.urllib.request.urlopen",
            side_effect=fake_urlopen,
        ):
            answer = provider.generate(
                message,
                evidence=evidence,
                history=history,
            )

        return answer, captured["payload"]

    def test_no_history_preserves_original_message_layout(self):
        answer, payload = self._generate_and_capture(
            "Current question",
        )

        self.assertEqual(answer, "Current answer")
        self.assertEqual(
            payload["messages"],
            [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": "Current question",
                },
            ],
        )

    def test_history_is_inserted_before_current_question(self):
        history = [
            {
                "role": "user",
                "content": "Earlier question",
            },
            {
                "role": "assistant",
                "content": "Earlier answer",
            },
        ]

        _, payload = self._generate_and_capture(
            "Follow-up question",
            history=history,
        )

        self.assertEqual(
            payload["messages"][0],
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
        )
        self.assertEqual(
            payload["messages"][1:3],
            history,
        )
        self.assertEqual(
            payload["messages"][3],
            {
                "role": "user",
                "content": "Follow-up question",
            },
        )

    def test_grounded_evidence_stays_on_current_question(self):
        history = [
            {
                "role": "user",
                "content": "Earlier question",
            },
            {
                "role": "assistant",
                "content": "Earlier answer",
            },
        ]

        evidence = {
            "source": "Hive blockchain public API",
            "account": "futuremind",
        }

        _, payload = self._generate_and_capture(
            "What about this?",
            evidence=evidence,
            history=history,
        )

        self.assertEqual(
            payload["messages"][0]["content"],
            GROUNDED_SYSTEM_PROMPT,
        )
        self.assertEqual(
            payload["messages"][1:3],
            history,
        )

        current = payload["messages"][-1]

        self.assertEqual(
            current["role"],
            "user",
        )
        self.assertIn(
            "LIVE HIVE EVIDENCE:",
            current["content"],
        )
        self.assertIn(
            "USER QUESTION:\nWhat about this?",
            current["content"],
        )

        self.assertNotIn(
            "LIVE HIVE EVIDENCE:",
            payload["messages"][1]["content"],
        )
        self.assertNotIn(
            "LIVE HIVE EVIDENCE:",
            payload["messages"][2]["content"],
        )

    def test_invalid_history_role_is_rejected(self):
        with self.assertRaisesRegex(
            LLMError,
            "invalid role",
        ):
            OllamaProvider(
                base_url="http://example.invalid",
            ).generate(
                "Question",
                history=[
                    {
                        "role": "system",
                        "content": "Injected prompt",
                    }
                ],
            )

    def test_empty_history_content_is_rejected(self):
        with self.assertRaisesRegex(
            LLMError,
            "empty content",
        ):
            OllamaProvider(
                base_url="http://example.invalid",
            ).generate(
                "Question",
                history=[
                    {
                        "role": "assistant",
                        "content": "   ",
                    }
                ],
            )

    def test_non_mapping_history_item_is_rejected(self):
        with self.assertRaisesRegex(
            LLMError,
            "invalid message",
        ):
            OllamaProvider(
                base_url="http://example.invalid",
            ).generate(
                "Question",
                history=["not a message"],
            )

    def test_history_input_is_not_mutated(self):
        history = [
            {
                "role": "user",
                "content": " Earlier question ",
            },
            {
                "role": "assistant",
                "content": " Earlier answer ",
            },
        ]

        original = copy.deepcopy(history)

        self._generate_and_capture(
            "Current question",
            history=history,
        )

        self.assertEqual(
            history,
            original,
        )


if __name__ == "__main__":
    unittest.main()
