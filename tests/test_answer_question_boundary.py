import unittest
from unittest.mock import patch

from app.main import (
    ChatRequest,
    answer_question,
    chat,
)
from app.tool_agent import ToolAgentResult


class AnswerQuestionBoundaryTests(unittest.TestCase):
    @patch("app.main.answer_question")
    def test_http_chat_delegates_to_shared_engine(
        self,
        answer,
    ):
        expected = {
            "status": "ok",
            "grounded": True,
            "retrieval_type": "test",
            "answer": "Shared answer.",
        }
        answer.return_value = expected

        result = chat(
            ChatRequest(
                message="Explain Hive Resource Credits.",
                session_id="web_session_0001",
                progress_id="progress_run_0001",
            )
        )

        answer.assert_called_once_with(
            "Explain Hive Resource Credits.",
            session_id="web_session_0001",
            progress_id="progress_run_0001",
        )
        self.assertEqual(result, expected)

    @patch("app.main._tool_agent")
    def test_shared_engine_runs_without_http_request(
        self,
        tool_agent,
    ):
        tool_agent.answer.return_value = ToolAgentResult(
            answer="Shared core answer.",
            grounded=True,
            retrieval_type="protocol_evidence_contract",
            tools_used=("get_hive_protocol_facts",),
        )

        result = answer_question(
            "Explain Hive Resource Credits.",
            session_id=None,
            progress_id=None,
        )

        tool_agent.answer.assert_called_once_with(
            "Explain Hive Resource Credits.",
            history=[],
        )
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "protocol_evidence_contract",
        )
        self.assertEqual(
            result["tools_used"],
            ["get_hive_protocol_facts"],
        )
        self.assertEqual(
            result["answer"],
            "Shared core answer.",
        )

    @patch("app.main._tool_agent")
    def test_shared_engine_strips_question_whitespace(
        self,
        tool_agent,
    ):
        tool_agent.answer.return_value = ToolAgentResult(
            answer="Trimmed answer.",
            grounded=False,
            retrieval_type="conversation",
            tools_used=(),
        )

        answer_question(
            "  Hello Ask Hive.  ",
        )

        tool_agent.answer.assert_called_once_with(
            "Hello Ask Hive.",
            history=[],
        )


if __name__ == "__main__":
    unittest.main()
