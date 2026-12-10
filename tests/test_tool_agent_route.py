import unittest
from unittest.mock import patch

from app.hive import HiveUnavailable
from app.llm import LLMError
from app.web_search import WebSearchError
from app.main import ChatRequest, chat
from app.tool_agent import (
    ToolAgentResult,
    ToolAgentRoutingError,
)


class ToolAgentRouteTests(unittest.TestCase):
    @patch("app.main._tool_agent")
    def test_ordinary_fallback_uses_tool_agent(
        self,
        mock_agent,
    ):
        mock_agent.answer.return_value = ToolAgentResult(
            answer="Grounded witness answer.",
            grounded=True,
            retrieval_type="protocol_evidence_contract",
            tools_used=("get_hive_protocol_facts",),
        )

        response = chat(
            ChatRequest(
                message=(
                    "Explain Hive witnesses and witness voting."
                )
            )
        )

        mock_agent.answer.assert_called_once_with(
            "Explain Hive witnesses and witness voting.",
            history=[],
        )
        self.assertEqual(response["status"], "ok")
        self.assertTrue(response["grounded"])
        self.assertEqual(
            response["retrieval_type"],
            "protocol_evidence_contract",
        )
        self.assertEqual(
            response["tools_used"],
            ["get_hive_protocol_facts"],
        )
        self.assertEqual(
            response["answer"],
            "Grounded witness answer.",
        )

    @patch("app.main.generate")
    @patch("app.main.build_account_evidence")
    @patch("app.main._tool_agent")
    def test_existing_explicit_account_route_is_preserved(
        self,
        mock_agent,
        mock_evidence,
        mock_generate,
    ):
        mock_evidence.return_value = {
            "source": "Hive blockchain public API",
            "retrieved_account": "futuremind",
            "account": {
                "name": "futuremind",
            },
            "recent_posts": [],
        }
        mock_generate.return_value = "Existing account answer."

        response = chat(
            ChatRequest(
                message="Tell me about @futuremind."
            )
        )

        mock_agent.answer.assert_not_called()
        mock_evidence.assert_called_once_with("futuremind")
        mock_generate.assert_called_once()
        self.assertEqual(response["status"], "ok")
        self.assertTrue(response["grounded"])
        self.assertEqual(
            response["retrieval_type"],
            "account_summary",
        )
        self.assertEqual(
            response["answer"],
            "Existing account answer.",
        )

    @patch("app.main._tool_agent")
    def test_hive_unavailable_returns_controlled_error(
        self,
        mock_agent,
    ):
        mock_agent.answer.side_effect = HiveUnavailable(
            "Hive unavailable."
        )

        response = chat(
            ChatRequest(
                message="Who are the current witnesses?"
            )
        )

        self.assertEqual(response["status"], "error")
        self.assertFalse(response["grounded"])
        self.assertIn(
            "could not reach the Hive blockchain",
            response["answer"],
        )

    @patch("app.main._tool_agent")
    @patch("app.main.run_web_graph_sync")
    def test_web_search_failure_returns_controlled_error(
        self,
        web_graph,
        mock_agent,
    ):
        web_graph.side_effect = WebSearchError(
            "Tavily web search request failed."
        )

        response = chat(
            ChatRequest(
                message=(
                    "What is the latest news in "
                    "artificial intelligence?"
                )
            )
        )

        web_graph.assert_called_once_with(
            "What is the latest news in artificial intelligence?",
            progress=None,
        )
        mock_agent.answer.assert_not_called()

        self.assertEqual(response["status"], "error")
        self.assertFalse(response["grounded"])
        self.assertEqual(
            response["retrieval_type"],
            "web_search",
        )
        self.assertIn(
            "could not reach web search",
            response["answer"],
        )

    @patch("app.main._tool_agent")
    def test_tool_agent_error_returns_controlled_error(
        self,
        mock_agent,
    ):
        mock_agent.answer.side_effect = ToolAgentRoutingError(
            "Invalid tool."
        )

        response = chat(
            ChatRequest(message="Explain Hive witnesses.")
        )

        self.assertEqual(response["status"], "error")
        self.assertFalse(response["grounded"])
        self.assertIn(
            "could not complete that grounded request",
            response["answer"],
        )

    @patch("app.main._tool_agent")
    def test_llm_failure_keeps_existing_user_message(
        self,
        mock_agent,
    ):
        mock_agent.answer.side_effect = LLMError(
            "Ollama unavailable."
        )

        response = chat(
            ChatRequest(message="Hello.")
        )

        self.assertEqual(response["status"], "error")
        self.assertFalse(response["grounded"])
        self.assertIn(
            "local AI is temporarily unavailable",
            response["answer"],
        )

    @patch("app.main._tool_agent")
    def test_general_no_tool_result_is_returned(
        self,
        mock_agent,
    ):
        mock_agent.answer.return_value = ToolAgentResult(
            answer="Hello there.",
            grounded=False,
            retrieval_type=None,
            tools_used=(),
        )

        response = chat(
            ChatRequest(message="Hello.")
        )

        self.assertEqual(response["status"], "ok")
        self.assertFalse(response["grounded"])
        self.assertIsNone(response["retrieval_type"])
        self.assertEqual(response["tools_used"], [])
        self.assertEqual(response["answer"], "Hello there.")


    @patch("app.main._tool_agent")
    def test_session_history_reaches_next_chat_turn(
        self,
        mock_agent,
    ):
        session_id = "session_history_route_0001"

        mock_agent.answer.side_effect = [
            ToolAgentResult(
                answer="You told me your favorite color is blue.",
                grounded=False,
                retrieval_type=None,
                tools_used=(),
            ),
            ToolAgentResult(
                answer="You said blue.",
                grounded=False,
                retrieval_type=None,
                tools_used=(),
            ),
        ]

        first = chat(
            ChatRequest(
                message="My favorite color is blue.",
                session_id=session_id,
            )
        )

        second = chat(
            ChatRequest(
                message="What color did I say I liked?",
                session_id=session_id,
            )
        )

        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "ok")

        self.assertEqual(
            mock_agent.answer.call_args_list[0].kwargs["history"],
            [],
        )

        self.assertEqual(
            mock_agent.answer.call_args_list[1].kwargs["history"],
            [
                {
                    "role": "user",
                    "content": "My favorite color is blue.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "You told me your favorite color is blue."
                    ),
                },
            ],
        )

if __name__ == "__main__":
    unittest.main()
