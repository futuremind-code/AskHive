import unittest
from unittest.mock import patch

from app.main import answer_question
from app.tool_agent import ToolAgentResult


class GraphRouteInterceptionTests(unittest.TestCase):
    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_web_request_uses_graph_instead_of_tool_agent(
        self,
        web_graph,
        tool_agent,
    ):
        web_graph.return_value = ToolAgentResult(
            answer="Graph-grounded web answer.",
            grounded=True,
            retrieval_type="web_search",
            tools_used=("get_web_search",),
            account=None,
        )

        result = answer_question(
            "What's the latest news about artificial intelligence?"
        )

        web_graph.assert_called_once_with(
            "What's the latest news about artificial intelligence?",
            progress=None,
        )
        tool_agent.answer.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "web_search",
        )
        self.assertEqual(
            result["tools_used"],
            ["get_web_search"],
        )
        self.assertEqual(
            result["answer"],
            "Graph-grounded web answer.",
        )

    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_ordinary_conversation_stays_on_tool_agent(
        self,
        web_graph,
        tool_agent,
    ):
        tool_agent.answer.return_value = ToolAgentResult(
            answer="Hello there.",
            grounded=False,
            retrieval_type=None,
            tools_used=(),
            account=None,
        )

        result = answer_question(
            "Tell me a joke."
        )

        web_graph.assert_not_called()
        tool_agent.answer.assert_called_once_with(
            "Tell me a joke.",
            history=[],
        )

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["grounded"])
        self.assertEqual(
            result["answer"],
            "Hello there.",
        )

    @patch("app.main.generate")
    @patch("app.main.build_account_evidence")
    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_existing_explicit_hive_route_stays_ahead_of_graph(
        self,
        web_graph,
        tool_agent,
        account_evidence,
        generate,
    ):
        account_evidence.return_value = {
            "source": "Hive blockchain public API",
            "retrieved_account": "futuremind",
            "account": {
                "name": "futuremind",
            },
            "recent_posts": [],
        }
        generate.return_value = "Existing Hive answer."

        result = answer_question(
            "Tell me about @futuremind."
        )

        web_graph.assert_not_called()
        tool_agent.answer.assert_not_called()
        account_evidence.assert_called_once_with(
            "futuremind"
        )
        generate.assert_called_once()

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "account_summary",
        )
        self.assertEqual(
            result["answer"],
            "Existing Hive answer.",
        )


if __name__ == "__main__":
    unittest.main()


class ConversationalRetrievalAvoidanceTests(unittest.TestCase):
    @patch("app.main.run_web_graph_sync")
    @patch("app.main._tool_agent")
    def test_current_subjective_question_avoids_web(
        self,
        tool_agent,
        web_graph,
    ):
        tool_agent.answer.return_value = ToolAgentResult(
            answer="Conversational opinion.",
            grounded=False,
            retrieval_type=None,
            tools_used=(),
            account=None,
        )

        result = answer_question(
            "What is your current opinion of your mothership design?"
        )

        web_graph.assert_not_called()
        tool_agent.answer.assert_called_once_with(
            "What is your current opinion of your mothership design?",
            history=[],
        )

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["grounded"])
        self.assertEqual(result["tools_used"], [])

    @patch("app.main.run_web_graph_sync")
    @patch("app.main._tool_agent")
    def test_metaphorical_research_avoids_web(
        self,
        tool_agent,
        web_graph,
    ):
        tool_agent.answer.return_value = ToolAgentResult(
            answer="You seem practical and methodical.",
            grounded=False,
            retrieval_type=None,
            tools_used=(),
            account=None,
        )

        result = answer_question(
            "You've done your research on me by now. "
            "What kind of builder do I seem to be?"
        )

        web_graph.assert_not_called()
        tool_agent.answer.assert_called_once()

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["grounded"])
        self.assertEqual(result["tools_used"], [])
