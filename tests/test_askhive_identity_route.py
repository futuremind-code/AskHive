import unittest
from unittest.mock import patch

from app.askhive_identity import (
    find_update,
    programmer_answer,
    render_recent_updates,
    render_update_details,
)
from app.main import answer_question


class AskHiveIdentityRouteTests(unittest.TestCase):
    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_programmer_question_uses_deterministic_identity(
        self,
        web_graph,
        tool_agent,
    ):
        result = answer_question(
            "Who is your programmer?"
        )

        web_graph.assert_not_called()
        tool_agent.answer.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "askhive_identity",
        )
        self.assertEqual(
            result["answer"],
            programmer_answer(),
        )

    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_recent_updates_use_canonical_registry(
        self,
        web_graph,
        tool_agent,
    ):
        result = answer_question(
            "What are your recent updates?"
        )

        web_graph.assert_not_called()
        tool_agent.answer.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "askhive_updates",
        )
        self.assertEqual(
            result["answer"],
            render_recent_updates(),
        )

    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_latest_ask_hive_updates_do_not_route_to_web(
        self,
        web_graph,
        tool_agent,
    ):
        result = answer_question(
            "What are the latest Ask Hive updates?"
        )

        web_graph.assert_not_called()
        tool_agent.answer.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(
            result["retrieval_type"],
            "askhive_updates",
        )

    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_specific_update_detail_uses_canonical_details(
        self,
        web_graph,
        tool_agent,
    ):
        message = (
            "Tell me more details about the "
            "web research improvements."
        )

        update = find_update(message)
        self.assertIsNotNone(update)

        result = answer_question(message)

        web_graph.assert_not_called()
        tool_agent.answer.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "askhive_update_details",
        )
        self.assertEqual(
            result["answer"],
            render_update_details(update),
        )

    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_specific_citation_detail_bypasses_web(
        self,
        web_graph,
        tool_agent,
    ):
        message = (
            "Tell me more about your citation improvements."
        )

        update = find_update(message)
        self.assertIsNotNone(update)

        result = answer_question(message)

        web_graph.assert_not_called()
        tool_agent.answer.assert_not_called()

        self.assertEqual(
            result["retrieval_type"],
            "askhive_update_details",
        )
        self.assertIn(
            "citation",
            result["answer"].lower(),
        )

    @patch("app.main._tool_agent")
    @patch(
        "app.main.run_web_graph_sync",
        create=True,
    )
    def test_unrelated_latest_news_is_not_stolen_by_update_route(
        self,
        web_graph,
        tool_agent,
    ):
        from app.tool_agent import ToolAgentResult

        web_graph.return_value = ToolAgentResult(
            answer="Current AI answer [1].",
            grounded=True,
            retrieval_type="web_search",
            tools_used=("get_web_search",),
            account=None,
        )

        result = answer_question(
            "What is the latest AI news?"
        )

        web_graph.assert_called_once_with(
            "What is the latest AI news?"
        )
        tool_agent.answer.assert_not_called()

        self.assertEqual(
            result["retrieval_type"],
            "web_search",
        )


if __name__ == "__main__":
    unittest.main()


class AskHiveIdentitySessionHistoryTests(unittest.TestCase):
    @patch("app.main._tool_agent")
    def test_programmer_answer_is_added_to_session_history(
        self,
        tool_agent,
    ):
        from app.tool_agent import ToolAgentResult

        session_id = "askhive_identity_history_0001"

        first = answer_question(
            "Who is your programmer?",
            session_id=session_id,
        )

        tool_agent.answer.return_value = ToolAgentResult(
            answer="You just asked about my programmer.",
            grounded=False,
            retrieval_type=None,
            tools_used=(),
            account=None,
        )

        second = answer_question(
            "What did I just ask you about?",
            session_id=session_id,
        )

        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "ok")

        history = tool_agent.answer.call_args.kwargs[
            "history"
        ]

        self.assertEqual(
            history,
            [
                {
                    "role": "user",
                    "content": "Who is your programmer?",
                },
                {
                    "role": "assistant",
                    "content": "My programmer is futuremind.",
                },
            ],
        )

    @patch("app.main._tool_agent")
    def test_updates_answer_is_added_to_session_history(
        self,
        tool_agent,
    ):
        from app.tool_agent import ToolAgentResult

        session_id = "askhive_updates_history_0001"

        first = answer_question(
            "What are your recent updates?",
            session_id=session_id,
        )

        tool_agent.answer.return_value = ToolAgentResult(
            answer="We were discussing my recent updates.",
            grounded=False,
            retrieval_type=None,
            tools_used=(),
            account=None,
        )

        second = answer_question(
            "What were we just discussing?",
            session_id=session_id,
        )

        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "ok")

        history = tool_agent.answer.call_args.kwargs[
            "history"
        ]

        self.assertEqual(
            history[0],
            {
                "role": "user",
                "content": "What are your recent updates?",
            },
        )
        self.assertEqual(
            history[1],
            {
                "role": "assistant",
                "content": render_recent_updates(),
            },
        )
