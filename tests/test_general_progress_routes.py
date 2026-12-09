import unittest
from unittest.mock import patch

from app.agent_graph import Route, RouteDecision
from app.main import (
    ToolAgentResult,
    answer_question,
    progress,
)


class GeneralProgressRouteTests(unittest.TestCase):
    @patch("app.main._tool_agent")
    @patch("app.main.route_question")
    def test_tool_agent_route_reports_analyzing(
        self,
        route_question,
        tool_agent,
    ):
        route_question.return_value = RouteDecision(
            route=Route.CONVERSATION,
            reason="test",
        )

        def answer(*args, **kwargs):
            state = progress(
                "progress_general_agent_0001"
            )

            self.assertEqual(
                state["status"],
                "active",
            )
            self.assertEqual(
                state["stage"],
                "analyzing",
            )

            return ToolAgentResult(
                answer="Done.",
                grounded=False,
                retrieval_type=None,
                tools_used=(),
                account=None,
            )

        tool_agent.answer.side_effect = answer

        result = answer_question(
            "Hello there",
            progress_id=(
                "progress_general_agent_0001"
            ),
        )

        self.assertEqual(
            result["status"],
            "ok",
        )

    @patch("app.main.run_web_graph_sync")
    @patch("app.main.route_question")
    def test_web_route_passes_progress_callback(
        self,
        route_question,
        web_graph,
    ):
        route_question.return_value = RouteDecision(
            route=Route.WEB_SEARCH,
            reason="test",
        )

        observed = []

        def run(
            message,
            *,
            progress=None,
        ):
            self.assertIsNotNone(progress)

            for stage in (
                "retrieving",
                "analyzing",
                "synthesizing",
            ):
                progress(stage, 0, 0)

                state = globals()["progress"](
                    "progress_general_web_0001"
                )

                observed.append(
                    state["stage"]
                )

            return ToolAgentResult(
                answer="Web answer.",
                grounded=True,
                retrieval_type="web_search",
                tools_used=("get_web_search",),
                account=None,
            )

        web_graph.side_effect = run

        result = answer_question(
            "Find current information",
            progress_id=(
                "progress_general_web_0001"
            ),
        )

        self.assertEqual(
            result["status"],
            "ok",
        )
        self.assertEqual(
            observed,
            [
                "retrieving",
                "analyzing",
                "synthesizing",
            ],
        )


    @patch("app.main.build_current_resource_credit_state")
    @patch("app.main.resolve_bare_hive_account")
    def test_live_rc_route_reports_retrieving(
        self,
        resolve_account,
        get_rc_state,
    ):
        resolve_account.return_value = "futuremind"

        def state(*args, **kwargs):
            progress_state = progress(
                "progress_general_rc_0001"
            )

            self.assertEqual(
                progress_state["stage"],
                "retrieving",
            )

            return {
                "source": "Hive blockchain RC API",
                "retrieval_type": "resource_credit_state",
                "account": "futuremind",
                "stored_current_mana": 1000,
                "last_update_time": 1000,
                "calculated_at": 1000,
                "calculated_mana": 1000,
                "available_rc": 1000,
                "max_rc": 1000,
                "percentage": 10000,
                "seconds_until_full": 0,
                "full_recharge_at": 1000,
                "delegated_rc": 0,
                "received_delegated_rc": 0,
            }

        get_rc_state.side_effect = state

        result = answer_question(
            "How much RC does futuremind have?",
            progress_id=(
                "progress_general_rc_0001"
            ),
        )

        self.assertEqual(
            result["status"],
            "ok",
        )


if __name__ == "__main__":
    unittest.main()
