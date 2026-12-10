import unittest
from unittest.mock import patch

from app.main import answer_question
from app.tool_agent import ToolAgentResult


def live_rc_state():
    return {
        "source": "Hive blockchain RC API",
        "retrieval_type": "resource_credit_state",
        "account": "futuremind",
        "stored_current_mana": 1000,
        "last_update_time": 1234567890,
        "calculated_at": 1234567890,
        "calculated_mana": 1000,
        "available_rc": 1000,
        "max_rc": 2000,
        "percentage": 5000,
        "seconds_until_full": 216000,
        "full_recharge_at": 1234783890,
        "delegated_rc": 0,
        "received_delegated_rc": 0,
    }


class CompoundIntentRouteTests(unittest.TestCase):
    @patch("app.main.synthesize_witness_plan")
    @patch("app.main.execute_question_plan")
    def test_witness_compound_request_uses_both_evidence_sources(
        self,
        execute_plan,
        synthesize,
    ):
        from app.evidence_plan_synthesizer import (
            EvidenceSynthesisResult,
        )

        execute_plan.return_value = (
            object(),
            object(),
        )

        synthesize.return_value = (
            EvidenceSynthesisResult(
                answer=(
                    "## Current Hive state\n\n"
                    "The current Hive block producer is "
                    "@alice.\n\n"
                    "## Witness protocol\n\n"
                    "Witnesses produce blocks and "
                    "support consensus. [S1]\n\n"
                    "## Official sources\n\n"
                    "- [S1] Official Hive source"
                ),
                grounded=True,
                retrieval_type=(
                    "planned_witness_evidence"
                ),
                tools_used=(
                    "get_current_hive_witness_state",
                    "get_hive_protocol_facts",
                ),
            )
        )

        result = answer_question(
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        execute_plan.assert_called_once()
        synthesize.assert_called_once()

        self.assertEqual(
            result["status"],
            "ok",
        )
        self.assertTrue(
            result["grounded"],
        )
        self.assertEqual(
            result["retrieval_type"],
            "compound_hive_evidence",
        )
        self.assertEqual(
            result["tools_used"],
            [
                "get_current_hive_witness_state",
                "get_hive_protocol_facts",
            ],
        )
        self.assertIn(
            "@alice",
            result["answer"],
        )
        self.assertIn(
            "Witnesses produce blocks",
            result["answer"],
        )
        self.assertNotIn(
            "get_web_search",
            result["tools_used"],
        )

    @patch("app.main._tool_agent")
    @patch(
        "app.main.build_current_resource_credit_state"
    )
    def test_rc_compound_request_uses_live_and_protocol_evidence(
        self,
        rc_state,
        tool_agent,
    ):
        rc_state.return_value = live_rc_state()

        tool_agent.answer.return_value = ToolAgentResult(
            answer="Resource Credits regenerate over time.",
            grounded=True,
            retrieval_type="protocol_evidence_contract",
            tools_used=("get_hive_protocol_facts",),
            account=None,
        )

        result = answer_question(
            "Does @futuremind currently have enough Resource "
            "Credits to keep using Hive, and what causes "
            "Resource Credits to recover?"
        )

        rc_state.assert_called_once_with("futuremind")
        tool_agent.answer.assert_called_once_with(
            "What causes Resource Credits to recover?",
            history=[],
        )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "compound_hive_evidence",
        )
        self.assertEqual(
            result["tools_used"],
            [
                "get_hive_resource_credits",
                "get_hive_protocol_facts",
            ],
        )
        self.assertIn(
            "Resource Credits regenerate over time",
            result["answer"],
        )
        self.assertNotIn(
            "get_web_search",
            result["tools_used"],
        )


if __name__ == "__main__":
    unittest.main()


class MixedHiveWebExecutionTests(unittest.TestCase):
    @patch("app.main.run_web_graph_sync")
    @patch("app.main._tool_agent")
    def test_rc_web_comparison_uses_protocol_and_deep_research(
        self,
        tool_agent,
        web_graph,
    ):
        question = (
            "Compare Hive's Resource Credit model with how "
            "another current blockchain handles transaction "
            "access. Clearly separate Hive protocol facts "
            "from external research."
        )

        tool_agent.answer.return_value = ToolAgentResult(
            answer=(
                "Resource Credits regenerate over time "
                "and are account-specific."
            ),
            grounded=True,
            retrieval_type="protocol_evidence_contract",
            tools_used=("get_hive_protocol_facts",),
            account=None,
        )

        web_graph.return_value = ToolAgentResult(
            answer=(
                "Ethereum currently uses transaction fees. [1]\n\n"
                "Sources:\n"
                "[1] Official external source"
            ),
            grounded=True,
            retrieval_type="web_search",
            tools_used=(
                "get_web_search",
                "get_web_extract",
            ),
            account=None,
        )

        result = answer_question(question)

        tool_agent.answer.assert_called_once_with(
            "How do Hive Resource Credits work?",
            history=[],
        )

        web_graph.assert_called_once()

        web_question = web_graph.call_args.args[0]

        self.assertIn(
            "ethereum",
            web_question.lower(),
        )
        self.assertIn(
            "official ethereum.org documentation",
            web_question.lower(),
        )
        self.assertNotIn(
            "hive resource credit",
            web_question.lower(),
        )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "mixed_hive_web_evidence",
        )

        self.assertEqual(
            result["tools_used"],
            [
                "get_hive_protocol_facts",
                "get_web_search",
                "get_web_extract",
            ],
        )

        self.assertIn(
            "## Hive protocol facts",
            result["answer"],
        )
        self.assertIn(
            "## External blockchain research",
            result["answer"],
        )
        self.assertIn(
            "Sources:",
            result["answer"],
        )

    @patch("app.main.run_web_graph_sync")
    @patch("app.main._tool_agent")
    def test_plain_rc_protocol_question_does_not_use_web(
        self,
        tool_agent,
        web_graph,
    ):
        tool_agent.answer.return_value = ToolAgentResult(
            answer="Hive Resource Credit evidence.",
            grounded=True,
            retrieval_type="protocol_evidence_contract",
            tools_used=("get_hive_protocol_facts",),
            account=None,
        )

        result = answer_question(
            "How do Hive Resource Credits work?"
        )

        web_graph.assert_not_called()

        self.assertNotIn(
            "get_web_search",
            result.get("tools_used", []),
        )

    @patch("app.main.run_web_graph_sync")
    def test_unrelated_blockchain_comparison_does_not_use_mixed_hive_path(
        self,
        web_graph,
    ):
        web_graph.return_value = ToolAgentResult(
            answer="External comparison.\n\nSources:\n[1] Source",
            grounded=True,
            retrieval_type="web_search",
            tools_used=(
                "get_web_search",
                "get_web_extract",
            ),
            account=None,
        )

        result = answer_question(
            "Compare how Ethereum and Solana handle "
            "transaction fees."
        )

        self.assertNotEqual(
            result.get("retrieval_type"),
            "mixed_hive_web_evidence",
        )


class GuardedWitnessPlannerRouteTests(unittest.TestCase):
    @patch("app.main._tool_agent")
    @patch("app.main.get_hive_witness_state")
    @patch("app.main.synthesize_witness_plan")
    @patch("app.main.execute_question_plan")
    def test_witness_route_prefers_planned_execution(
        self,
        execute_plan,
        synthesize,
        legacy_witness_state,
        legacy_tool_agent,
    ):
        from app.evidence_plan_synthesizer import (
            EvidenceSynthesisResult,
        )

        execute_plan.return_value = (
            object(),
            object(),
        )

        synthesize.return_value = (
            EvidenceSynthesisResult(
                answer=(
                    "## Current Hive state\n\n"
                    "The current Hive block producer "
                    "is @planned-witness.\n\n"
                    "## Witness protocol\n\n"
                    "Reviewed witness facts. [S1]\n\n"
                    "## Official sources\n\n"
                    "- [S1] Official source"
                ),
                grounded=True,
                retrieval_type=(
                    "planned_witness_evidence"
                ),
                tools_used=(
                    "get_current_hive_witness_state",
                    "get_hive_protocol_facts",
                ),
            )
        )

        question = (
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        result = answer_question(question)

        execute_plan.assert_called_once()
        synthesize.assert_called_once()

        legacy_witness_state.assert_not_called()
        legacy_tool_agent.answer.assert_not_called()

        self.assertEqual(
            result["status"],
            "ok",
        )
        self.assertTrue(
            result["grounded"]
        )

        # Preserve the established public route contract.
        self.assertEqual(
            result["retrieval_type"],
            "compound_hive_evidence",
        )

        self.assertEqual(
            result["tools_used"],
            [
                "get_current_hive_witness_state",
                "get_hive_protocol_facts",
            ],
        )

        self.assertIn(
            "@planned-witness",
            result["answer"],
        )

    @patch("app.main._tool_agent")
    @patch("app.main.get_hive_witness_state")
    @patch("app.main.execute_question_plan")
    def test_planner_execution_error_uses_legacy_fallback(
        self,
        execute_plan,
        legacy_witness_state,
        legacy_tool_agent,
    ):
        from app.evidence_plan_executor import (
            EvidenceExecutionError,
        )

        execute_plan.side_effect = (
            EvidenceExecutionError(
                "Controlled planner failure."
            )
        )

        legacy_witness_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": (
                    "legacy-witness"
                ),
            },
            "active_witnesses": [
                "legacy-witness",
            ],
        }

        legacy_tool_agent.answer.return_value = (
            ToolAgentResult(
                answer=(
                    "Legacy reviewed witness facts."
                ),
                grounded=True,
                retrieval_type=(
                    "protocol_evidence_contract"
                ),
                tools_used=(
                    "get_hive_protocol_facts",
                ),
                account=None,
            )
        )

        result = answer_question(
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        execute_plan.assert_called_once()
        legacy_witness_state.assert_called_once_with()
        legacy_tool_agent.answer.assert_called_once_with(
            "What does a Hive witness do?",
            history=[],
        )

        self.assertEqual(
            result["status"],
            "ok",
        )
        self.assertEqual(
            result["retrieval_type"],
            "compound_hive_evidence",
        )
        self.assertIn(
            "@legacy-witness",
            result["answer"],
        )
        self.assertIn(
            "Legacy reviewed witness facts.",
            result["answer"],
        )

    @patch("app.main._tool_agent")
    @patch("app.main.get_hive_witness_state")
    @patch("app.main.synthesize_witness_plan")
    @patch("app.main.execute_question_plan")
    def test_synthesis_error_uses_legacy_fallback(
        self,
        execute_plan,
        synthesize,
        legacy_witness_state,
        legacy_tool_agent,
    ):
        from app.evidence_plan_synthesizer import (
            EvidenceSynthesisError,
        )

        execute_plan.return_value = (
            object(),
            object(),
        )

        synthesize.side_effect = (
            EvidenceSynthesisError(
                "Controlled synthesis failure."
            )
        )

        legacy_witness_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "fallback-witness",
            },
            "active_witnesses": [
                "fallback-witness",
            ],
        }

        legacy_tool_agent.answer.return_value = (
            ToolAgentResult(
                answer=(
                    "Fallback reviewed protocol facts."
                ),
                grounded=True,
                retrieval_type=(
                    "protocol_evidence_contract"
                ),
                tools_used=(
                    "get_hive_protocol_facts",
                ),
                account=None,
            )
        )

        result = answer_question(
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        synthesize.assert_called_once()
        legacy_witness_state.assert_called_once_with()
        legacy_tool_agent.answer.assert_called_once()

        self.assertEqual(
            result["status"],
            "ok",
        )
        self.assertIn(
            "@fallback-witness",
            result["answer"],
        )

    @patch("app.main._tool_agent")
    @patch("app.main.get_hive_witness_state")
    @patch("app.main.plan_question")
    def test_missing_plan_uses_legacy_fallback(
        self,
        planner,
        legacy_witness_state,
        legacy_tool_agent,
    ):
        planner.return_value = None

        legacy_witness_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "legacy-witness",
            },
            "active_witnesses": [],
        }

        legacy_tool_agent.answer.return_value = (
            ToolAgentResult(
                answer="Legacy protocol response.",
                grounded=True,
                retrieval_type=(
                    "protocol_evidence_contract"
                ),
                tools_used=(
                    "get_hive_protocol_facts",
                ),
                account=None,
            )
        )

        result = answer_question(
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        legacy_witness_state.assert_called_once_with()
        legacy_tool_agent.answer.assert_called_once()

        self.assertIn(
            "@legacy-witness",
            result["answer"],
        )


class MixedCurrentWitnessOverviewRouteTests(unittest.TestCase):
    @patch("app.main._tool_agent")
    @patch("app.main.get_hive_witness_state")
    @patch("app.main.synthesize_active_witness_overview")
    @patch("app.main.execute_question_plan")
    def test_current_witness_overview_uses_mixed_planned_route(
        self,
        execute_plan,
        synthesize_overview,
        legacy_witness_state,
        legacy_tool_agent,
    ):
        from app.evidence_plan_synthesizer import (
            EvidenceSynthesisResult,
        )

        execute_plan.return_value = (
            object(),
            object(),
        )

        synthesize_overview.return_value = (
            EvidenceSynthesisResult(
                answer=(
                    "## Current Hive witness state\n\n"
                    "### Active witnesses\n\n"
                    "- @alice\n"
                    "- @bob\n"
                    "- @carol\n\n"
                    "Current block producer: "
                    "**@alice**\n\n"
                    "## About Hive witnesses\n\n"
                    "Hive witnesses are also referred "
                    "to as block producers. [S1]\n\n"
                    "Witnesses contribute to Hive's "
                    "decentralization and participate "
                    "in blockchain consensus. [S1]\n\n"
                    "## Evidence boundaries\n\n"
                    "- Current witness state comes "
                    "from live blockchain evidence.\n\n"
                    "## Official sources\n\n"
                    "- [S1] Witness node"
                ),
                grounded=True,
                retrieval_type=(
                    "planned_witness_overview"
                ),
                tools_used=(
                    "get_current_hive_witness_state",
                    "get_hive_protocol_facts",
                ),
            )
        )

        question = (
            "tell me about the witnesses "
            "on hive currently"
        )

        result = answer_question(question)

        execute_plan.assert_called_once()
        synthesize_overview.assert_called_once()

        # The successful planned path must not fall
        # through to either legacy witness mechanism.
        legacy_witness_state.assert_not_called()
        legacy_tool_agent.answer.assert_not_called()

        self.assertEqual(
            result["status"],
            "ok",
        )
        self.assertTrue(
            result["grounded"],
        )

        # Preserve the established public compound
        # evidence contract.
        self.assertEqual(
            result["retrieval_type"],
            "compound_hive_evidence",
        )

        self.assertEqual(
            result["tools_used"],
            [
                "get_current_hive_witness_state",
                "get_hive_protocol_facts",
            ],
        )

        # Live list.
        for witness in (
            "alice",
            "bob",
            "carol",
        ):
            self.assertIn(
                f"@{witness}",
                result["answer"],
            )

        # Live current-producer state.
        self.assertIn(
            "Current block producer: **@alice**",
            result["answer"],
        )

        # Reviewed protocol evidence.
        self.assertIn(
            "Hive witnesses are also referred "
            "to as block producers. [S1]",
            result["answer"],
        )

        # User-visible provenance.
        self.assertIn(
            "## Official sources",
            result["answer"],
        )

        self.assertNotIn(
            "get_web_search",
            result["tools_used"],
        )
