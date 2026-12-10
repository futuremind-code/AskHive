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
    @patch("app.main._tool_agent")
    @patch("app.main.get_hive_witness_state")
    def test_witness_compound_request_uses_both_evidence_sources(
        self,
        witness_state,
        tool_agent,
    ):
        witness_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "alice",
            },
            "active_witnesses": [
                "alice",
                "bob",
            ],
        }

        tool_agent.answer.return_value = ToolAgentResult(
            answer="Witnesses produce blocks and support consensus.",
            grounded=True,
            retrieval_type="protocol_evidence_contract",
            tools_used=("get_hive_protocol_facts",),
            account=None,
        )

        result = answer_question(
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        witness_state.assert_called_once_with()
        tool_agent.answer.assert_called_once_with(
            "What does a Hive witness do?",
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
                "get_current_hive_witness_state",
                "get_hive_protocol_facts",
            ],
        )
        self.assertIn("@alice", result["answer"])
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
