import json
import unittest

from app.tool_agent import (
    ToolAgent,
    _detect_protocol_topic,
)


class SelectorOnlyTransport:
    def __init__(self, selection):
        self.selection = selection
        self.calls = []

    def chat(
        self,
        messages,
        *,
        tools=None,
        response_format=None,
    ):
        self.calls.append({
            "messages": messages,
            "tools": tools,
            "response_format": response_format,
        })

        if tools is not None:
            raise AssertionError(
                "Deterministic pre-routing unexpectedly called "
                "the free-form tool router."
            )

        return {
            "message": {
                "role": "assistant",
                "content": json.dumps(self.selection),
            },
        }


class ProtocolPreroutingTests(unittest.TestCase):
    def test_detects_hive_to_hbd(self):
        self.assertEqual(
            _detect_protocol_topic(
                "How do I convert HIVE to HBD?"
            ),
            "hive_hbd",
        )

    def test_detects_hbd_to_hive(self):
        self.assertEqual(
            _detect_protocol_topic(
                "How do I convert HBD to HIVE?"
            ),
            "hive_hbd",
        )

    def test_detects_hbd_savings(self):
        self.assertEqual(
            _detect_protocol_topic(
                "How do HBD savings work?"
            ),
            "hive_hbd",
        )

    def test_detects_hive_power(self):
        self.assertEqual(
            _detect_protocol_topic(
                "What is Hive Power?"
            ),
            "hive_power",
        )

    def test_detects_witnesses(self):
        self.assertEqual(
            _detect_protocol_topic(
                "How does witness voting work?"
            ),
            "witnesses",
        )

    def test_current_witnesses_are_not_static_pre_routed(self):
        self.assertIsNone(
            _detect_protocol_topic(
                "Who are the current active Hive witnesses?"
            )
        )

    def test_detects_resource_credits(self):
        self.assertEqual(
            _detect_protocol_topic(
                "What are Resource Credits?"
            ),
            "resource_credits",
        )

    def test_detects_current_rc_balance(self):
        self.assertEqual(
            _detect_protocol_topic(
                "How much RC do I have right now?"
            ),
            "resource_credits",
        )

    def test_detects_specific_transaction_rc_cost(self):
        self.assertEqual(
            _detect_protocol_topic(
                "How much RC will this transaction cost?"
            ),
            "resource_credits",
        )

    def test_current_rc_balance_uses_static_boundary(self):
        transport = SelectorOnlyTransport({
            "topic": "resource_credits",
            "evidence_ids": [
                "RC1",
            ],
            "limitations": [
                "RB3",
            ],
        })

        result = ToolAgent(transport=transport).answer(
            "How much RC do I have right now?"
        )

        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "protocol_evidence_contract",
        )
        self.assertIn(
            "manabar called Resource Credits",
            result.answer,
        )
        self.assertIn(
            "does not establish an account's current",
            result.answer,
        )
        self.assertEqual(len(transport.calls), 1)

    def test_specific_rc_cost_uses_static_boundary(self):
        transport = SelectorOnlyTransport({
            "topic": "resource_credits",
            "evidence_ids": [
                "RC4",
                "RC7",
            ],
            "limitations": [
                "RB2",
                "RB4",
            ],
        })

        result = ToolAgent(transport=transport).answer(
            "How much RC will this transaction cost?"
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "Transactions on Hive consume Resource Credits",
            result.answer,
        )
        self.assertIn(
            "does not establish the current Resource Credit cost",
            result.answer,
        )
        self.assertNotIn("1010 RC", result.answer)
        self.assertNotIn("280572468", result.answer)
        self.assertEqual(len(transport.calls), 1)

    def test_unrelated_question_is_not_pre_routed(self):
        self.assertIsNone(
            _detect_protocol_topic(
                "Write a short haiku about bees."
            )
        )

    def test_hive_to_hbd_cannot_fall_through(self):
        transport = SelectorOnlyTransport({
            "topic": "hive_hbd",
            "evidence_ids": [
                "HH1",
                "HH2",
                "HH3",
                "HH5",
            ],
            "limitations": [
                "HB1",
                "HB4",
            ],
        })

        result = ToolAgent(transport=transport).answer(
            "How do I convert HIVE to HBD?"
        )

        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "protocol_evidence_contract",
        )
        self.assertEqual(
            result.tools_used,
            ("get_hive_protocol_facts",),
        )
        self.assertIn(
            "collateral-based",
            result.answer,
        )
        self.assertIn(
            "final collateral accounting takes 3.5 days",
            result.answer,
        )
        self.assertEqual(len(transport.calls), 1)

    def test_current_apr_uses_static_boundary(self):
        transport = SelectorOnlyTransport({
            "topic": "hive_hbd",
            "evidence_ids": [
                "HH2",
                "HH6",
                "HH7",
            ],
            "limitations": [
                "HB2",
            ],
        })

        result = ToolAgent(transport=transport).answer(
            "What is the current HBD savings APR?"
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "interest rate is variable",
            result.answer,
        )
        self.assertIn(
            "does not establish a fixed current",
            result.answer,
        )
        self.assertNotIn("8% APR", result.answer)
        self.assertNotIn("15% APR", result.answer)
        self.assertEqual(len(transport.calls), 1)


if __name__ == "__main__":
    unittest.main()
