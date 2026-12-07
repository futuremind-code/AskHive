import json
import unittest
from unittest.mock import patch

from app.tool_agent import ToolAgent


class ScriptedTransport:
    def __init__(self, responses):
        self.responses = list(responses)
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

        if not self.responses:
            raise AssertionError(
                "No scripted transport response remains."
            )

        response = self.responses.pop(0)

        if (
            response_format is not None
            and isinstance(response, dict)
            and response.get("message", {}).get("tool_calls")
        ):
            if not self.responses:
                raise AssertionError(
                    "No scripted evidence-selection response remains."
                )

            response = self.responses.pop(0)

        return response


def tool_response(topic):
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_hive_protocol_facts",
                        "arguments": {
                            "topic": topic,
                        },
                    },
                },
            ],
        },
    }


def selection_response(
    evidence_ids,
    limitations,
):
    return {
        "message": {
            "role": "assistant",
            "content": json.dumps({
                "topic": "hive_hbd",
                "evidence_ids": evidence_ids,
                "limitations": limitations,
            }),
        },
    }


class HiveHbdRoutingTests(unittest.TestCase):
    def _real_protocol_side_effect(self):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        return lambda topic: get_hive_protocol_knowledge(topic)

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_routes_hive_and_hbd_definition(
        self,
        mock_protocol,
    ):
        mock_protocol.side_effect = (
            self._real_protocol_side_effect()
        )

        transport = ScriptedTransport([
            tool_response("HIVE and HBD"),
            selection_response(
                ["HH1", "HH2"],
                ["HB1"],
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "What are HIVE and HBD?"
        )

        mock_protocol.assert_called_once_with("hive_hbd")
        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "protocol_evidence_contract",
        )
        self.assertIn(
            "HBD is Hive's native stablecoin",
            result.answer,
        )
        self.assertIn(
            "track one U.S. dollar",
            result.answer,
        )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_routes_hbd_to_hive_conversion(
        self,
        mock_protocol,
    ):
        mock_protocol.side_effect = (
            self._real_protocol_side_effect()
        )

        transport = ScriptedTransport([
            tool_response("HBD to HIVE"),
            selection_response(
                ["HH2", "HH3", "HH4"],
                ["HB1", "HB3"],
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "How do I convert HBD to HIVE?"
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "takes 3.5 days to finalize",
            result.answer,
        )
        self.assertIn(
            "median price",
            result.answer,
        )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_routes_hive_to_hbd_conversion(
        self,
        mock_protocol,
    ):
        mock_protocol.side_effect = (
            self._real_protocol_side_effect()
        )

        transport = ScriptedTransport([
            tool_response("HIVE to HBD"),
            selection_response(
                ["HH1", "HH2", "HH3", "HH5"],
                ["HB1", "HB4"],
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "How do I convert HIVE to HBD?"
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "collateral-based",
            result.answer,
        )
        self.assertIn(
            "HBD is received immediately",
            result.answer,
        )
        self.assertIn(
            "final collateral accounting takes 3.5 days",
            result.answer,
        )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_routes_hbd_savings(
        self,
        mock_protocol,
    ):
        mock_protocol.side_effect = (
            self._real_protocol_side_effect()
        )

        transport = ScriptedTransport([
            tool_response("HBD savings"),
            selection_response(
                ["HH2", "HH6", "HH7"],
                ["HB1", "HB2"],
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "How do HBD savings work?"
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "savings withdrawal takes three days",
            result.answer,
        )
        self.assertIn(
            "interest rate is variable",
            result.answer,
        )
        self.assertNotIn("8% APR", result.answer)
        self.assertNotIn("15% APR", result.answer)


if __name__ == "__main__":
    unittest.main()
