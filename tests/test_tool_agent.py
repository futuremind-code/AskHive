import json
import unittest
from unittest.mock import patch

from app.hive import HiveUnavailable
from app.llm import LLMError
from app.web_search import WebSearchError
from app.tool_agent import (
    GENERAL_FINAL_SYSTEM_PROMPT,
    ToolAgent,
    ToolAgentEvidenceError,
    ToolAgentLimitError,
    ToolAgentRoutingError,
)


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

        if isinstance(response, Exception):
            raise response

        return response


def tool_response(name, arguments=None):
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": name,
                        "arguments": arguments or {},
                    },
                },
            ],
        },
    }


def text_response(content):
    return {
        "message": {
            "role": "assistant",
            "content": content,
        },
    }


class ToolAgentTests(unittest.TestCase):
    @patch("app.tool_agent.build_account_evidence")
    def test_routes_account_question(self, mock_account):
        mock_account.return_value = {
            "source": "Hive blockchain public API",
            "retrieved_account": "futuremind",
            "account": {
                "name": "futuremind",
                "vesting_shares": "3990.538050",
            },
            "recent_posts": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_account",
                {"username": "@futuremind"},
            ),
            text_response("Grounded account answer."),
            text_response("Grounded account answer."),
        ])

        result = ToolAgent(transport=transport).answer(
            "Tell me about @futuremind."
        )

        self.assertTrue(result.grounded)
        self.assertEqual(result.account, "futuremind")
        self.assertEqual(
            result.tools_used,
            ("get_hive_account",),
        )
        self.assertEqual(
            result.answer,
            "Grounded account answer.",
        )

    @patch("app.tool_agent.get_hive_witness_state")
    def test_routes_witness_state_question(self, mock_state):
        mock_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "active_witnesses": ["alice", "bob"],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_current_hive_witness_state",
                {},
            ),
            text_response("Current witnesses are alice and bob."),
            text_response("Current witnesses are alice and bob."),
        ])

        result = ToolAgent(transport=transport).answer(
            "Who are the current witnesses?"
        )

        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "witness_state",
        )
        self.assertEqual(
            result.tools_used,
            ("get_current_hive_witness_state",),
        )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_protocol_answer_uses_deterministic_renderer(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        mock_protocol.side_effect = (
            lambda topic: get_hive_protocol_knowledge(topic)
        )

        selection = {
            "topic": "witnesses",
            "evidence_ids": ["P1", "P2", "P5"],
            "limitations": ["U1", "U2"],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "witnesses"},
            ),
            text_response(json.dumps(selection)),
        ])

        result = ToolAgent(transport=transport).answer(
            "Explain Hive witnesses and block production."
        )

        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "protocol_evidence_contract",
        )
        self.assertIn(
            "Hive witnesses are also referred to as block producers.",
            result.answer,
        )
        self.assertIn(
            "Hive states that witnesses produce blocks every "
            "three seconds.",
            result.answer,
        )
        self.assertNotIn(
            "100 HP per vote",
            result.answer,
        )

    def test_general_question_uses_final_personality_renderer(self):
        transport = ScriptedTransport([
            text_response(
                "I'm just an AI assistant."
            ),
            text_response(
                "Pretty good! I've been keeping busy today. 😄"
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "How are you today?"
        )

        self.assertFalse(result.grounded)
        self.assertIsNone(result.retrieval_type)
        self.assertEqual(result.tools_used, ())
        self.assertEqual(
            result.answer,
            "Pretty good! I've been keeping busy today. 😄",
        )
        self.assertEqual(len(transport.calls), 2)

        final_messages = transport.calls[1]["messages"]

        self.assertEqual(
            final_messages[0]["content"],
            GENERAL_FINAL_SYSTEM_PROMPT,
        )
        self.assertIn(
            "How are you today?",
            final_messages[-1]["content"],
        )

    def test_general_question_includes_conversation_history(self):
        transport = ScriptedTransport([
            text_response(
                "Router response should not become the final answer."
            ),
            text_response(
                "You said your favorite color was blue."
            ),
        ])

        history = [
            {
                "role": "user",
                "content": "My favorite color is blue.",
            },
            {
                "role": "assistant",
                "content": "Got it.",
            },
        ]

        result = ToolAgent(transport=transport).answer(
            "What color did I say I liked?",
            history=history,
        )

        self.assertFalse(result.grounded)
        self.assertEqual(result.tools_used, ())
        self.assertEqual(
            result.answer,
            "You said your favorite color was blue.",
        )
        self.assertEqual(len(transport.calls), 2)

        # Router receives conversation history.
        self.assertEqual(
            transport.calls[0]["messages"][1:3],
            history,
        )

        # Final personality renderer must receive it too.
        final_messages = transport.calls[1]["messages"]

        self.assertEqual(
            final_messages[0]["content"],
            GENERAL_FINAL_SYSTEM_PROMPT,
        )
        self.assertEqual(
            final_messages[1:3],
            history,
        )
        self.assertIn(
            "What color did I say I liked?",
            final_messages[-1]["content"],
        )

    def test_web_search_answer_appends_exact_supplied_sources(self):
        evidence = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest artificial intelligence news",
            "results": [
                {
                    "title": "First Source",
                    "url": "https://example.com/first",
                    "content": "First source evidence.",
                    "published_date": (
                        "Mon, 07 Dec 2026 12:00:00 GMT"
                    ),
                },
                {
                    "title": "Second Source",
                    "url": "https://example.org/second",
                    "content": "Second source evidence.",
                },
            ],
        }

        transport = ScriptedTransport([
            text_response(
                "Here is the web-grounded analysis."
            ),
        ])

        answer = ToolAgent(
            transport=transport
        )._render_general_result(
            "What is the latest AI news?",
            [evidence],
        )

        self.assertEqual(
            answer,
            (
                "Here is the web-grounded analysis.\n\n"
                "Sources:\n"
                "[1] First Source — "
                "Mon, 07 Dec 2026 12:00:00 GMT — "
                "https://example.com/first\n"
                "[2] Second Source — date unavailable — "
                "https://example.org/second"
            ),
        )

    def test_web_search_evidence_is_numbered_for_inline_citations(self):
        evidence = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest AI news",
            "results": [
                {
                    "title": "First Source",
                    "url": "https://example.com/first",
                    "content": "First evidence passage.",
                    "published_date": "Mon, 07 Dec 2026 12:00:00 GMT",
                },
                {
                    "title": "Second Source",
                    "url": "https://example.org/second",
                    "content": "Second evidence passage.",
                },
            ],
        }

        transport = ScriptedTransport([
            text_response(
                "The first development is supported by source [1]."
            ),
        ])

        ToolAgent(
            transport=transport
        )._render_general_result(
            "What is the latest AI news?",
            [evidence],
        )

        final_user_message = transport.calls[0][
            "messages"
        ][-1]["content"]

        self.assertIn(
            "WEB SOURCE [1]",
            final_user_message,
        )
        self.assertIn(
            "title: First Source",
            final_user_message,
        )
        self.assertIn(
            "published_date: Mon, 07 Dec 2026 12:00:00 GMT",
            final_user_message,
        )
        self.assertIn(
            "content: First evidence passage.",
            final_user_message,
        )

        self.assertIn(
            "WEB SOURCE [2]",
            final_user_message,
        )
        self.assertIn(
            "published_date: date unavailable",
            final_user_message,
        )

    def test_web_extract_upgrades_matching_search_source_content(self):
        search_packet = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest AI developments",
            "results": [
                {
                    "title": "First Source",
                    "url": "https://example.com/first",
                    "content": "Short search snippet.",
                    "published_date": (
                        "Mon, 07 Dec 2026 12:00:00 GMT"
                    ),
                },
                {
                    "title": "Second Source",
                    "url": "https://example.org/second",
                    "content": "Second search snippet.",
                },
            ],
        }

        extract_packet = {
            "source": "Tavily web extract",
            "retrieval_type": "web_extract",
            "query": "latest AI developments",
            "results": [
                {
                    "url": "https://example.com/first",
                    "content": (
                        "Detailed extracted evidence from "
                        "the first source."
                    ),
                },
            ],
            "failed_results": [],
        }

        transport = ScriptedTransport([
            text_response(
                "The extracted source supports this finding [1]."
            ),
        ])

        ToolAgent(
            transport=transport
        )._render_general_result(
            "Research the latest AI developments.",
            [
                search_packet,
                extract_packet,
            ],
        )

        final_user_message = transport.calls[0][
            "messages"
        ][-1]["content"]

        self.assertIn(
            "WEB SOURCE [1]",
            final_user_message,
        )
        self.assertIn(
            "title: First Source",
            final_user_message,
        )
        self.assertIn(
            (
                "content: Detailed extracted evidence "
                "from the first source."
            ),
            final_user_message,
        )
        self.assertNotIn(
            "content: Short search snippet.",
            final_user_message,
        )

        self.assertIn(
            "WEB SOURCE [2]",
            final_user_message,
        )
        self.assertIn(
            "content: Second search snippet.",
            final_user_message,
        )

    def test_non_web_answer_does_not_append_sources(self):
        transport = ScriptedTransport([
            text_response(
                "Pretty good! I've been busy today."
            ),
        ])

        answer = ToolAgent(
            transport=transport
        )._render_general_result(
            "How are you today?",
            [],
        )

        self.assertEqual(
            answer,
            "Pretty good! I've been busy today.",
        )

    @patch(
        "app.tool_agent.search_web",
        create=True,
    )
    def test_routes_current_general_question_to_web_search(
        self,
        mock_search,
    ):
        mock_search.return_value = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest artificial intelligence news",
            "results": [
                {
                    "title": "AI News",
                    "url": "https://example.com/ai-news",
                    "content": "A current AI development.",
                },
            ],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_web_search",
                {
                    "query": (
                        "latest artificial intelligence news"
                    ),
                },
            ),
            text_response(
                "Router finished after web retrieval."
            ),
            text_response(
                "Here is the latest AI information "
                "from the retrieved source."
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "What is the latest news in artificial intelligence?"
        )

        mock_search.assert_called_once_with(
            "latest artificial intelligence news",
            max_results=5,
        )

        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "web_search",
        )
        self.assertEqual(
            result.tools_used,
            ("get_web_search",),
        )
        self.assertEqual(
            result.answer,
            (
                "Here is the latest AI information "
                "from the retrieved source.\n\n"
                "Sources:\n"
                "[1] AI News — date unavailable — "
                "https://example.com/ai-news"
            ),
        )

        self.assertEqual(len(transport.calls), 3)

        final_messages = transport.calls[2]["messages"]

        self.assertEqual(
            final_messages[0]["content"],
            GENERAL_FINAL_SYSTEM_PROMPT,
        )
        self.assertIn(
            "WEB SEARCH EVIDENCE:",
            final_messages[-1]["content"],
        )
        self.assertIn(
            "WEB SOURCE [1]",
            final_messages[-1]["content"],
        )
        self.assertIn(
            "title: AI News",
            final_messages[-1]["content"],
        )
        self.assertIn(
            "content: A current AI development.",
            final_messages[-1]["content"],
        )
        self.assertNotIn(
            "https://example.com/ai-news",
            final_messages[-1]["content"],
        )

    @patch("app.tool_agent.search_web")
    def test_casual_conversation_does_not_use_web_search(
        self,
        mock_search,
    ):
        transport = ScriptedTransport([
            text_response("No tool needed."),
            text_response(
                "Pretty good! I've been keeping busy today. 😄"
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "How are you today?"
        )

        mock_search.assert_not_called()
        self.assertEqual(result.tools_used, ())
        self.assertFalse(result.grounded)

    @patch("app.tool_agent.search_web")
    def test_hive_protocol_pre_router_wins_over_web_search(
        self,
        mock_search,
    ):
        result = ToolAgent().answer(
            "What is Hive Power?"
        )

        mock_search.assert_not_called()
        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "protocol_evidence_contract",
        )
        self.assertIn(
            "get_hive_protocol_facts",
            result.tools_used,
        )

    @patch("app.tool_agent.extract_web")
    @patch("app.tool_agent.search_web")
    def test_web_extract_may_follow_search_results(
        self,
        mock_search,
        mock_extract,
    ):
        mock_search.return_value = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest AI developments",
            "results": [
                {
                    "title": "First Source",
                    "url": "https://example.com/first",
                    "content": "Search snippet one.",
                },
                {
                    "title": "Second Source",
                    "url": "https://example.org/second",
                    "content": "Search snippet two.",
                },
            ],
        }

        mock_extract.return_value = {
            "source": "Tavily web extract",
            "retrieval_type": "web_extract",
            "query": "latest AI developments",
            "results": [
                {
                    "url": "https://example.com/first",
                    "content": "Detailed extracted evidence.",
                },
            ],
            "failed_results": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_web_search",
                {"query": "latest AI developments"},
            ),
            tool_response(
                "get_web_extract",
                {
                    "urls": [
                        "https://example.com/first",
                    ],
                    "query": "latest AI developments",
                },
            ),
            text_response(
                "Research complete."
            ),
            text_response(
                "The detailed source supports this finding [1]."
            ),
        ])

        result = ToolAgent(transport=transport).answer(
            "Research the latest AI developments in more detail."
        )

        mock_search.assert_called_once_with(
            "latest AI developments",
            max_results=5,
        )

        mock_extract.assert_called_once_with(
            ["https://example.com/first"],
            query="latest AI developments",
        )

        self.assertTrue(result.grounded)

        self.assertEqual(
            result.tools_used,
            (
                "get_web_search",
                "get_web_extract",
            ),
        )

    @patch("app.tool_agent.extract_web")
    @patch("app.tool_agent.search_web")
    def test_web_extract_caps_authorized_search_urls_to_three(
        self,
        mock_search,
        mock_extract,
    ):
        urls = [
            f"https://example.com/{index}"
            for index in range(5)
        ]

        mock_search.return_value = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest AI developments",
            "results": [
                {
                    "title": f"Source {index}",
                    "url": url,
                    "content": f"Search evidence {index}.",
                }
                for index, url in enumerate(urls)
            ],
        }

        mock_extract.return_value = {
            "source": "Tavily web extract",
            "retrieval_type": "web_extract",
            "query": "latest AI developments",
            "results": [
                {
                    "url": urls[0],
                    "content": "Detailed extracted evidence.",
                },
            ],
            "failed_results": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_web_search",
                {"query": "latest AI developments"},
            ),
            tool_response(
                "get_web_extract",
                {
                    "urls": urls,
                    "query": "latest AI developments",
                },
            ),
            text_response("Research complete."),
            text_response(
                "Detailed finding supported by [1]."
            ),
        ])

        ToolAgent(transport=transport).answer(
            "Research the latest AI developments in detail."
        )

        mock_extract.assert_called_once_with(
            urls[:3],
            query="latest AI developments",
        )

    @patch("app.tool_agent.extract_web")
    @patch("app.tool_agent.search_web")
    def test_web_extract_rejects_url_not_returned_by_search(
        self,
        mock_search,
        mock_extract,
    ):
        mock_search.return_value = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest AI developments",
            "results": [
                {
                    "title": "Authorized Source",
                    "url": "https://example.com/authorized",
                    "content": "Authorized search evidence.",
                },
            ],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_web_search",
                {
                    "query": "latest AI developments",
                },
            ),
            tool_response(
                "get_web_extract",
                {
                    "urls": [
                        "https://evil.example/unapproved",
                    ],
                    "query": "latest AI developments",
                },
            ),
        ])

        with self.assertRaisesRegex(
            ToolAgentRoutingError,
            "not returned by the prior web search",
        ):
            ToolAgent(transport=transport).answer(
                "Research the latest AI developments in more detail."
            )

        mock_search.assert_called_once_with(
            "latest AI developments",
            max_results=5,
        )

        mock_extract.assert_not_called()

        self.assertEqual(
            len(transport.calls),
            2,
        )

    @patch("app.tool_agent.extract_web")
    def test_web_extract_requires_prior_web_search(
        self,
        mock_extract,
    ):
        transport = ScriptedTransport([
            tool_response(
                "get_web_extract",
                {
                    "urls": [
                        "https://example.com/article",
                    ],
                    "query": "detailed findings",
                },
            ),
        ])

        with self.assertRaisesRegex(
            ToolAgentRoutingError,
            "requires a prior web search",
        ):
            ToolAgent(transport=transport).answer(
                "Research this topic in detail."
            )

        mock_extract.assert_not_called()

        self.assertEqual(
            len(transport.calls),
            1,
        )

    @patch("app.tool_agent.search_web")
    def test_web_search_failure_fails_closed(
        self,
        mock_search,
    ):
        mock_search.side_effect = WebSearchError(
            "Tavily web search request failed."
        )

        transport = ScriptedTransport([
            tool_response(
                "get_web_search",
                {
                    "query": "latest artificial intelligence news",
                },
            ),
        ])

        with self.assertRaises(WebSearchError):
            ToolAgent(transport=transport).answer(
                "What is the latest news in artificial intelligence?"
            )

        mock_search.assert_called_once_with(
            "latest artificial intelligence news",
            max_results=5,
        )

        self.assertEqual(len(transport.calls), 1)

    def test_unknown_tool_fails_closed(self):
        transport = ScriptedTransport([
            tool_response(
                "delete_everything",
                {},
            ),
        ])

        with self.assertRaises(ToolAgentRoutingError):
            ToolAgent(transport=transport).answer("Do something.")

    def test_invalid_tool_arguments_fail_closed(self):
        agent = ToolAgent(
            transport=ScriptedTransport([])
        )

        with self.assertRaises(ToolAgentRoutingError):
            agent._execute_tool(
                "get_current_hive_witness_state",
                {"unexpected": True},
            )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_invalid_evidence_id_fails_closed(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        mock_protocol.side_effect = (
            lambda topic: get_hive_protocol_knowledge(topic)
        )

        selection = {
            "topic": "witnesses",
            "evidence_ids": ["P999"],
            "limitations": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "witnesses"},
            ),
            text_response(json.dumps(selection)),
        ])

        with self.assertRaises(ToolAgentEvidenceError):
            ToolAgent(transport=transport).answer(
                "Explain Hive witnesses."
            )

    @patch("app.tool_agent.get_hive_witness_state")
    def test_hive_unavailable_propagates(self, mock_state):
        mock_state.side_effect = HiveUnavailable(
            "Hive API unavailable."
        )

        transport = ScriptedTransport([
            tool_response(
                "get_current_hive_witness_state",
                {},
            ),
        ])

        with self.assertRaises(HiveUnavailable):
            ToolAgent(transport=transport).answer(
                "Who are the current witnesses?"
            )

    def test_transport_failure_propagates(self):
        transport = ScriptedTransport([
            LLMError("Ollama unavailable."),
        ])

        with self.assertRaises(LLMError):
            ToolAgent(transport=transport).answer("Hello.")

    def test_tool_round_limit_is_enforced(self):
        transport = ScriptedTransport([
            tool_response(
                "get_current_hive_witness_state",
                {},
            ),
        ])

        with patch(
            "app.tool_agent.get_hive_witness_state",
            return_value={
                "retrieval_type": "witness_state",
            },
        ):
            with self.assertRaises(ToolAgentLimitError):
                ToolAgent(
                    transport=transport,
                    max_tool_rounds=1,
                ).answer("Keep calling tools.")

    def test_rejects_empty_message(self):
        transport = ScriptedTransport([])

        with self.assertRaises(ValueError):
            ToolAgent(transport=transport).answer("   ")


    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_incomplete_broad_protocol_selection_fails_closed(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        incomplete_selection = {
            "topic": "witnesses",
            "evidence_ids": ["P1", "P2", "P4", "P5", "P7"],
            "limitations": ["U1"],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "witnesses"},
            ),
            text_response(
                json.dumps(incomplete_selection)
            ),
            text_response(
                json.dumps(incomplete_selection)
            ),
        ])

        with self.assertRaisesRegex(
            ToolAgentEvidenceError,
            "invalid protocol evidence",
        ):
            ToolAgent(transport=transport).answer(
                "Explain Hive witnesses, witness voting, "
                "block production, and governance."
            )


    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_incomplete_selection_succeeds_after_one_retry(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        incomplete = {
            "topic": "witnesses",
            "evidence_ids": ["P1", "P2", "P4", "P5", "P7"],
            "limitations": ["U1"],
        }
        complete = {
            "topic": "witnesses",
            "evidence_ids": [
                "P1",
                "P2",
                "P3",
                "P4",
                "P5",
                "P6",
                "P7",
            ],
            "limitations": ["U1", "U2", "U3", "U4"],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "witnesses"},
            ),
            text_response(json.dumps(incomplete)),
            text_response(json.dumps(complete)),
        ])

        result = ToolAgent(transport=transport).answer(
            "Explain Hive witnesses, witness voting, "
            "block production, and governance."
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "Delegated Proof of Stake",
            result.answer,
        )
        self.assertIn(
            "staked HIVE is used to vote on governance",
            result.answer,
        )
        self.assertEqual(len(transport.calls), 2)

        retry_message = (
            transport.calls[1]["messages"][-1]["content"]
        )

        self.assertIn(
            "governance: P3, P6",
            retry_message,
        )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_incomplete_retry_fails_closed(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        incomplete = {
            "topic": "witnesses",
            "evidence_ids": ["P1", "P2", "P4", "P5", "P7"],
            "limitations": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "witnesses"},
            ),
            text_response(json.dumps(incomplete)),
            text_response(json.dumps(incomplete)),
        ])

        with self.assertRaises(
            ToolAgentEvidenceError
        ):
            ToolAgent(transport=transport).answer(
                "Explain Hive witnesses, witness voting, "
                "block production, and governance."
            )

        self.assertEqual(len(transport.calls), 2)

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_invented_evidence_id_on_retry_fails_closed(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        incomplete = {
            "topic": "witnesses",
            "evidence_ids": ["P1", "P2", "P4", "P5", "P7"],
            "limitations": [],
        }
        invented = {
            "topic": "witnesses",
            "evidence_ids": [
                "P1",
                "P2",
                "P3",
                "P4",
                "P5",
                "P6",
                "P7",
                "P999",
            ],
            "limitations": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "witnesses"},
            ),
            text_response(json.dumps(incomplete)),
            text_response(json.dumps(invented)),
        ])

        with self.assertRaises(
            ToolAgentEvidenceError
        ):
            ToolAgent(transport=transport).answer(
                "Explain Hive witnesses, witness voting, "
                "block production, and governance."
            )

        self.assertEqual(len(transport.calls), 2)

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_protocol_selector_permits_only_one_retry(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import (
            get_hive_protocol_knowledge,
        )

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        incomplete = {
            "topic": "witnesses",
            "evidence_ids": ["P1", "P2", "P4", "P5", "P7"],
            "limitations": [],
        }
        complete = {
            "topic": "witnesses",
            "evidence_ids": [
                "P1",
                "P2",
                "P3",
                "P4",
                "P5",
                "P6",
                "P7",
            ],
            "limitations": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "witnesses"},
            ),
            text_response(json.dumps(incomplete)),
            text_response(json.dumps(incomplete)),
            text_response(json.dumps(complete)),
        ])

        with self.assertRaises(
            ToolAgentEvidenceError
        ):
            ToolAgent(transport=transport).answer(
                "Explain Hive witnesses, witness voting, "
                "block production, and governance."
            )

        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(len(transport.responses), 1)
    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_routes_hive_power_protocol_question(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import get_hive_protocol_knowledge

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        selection = {
            "topic": "hive_power",
            "evidence_ids": ["HP1", "HP2"],
            "limitations": ["HU1"],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "Hive Power"},
            ),
            text_response(json.dumps(selection)),
        ])

        result = ToolAgent(transport=transport).answer(
            "What is Hive Power?"
        )

        mock_protocol.assert_called_once_with("hive_power")
        self.assertTrue(result.grounded)
        self.assertEqual(
            result.retrieval_type,
            "protocol_evidence_contract",
        )
        self.assertIn(
            "VESTS are the fundamental accounting unit",
            result.answer,
        )
        self.assertIn(
            "locked form of HIVE",
            result.answer,
        )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_routes_vests_conversion_question(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import get_hive_protocol_knowledge

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        selection = {
            "topic": "hive_power",
            "evidence_ids": [
                "HP1",
                "HP2",
                "HP4",
                "HP5",
            ],
            "limitations": [
                "HU1",
                "HU2",
                "HU3",
            ],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "VESTS conversion"},
            ),
            text_response(json.dumps(selection)),
        ])

        result = ToolAgent(transport=transport).answer(
            "How do I convert VESTS to Hive Power?"
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "total_vesting_fund_hive",
            result.answer,
        )
        self.assertIn(
            "total_vesting_shares",
            result.answer,
        )
        self.assertIn(
            "does not support a fixed permanent",
            result.answer,
        )

    @patch("app.tool_agent.get_hive_protocol_knowledge")
    def test_routes_power_down_question(
        self,
        mock_protocol,
    ):
        from app.protocol_knowledge import get_hive_protocol_knowledge

        real_get = get_hive_protocol_knowledge
        mock_protocol.side_effect = lambda topic: real_get(topic)

        selection = {
            "topic": "hive_power",
            "evidence_ids": ["HP6"],
            "limitations": ["HU4"],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_hive_protocol_facts",
                {"topic": "power down"},
            ),
            text_response(json.dumps(selection)),
        ])

        result = ToolAgent(transport=transport).answer(
            "What happens when I power down?"
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "13 equal weekly portions",
            result.answer,
        )
        self.assertIn(
            "first portion available one week",
            result.answer,
        )


if __name__ == "__main__":
    unittest.main()


class CurrentBlockProducerRoutingTests(unittest.TestCase):
    def test_current_block_producer_bypasses_static_protocol_route(self):
        from app.tool_agent import _detect_protocol_topic

        self.assertIsNone(
            _detect_protocol_topic(
                "Who is producing the current Hive block?"
            )
        )

    def test_general_block_producer_question_keeps_static_protocol_route(self):
        from app.tool_agent import _detect_protocol_topic

        self.assertEqual(
            _detect_protocol_topic(
                "What is a Hive block producer?"
            ),
            "witnesses",
        )


class LiveWitnessStateDetectionTests(unittest.TestCase):
    def test_current_witness_is_live_state(self):
        from app.tool_agent import _detect_live_witness_state_request

        self.assertTrue(
            _detect_live_witness_state_request(
                "Who are the current witnesses?"
            )
        )

    def test_current_block_producer_is_live_state(self):
        from app.tool_agent import _detect_live_witness_state_request

        self.assertTrue(
            _detect_live_witness_state_request(
                "Who is producing the current Hive block?"
            )
        )

    def test_live_witness_schedule_is_live_state(self):
        from app.tool_agent import _detect_live_witness_state_request

        self.assertTrue(
            _detect_live_witness_state_request(
                "What is the live Hive witness schedule?"
            )
        )

    def test_general_block_producer_explanation_is_not_live_state(self):
        from app.tool_agent import _detect_live_witness_state_request

        self.assertFalse(
            _detect_live_witness_state_request(
                "What is a Hive block producer?"
            )
        )

    def test_general_block_production_explanation_is_not_live_state(self):
        from app.tool_agent import _detect_live_witness_state_request

        self.assertFalse(
            _detect_live_witness_state_request(
                "Explain Hive block production."
            )
        )

    def test_unrelated_current_question_is_not_live_witness_state(self):
        from app.tool_agent import _detect_live_witness_state_request

        self.assertFalse(
            _detect_live_witness_state_request(
                "What is the current Bitcoin block?"
            )
        )


class DeterministicLiveWitnessRoutingTests(unittest.TestCase):
    @patch("app.tool_agent.get_hive_witness_state")
    def test_current_block_producer_uses_live_state_without_model_routing(
        self,
        mock_state,
    ):
        mock_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "alice",
                "head_block_number": 123456,
            },
            "witness_schedule": {
                "current_shuffled_witnesses": [
                    "alice",
                    "bob",
                ],
            },
            "active_witnesses": [
                "alice",
                "bob",
            ],
        }

        transport = ScriptedTransport([])

        result = ToolAgent(
            transport=transport
        ).answer(
            "Who is producing the current Hive block?"
        )

        mock_state.assert_called_once_with()

        self.assertEqual(
            result.retrieval_type,
            "witness_state",
        )
        self.assertTrue(result.grounded)
        self.assertEqual(
            result.tools_used,
            ("get_current_hive_witness_state",),
        )
        self.assertEqual(
            transport.calls,
            [],
        )


class LiveWitnessListIntentTests(unittest.TestCase):
    def test_detects_current_active_witness_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "who are all of the active hive "
                "witnesses currently"
            )
        )

    def test_detects_plain_hive_witness_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "list all of the hive witnesses"
            )
        )

    def test_detects_witness_list_and_rankings_as_list_need(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "give me a list of witnesses "
                "and rankings"
            )
        )

    def test_current_single_block_producer_is_not_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertFalse(
            _detect_live_witness_list_request(
                "Who is producing the current Hive block?"
            )
        )

    def test_general_witness_explanation_is_not_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertFalse(
            _detect_live_witness_list_request(
                "What does a Hive witness do?"
            )
        )

    @patch("app.tool_agent.get_hive_witness_state")
    def test_active_witness_question_returns_full_live_list(
        self,
        mock_state,
    ):
        mock_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "alice",
                "head_block_number": 123456,
            },
            "witness_schedule": {
                "current_shuffled_witnesses": [
                    "alice",
                    "bob",
                    "carol",
                ],
                "num_scheduled_witnesses": 3,
                "max_voted_witnesses": 2,
                "max_miner_witnesses": 0,
                "max_runner_witnesses": 1,
            },
            "active_witnesses": [
                "alice",
                "bob",
                "carol",
            ],
        }

        transport = ScriptedTransport([])

        result = ToolAgent(
            transport=transport
        ).answer(
            "who are all of the active hive "
            "witnesses currently"
        )

        mock_state.assert_called_once_with()

        self.assertEqual(
            result.retrieval_type,
            "witness_state",
        )
        self.assertTrue(result.grounded)
        self.assertEqual(
            result.tools_used,
            (
                "get_current_hive_witness_state",
            ),
        )
        self.assertEqual(
            transport.calls,
            [],
        )

        for witness in (
            "alice",
            "bob",
            "carol",
        ):
            self.assertIn(
                f"@{witness}",
                result.answer,
            )

    @patch("app.tool_agent.get_hive_witness_state")
    def test_ranking_word_does_not_invent_ranks(
        self,
        mock_state,
    ):
        mock_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "alice",
            },
            "witness_schedule": {
                "current_shuffled_witnesses": [
                    "alice",
                    "bob",
                ],
                "num_scheduled_witnesses": 2,
            },
            "active_witnesses": [
                "alice",
                "bob",
            ],
        }

        result = ToolAgent(
            transport=ScriptedTransport([])
        ).answer(
            "give me a list of witnesses "
            "and rankings"
        )

        self.assertIn(
            "@alice",
            result.answer,
        )
        self.assertIn(
            "@bob",
            result.answer,
        )

        self.assertIn(
            "does not establish ranking",
            result.answer.lower(),
        )


class LiveWitnessListPhrasingTests(unittest.TestCase):
    def test_full_list_of_witnesses(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "give me a full list of the witnesses"
            )
        )

    def test_full_witness_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "give me the full witness list"
            )
        )

    def test_show_witness_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "show me the witness list"
            )
        )

    def test_show_all_hive_witnesses(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "show me all the Hive witnesses"
            )
        )

    def test_can_i_see_all_witnesses(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "can I see all the witnesses?"
            )
        )

    def test_what_are_all_hive_witnesses(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "what are all the Hive witnesses?"
            )
        )

    def test_list_the_witnesses(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "list the witnesses"
            )
        )

    def test_list_hive_witnesses(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertTrue(
            _detect_live_witness_list_request(
                "list Hive witnesses"
            )
        )

    def test_general_witness_information_is_not_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertFalse(
            _detect_live_witness_list_request(
                "tell me about the Hive witnesses"
            )
        )

    def test_witness_role_question_is_not_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertFalse(
            _detect_live_witness_list_request(
                "what do Hive witnesses do?"
            )
        )

    def test_witness_voting_question_is_not_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertFalse(
            _detect_live_witness_list_request(
                "how does Hive witness voting work?"
            )
        )

    def test_single_current_producer_is_not_list(self):
        from app.tool_agent import (
            _detect_live_witness_list_request,
        )

        self.assertFalse(
            _detect_live_witness_list_request(
                "who is the current Hive block producer?"
            )
        )
