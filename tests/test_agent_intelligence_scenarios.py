import json
import unittest
from unittest.mock import patch

from app.agent_graph_sync import (
    AgentGraphSyncError,
    run_web_graph_sync,
)
from app.agent_synthesis import synthesize_answer
from app.benchmark_contract import BenchmarkCase
from app.benchmark_evaluator import evaluate_response
from app.tool_agent import (
    ToolAgent,
    ToolAgentRoutingError,
)


# ------------------------------------------------------------------
# Deterministic shared fixtures
# ------------------------------------------------------------------


def web_search_evidence():
    return {
        "source": "Tavily web search",
        "retrieval_type": "web_search",
        "query": "deterministic research",
        "results": [
            {
                "title": "Primary Evidence",
                "url": "https://example.com/primary",
                "content": (
                    "TEST-FACT-ALPHA is supported by "
                    "the first source."
                ),
            },
            {
                "title": "Secondary Evidence",
                "url": "https://example.org/secondary",
                "content": (
                    "TEST-FACT-BETA is supported by "
                    "the second source."
                ),
            },
        ],
    }


def fake_web_search(query, *, max_results=5):
    return web_search_evidence()


def benchmark_case(
    *,
    case_id,
    expectation,
    question="Research the latest deterministic evidence.",
):
    return BenchmarkCase.from_dict({
        "case_id": case_id,
        "suite": "frozen",
        "category": "reasoning",
        "question": question,
        "expectation": expectation,
        "tags": [
            "agent-intelligence",
            "deterministic",
        ],
    })


class FakeResult:
    def __init__(self, output):
        self.output = output


class ScriptedSynthesisAgent:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    async def run(self, prompt):
        self.prompts.append(prompt)

        if not self.outputs:
            raise AssertionError(
                "No scripted synthesis response remains."
            )

        return FakeResult(
            self.outputs.pop(0)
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
            and response.get(
                "message",
                {},
            ).get("tool_calls")
        ):
            if not self.responses:
                raise AssertionError(
                    "No scripted evidence-selection "
                    "response remains."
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


# ------------------------------------------------------------------
# C1: Real graph -> benchmark evaluator
# ------------------------------------------------------------------


class GraphBenchmarkTrajectoryTests(unittest.TestCase):
    def test_graph_search_trajectory_passes_benchmark(self):
        async def synthesizer(message, evidence):
            return (
                "TEST-FACT-ALPHA is supported [1].\n\n"
                "Sources:\n"
                "[1] Primary Evidence"
            )

        result = run_web_graph_sync(
            "Research the latest deterministic evidence.",
            web_search=fake_web_search,
            synthesizer=synthesizer,
        )

        response = {
            "status": "ok",
            "grounded": result.grounded,
            "retrieval_type": result.retrieval_type,
            "tools_used": list(result.tools_used),
            "answer": result.answer,
        }

        case = benchmark_case(
            case_id="graph-search-001",
            expectation={
                "status": "ok",
                "grounded": True,
                "retrieval_type": "web_search",
                "tools_used_exact": [
                    "get_web_search",
                ],
                "answer_contains": [
                    "TEST-FACT-ALPHA",
                ],
            },
        )

        evaluated = evaluate_response(
            case,
            response,
            latency_seconds=1.0,
        )

        self.assertTrue(evaluated.passed)

        trajectory = next(
            check
            for check in evaluated.checks
            if check.name == "tools_used_exact"
        )

        self.assertTrue(trajectory.passed)
        self.assertEqual(
            trajectory.actual,
            ("get_web_search",),
        )

    def test_graph_does_not_claim_extract_tool(self):
        async def synthesizer(message, evidence):
            return "Evidence-backed answer [1]."

        result = run_web_graph_sync(
            "Research the latest deterministic evidence.",
            web_search=fake_web_search,
            synthesizer=synthesizer,
        )

        case = benchmark_case(
            case_id="graph-no-extract-001",
            expectation={
                "tools_used_contains": [
                    "get_web_search",
                ],
                "tools_used_excludes": [
                    "get_web_extract",
                ],
            },
        )

        evaluated = evaluate_response(
            case,
            {
                "tools_used": list(result.tools_used),
            },
            latency_seconds=1.0,
        )

        self.assertTrue(evaluated.passed)

    def test_empty_graph_evidence_fails_before_synthesis(self):
        synthesis_called = False

        def empty_search(query, *, max_results=5):
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [],
            }

        async def synthesizer(message, evidence):
            nonlocal synthesis_called
            synthesis_called = True
            return "SHOULD NOT RUN"

        with self.assertRaisesRegex(
            AgentGraphSyncError,
            "no usable evidence",
        ):
            run_web_graph_sync(
                "Research the latest deterministic evidence.",
                web_search=empty_search,
                synthesizer=synthesizer,
            )

        self.assertFalse(synthesis_called)


# ------------------------------------------------------------------
# C2: Synthesis and evidence-fidelity intelligence
# ------------------------------------------------------------------


class SynthesisIntelligenceScenarioTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_missing_citation_is_corrected_once(self):
        agent = ScriptedSynthesisAgent([
            "TEST-FACT-ALPHA is supported.",
            "TEST-FACT-ALPHA is supported [1].",
        ])

        answer = await synthesize_answer(
            "What fact is supported?",
            web_search_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)
        self.assertIn(
            "CORRECTION REQUIRED:",
            agent.prompts[1],
        )
        self.assertIn(
            "TEST-FACT-ALPHA is supported [1].",
            answer,
        )
        self.assertIn(
            "[1] Primary Evidence",
            answer,
        )
        self.assertIn(
            "[2] Secondary Evidence",
            answer,
        )

    async def test_unsupported_citation_twice_fails_closed(self):
        from app.agent_output_validator import (
            AgentOutputValidationError,
        )

        agent = ScriptedSynthesisAgent([
            "Unsupported claim [99].",
            "Still unsupported [99].",
        ])

        with self.assertRaisesRegex(
            AgentOutputValidationError,
            "after one correction attempt",
        ):
            await synthesize_answer(
                "Answer only from the evidence.",
                web_search_evidence(),
                agent=agent,
            )

        self.assertEqual(len(agent.prompts), 2)

    async def test_model_authored_source_inventory_is_replaced(self):
        agent = ScriptedSynthesisAgent([
            (
                "TEST-FACT-ALPHA is supported [1].\n\n"
                "Sources:\n"
                "[1] INVENTED SOURCE"
            ),
            "TEST-FACT-ALPHA is supported [1].",
        ])

        answer = await synthesize_answer(
            "What fact is supported?",
            web_search_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)
        self.assertEqual(
            answer.count("Sources:"),
            1,
        )
        self.assertNotIn(
            "INVENTED SOURCE",
            answer,
        )
        self.assertIn(
            "[1] Primary Evidence",
            answer,
        )
        self.assertIn(
            "[2] Secondary Evidence",
            answer,
        )


# ------------------------------------------------------------------
# C3: Existing ToolAgent deep-research trajectory
# ------------------------------------------------------------------


class DeepResearchTrajectoryTests(unittest.TestCase):
    @patch("app.tool_agent.extract_web")
    @patch("app.tool_agent.search_web")
    def test_search_then_extract_passes_exact_trajectory(
        self,
        mock_search,
        mock_extract,
    ):
        mock_search.return_value = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "deterministic research",
            "results": [
                {
                    "title": "Primary Evidence",
                    "url": "https://example.com/primary",
                    "content": "Search snippet.",
                },
            ],
        }

        mock_extract.return_value = {
            "source": "Tavily web extract",
            "retrieval_type": "web_extract",
            "query": "deterministic research",
            "results": [
                {
                    "url": "https://example.com/primary",
                    "content": (
                        "Detailed extracted evidence "
                        "supports TEST-FACT-ALPHA."
                    ),
                },
            ],
            "failed_results": [],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_web_search",
                {
                    "query": "deterministic research",
                },
            ),
            tool_response(
                "get_web_extract",
                {
                    "urls": [
                        "https://example.com/primary",
                    ],
                    "query": "deterministic research",
                },
            ),
            text_response("Research complete."),
            text_response(
                "Detailed evidence supports "
                "TEST-FACT-ALPHA [1]."
            ),
        ])

        result = ToolAgent(
            transport=transport
        ).answer(
            "Research the deterministic topic in more detail."
        )

        response = {
            "status": "ok",
            "grounded": result.grounded,
            "retrieval_type": result.retrieval_type,
            "tools_used": list(result.tools_used),
            "answer": result.answer,
        }

        case = benchmark_case(
            case_id="deep-research-001",
            expectation={
                "status": "ok",
                "grounded": True,
                "tools_used_exact": [
                    "get_web_search",
                    "get_web_extract",
                ],
            },
            question=(
                "Research the deterministic topic "
                "in more detail."
            ),
        )

        evaluated = evaluate_response(
            case,
            response,
            latency_seconds=1.0,
        )

        self.assertTrue(evaluated.passed)
        self.assertEqual(
            result.tools_used,
            (
                "get_web_search",
                "get_web_extract",
            ),
        )

    @patch("app.tool_agent.extract_web")
    @patch("app.tool_agent.search_web")
    def test_extract_cannot_escape_prior_search_inventory(
        self,
        mock_search,
        mock_extract,
    ):
        mock_search.return_value = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "deterministic research",
            "results": [
                {
                    "title": "Authorized Evidence",
                    "url": "https://example.com/authorized",
                    "content": "Authorized snippet.",
                },
            ],
        }

        transport = ScriptedTransport([
            tool_response(
                "get_web_search",
                {
                    "query": "deterministic research",
                },
            ),
            tool_response(
                "get_web_extract",
                {
                    "urls": [
                        "https://evil.example/unapproved",
                    ],
                    "query": "deterministic research",
                },
            ),
        ])

        with self.assertRaisesRegex(
            ToolAgentRoutingError,
            "not returned by the prior web search",
        ):
            ToolAgent(
                transport=transport
            ).answer(
                "Research the deterministic topic "
                "in more detail."
            )

        mock_extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
