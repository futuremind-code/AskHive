import unittest

from app.agent_synthesis import (
    SYNTHESIS_INSTRUCTIONS,
    synthesize_answer,
)


class FakeResult:
    def __init__(self, output):
        self.output = output


class FakeAgent:
    def __init__(
        self,
        output="SYNTHESIZED ANSWER [1]",
        outputs=None,
    ):
        self.output = output
        self.outputs = list(outputs or [])
        self.prompts = []

    async def run(self, prompt):
        self.prompts.append(prompt)

        if self.outputs:
            output = self.outputs.pop(0)
        else:
            output = self.output

        return FakeResult(output)


def web_evidence():
    return {
        "source": "Tavily web search",
        "retrieval_type": "web_search",
        "query": "airy cannabis cultivars",
        "results": [
            {
                "title": "Evidence One",
                "url": "https://example.com/one",
                "content": (
                    "TEST-CULTIVAR-ALPHA has naturally "
                    "loose, airy flowers."
                ),
            },
            {
                "title": "Evidence Two",
                "url": "https://example.com/two",
                "content": (
                    "TEST-CULTIVAR-BETA has an open "
                    "flower structure."
                ),
            },
        ],
    }


class AgentSynthesisValidationTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_empty_message_is_rejected(self):
        agent = FakeAgent()

        with self.assertRaisesRegex(
            ValueError,
            "Message cannot be empty",
        ):
            await synthesize_answer(
                "   ",
                web_evidence(),
                agent=agent,
            )

        self.assertEqual(agent.prompts, [])

    async def test_non_dictionary_evidence_is_rejected(self):
        agent = FakeAgent()

        with self.assertRaisesRegex(
            TypeError,
            "Evidence must be a dictionary",
        ):
            await synthesize_answer(
                "Give me a list.",
                [],
                agent=agent,
            )

        self.assertEqual(agent.prompts, [])

    async def test_empty_web_results_are_rejected(self):
        agent = FakeAgent()

        evidence = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest example",
            "results": [],
        }

        with self.assertRaisesRegex(
            ValueError,
            "non-empty web evidence",
        ):
            await synthesize_answer(
                "What is the latest example?",
                evidence,
                agent=agent,
            )

        self.assertEqual(agent.prompts, [])

    async def test_missing_web_results_are_rejected(self):
        agent = FakeAgent()

        evidence = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "latest example",
        }

        with self.assertRaisesRegex(
            ValueError,
            "non-empty web evidence",
        ):
            await synthesize_answer(
                "What is the latest example?",
                evidence,
                agent=agent,
            )

        self.assertEqual(agent.prompts, [])

    async def test_empty_synthesis_output_is_rejected(self):
        agent = FakeAgent(output="   ")

        with self.assertRaisesRegex(
            ValueError,
            "empty answer",
        ):
            await synthesize_answer(
                "Give me a list.",
                web_evidence(),
                agent=agent,
            )


class AgentSynthesisEvidenceTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_exact_user_request_is_sent_to_agent(self):
        agent = FakeAgent()
        question = (
            "Give me a list of cultivars known for airy buds."
        )

        await synthesize_answer(
            question,
            web_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 1)
        self.assertIn(
            f"USER REQUEST:\n{question}",
            agent.prompts[0],
        )

    async def test_supplied_evidence_is_sent_to_agent(self):
        agent = FakeAgent()

        await synthesize_answer(
            "Give me a list.",
            web_evidence(),
            agent=agent,
        )

        prompt = agent.prompts[0]

        self.assertIn("WEB SEARCH EVIDENCE:", prompt)
        self.assertIn("TEST-CULTIVAR-ALPHA", prompt)
        self.assertIn("TEST-CULTIVAR-BETA", prompt)
        self.assertNotIn(
            "https://example.com/one",
            prompt,
        )
        self.assertNotIn(
            "https://example.com/two",
            prompt,
        )

    async def test_agent_output_is_returned(self):
        agent = FakeAgent(
            output=(
                "1. TEST-CULTIVAR-ALPHA [1]\n"
                "2. TEST-CULTIVAR-BETA [2]"
            )
        )

        answer = await synthesize_answer(
            "Give me a list.",
            web_evidence(),
            agent=agent,
        )

        self.assertIn(
            "1. TEST-CULTIVAR-ALPHA [1]",
            answer,
        )
        self.assertIn(
            "2. TEST-CULTIVAR-BETA [2]",
            answer,
        )
        self.assertIn("Sources:", answer)
        self.assertIn("[1] Evidence One", answer)
        self.assertIn("[2] Evidence Two", answer)

    async def test_output_is_trimmed(self):
        agent = FakeAgent(
            output="  Evidence-backed answer [1].  "
        )

        answer = await synthesize_answer(
            "Answer this.",
            web_evidence(),
            agent=agent,
        )

        self.assertTrue(
            answer.startswith(
                "Evidence-backed answer [1].\n\nSources:\n"
            )
        )
        self.assertNotIn(
            "  Evidence-backed answer",
            answer,
        )


class AgentSynthesisContractTests(unittest.TestCase):
    def test_contract_forbids_false_web_access_claim(self):
        lowered = SYNTHESIS_INSTRUCTIONS.lower()

        self.assertIn(
            "never claim that you cannot access the internet",
            lowered,
        )
        self.assertIn(
            "web-search evidence was supplied",
            lowered,
        )

    def test_contract_requires_requested_list(self):
        lowered = SYNTHESIS_INSTRUCTIONS.lower()

        self.assertIn(
            "if the user requests a list",
            lowered,
        )
        self.assertIn(
            "provide the requested list",
            lowered,
        )

    def test_contract_forbids_model_memory_substitution(self):
        lowered = SYNTHESIS_INSTRUCTIONS.lower()

        self.assertIn(
            "do not silently replace missing evidence "
            "with model memory",
            lowered,
        )

    def test_contract_forbids_unsupported_facts(self):
        lowered = SYNTHESIS_INSTRUCTIONS.lower()

        self.assertIn(
            "do not invent facts that are absent "
            "from the supplied evidence",
            lowered,
        )


if __name__ == "__main__":
    unittest.main()


class AgentSynthesisOutputValidationTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_false_internet_denial_is_corrected_once(self):
        agent = FakeAgent(
            outputs=[
                "I cannot access the internet right now.",
                (
                    "1. TEST-CULTIVAR-ALPHA [1]\n"
                    "2. TEST-CULTIVAR-BETA [2]"
                ),
            ]
        )

        answer = await synthesize_answer(
            "Give me a list of cultivars known for airy buds.",
            web_evidence(),
            agent=agent,
        )

        self.assertIn(
            "1. TEST-CULTIVAR-ALPHA [1]",
            answer,
        )
        self.assertIn(
            "2. TEST-CULTIVAR-BETA [2]",
            answer,
        )
        self.assertIn("Sources:", answer)

        self.assertEqual(len(agent.prompts), 2)
        self.assertIn(
            "CORRECTION REQUIRED:",
            agent.prompts[1],
        )
        self.assertIn(
            "web evidence was retrieved successfully",
            agent.prompts[1],
        )

    async def test_second_invalid_answer_is_rejected(self):
        from app.agent_output_validator import (
            AgentOutputValidationError,
        )

        agent = FakeAgent(
            outputs=[
                "I cannot access the internet right now.",
                "I still can't search the web.",
            ]
        )

        with self.assertRaisesRegex(
            AgentOutputValidationError,
            "after one correction attempt",
        ):
            await synthesize_answer(
                "Give me the latest information.",
                web_evidence(),
                agent=agent,
            )

        self.assertEqual(len(agent.prompts), 2)

    async def test_valid_first_answer_is_not_retried(self):
        agent = FakeAgent(
            output="Evidence-backed answer [1]."
        )

        answer = await synthesize_answer(
            "Answer this.",
            web_evidence(),
            agent=agent,
        )

        self.assertTrue(
            answer.startswith(
                "Evidence-backed answer [1].\n\nSources:\n"
            )
        )
        self.assertIn(
            "[1] Evidence One",
            answer,
        )
        self.assertEqual(len(agent.prompts), 1)


class AgentSynthesisEvidenceFidelityTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_missing_citation_is_corrected_once(self):
        agent = FakeAgent(
            outputs=[
                "TEST-CULTIVAR-ALPHA is supported.",
                "TEST-CULTIVAR-ALPHA is supported [1].",
            ]
        )

        answer = await synthesize_answer(
            "Give me the supported cultivar.",
            web_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)
        self.assertIn(
            "CORRECTION REQUIRED:",
            agent.prompts[1],
        )
        self.assertIn(
            "every factual bullet, numbered item, paragraph, "
            "summary, and conclusion line must include",
            agent.prompts[1],
        )

        self.assertIn(
            "TEST-CULTIVAR-ALPHA is supported [1].",
            answer,
        )
        self.assertIn("Sources:", answer)
        self.assertIn(
            "[1] Evidence One",
            answer,
        )
        self.assertIn(
            "[2] Evidence Two",
            answer,
        )

    async def test_invalid_citation_twice_fails_closed(self):
        from app.agent_output_validator import (
            AgentOutputValidationError,
        )

        agent = FakeAgent(
            outputs=[
                "Unsupported source reference [99].",
                "Still using unsupported source [99].",
            ]
        )

        with self.assertRaisesRegex(
            AgentOutputValidationError,
            "after one correction attempt",
        ):
            await synthesize_answer(
                "Answer from the evidence.",
                web_evidence(),
                agent=agent,
            )

        self.assertEqual(len(agent.prompts), 2)

    async def test_numbered_evidence_reaches_agent(self):
        agent = FakeAgent(
            output="Supported by the first source [1]."
        )

        await synthesize_answer(
            "Answer this.",
            web_evidence(),
            agent=agent,
        )

        prompt = agent.prompts[0]

        self.assertIn(
            "WEB SEARCH EVIDENCE:",
            prompt,
        )
        self.assertIn(
            "WEB SOURCE [1]",
            prompt,
        )
        self.assertIn(
            "WEB SOURCE [2]",
            prompt,
        )
        self.assertIn(
            "title: Evidence One",
            prompt,
        )
        self.assertNotIn(
            '"retrieval_type": "web_search"',
            prompt,
        )

    async def test_model_authored_sources_block_is_retried(self):
        agent = FakeAgent(
            outputs=[
                (
                    "Supported fact [1].\n\n"
                    "Sources:\n"
                    "[1] Invented presentation"
                ),
                "Supported fact [1].",
            ]
        )

        answer = await synthesize_answer(
            "Answer this.",
            web_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)
        self.assertEqual(
            answer.count("Sources:"),
            1,
        )
        self.assertIn(
            "[1] Evidence One",
            answer,
        )


class AgentSynthesisPerLineCoverageTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_uncited_line_triggers_single_correction(self):
        agent = FakeAgent(
            outputs=[
                (
                    "Developments:\n"
                    "- Alpha launched a program [1].\n"
                    "- Beta announced an instrument."
                ),
                (
                    "Developments:\n"
                    "- Alpha launched a program [1].\n"
                    "- Beta announced an instrument [2]."
                ),
            ]
        )

        answer = await synthesize_answer(
            "What are the developments?",
            web_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)
        self.assertIn(
            "CORRECTION REQUIRED:",
            agent.prompts[1],
        )
        self.assertIn(
            "- Alpha launched a program [1].",
            answer,
        )
        self.assertIn(
            "- Beta announced an instrument [2].",
            answer,
        )
        self.assertEqual(
            answer.count("Sources:"),
            1,
        )

    async def test_uncited_line_twice_is_repaired_deterministically(self):
        agent = FakeAgent(
            outputs=[
                (
                    "Developments:\n"
                    "- Alpha launched a program [1].\n"
                    "- Beta announced an instrument."
                ),
                (
                    "Developments:\n"
                    "- Alpha launched a program [1].\n"
                    "- Beta still has no citation."
                ),
            ]
        )

        answer = await synthesize_answer(
            "What are the developments?",
            web_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)

        self.assertIn(
            "- Alpha launched a program [1].",
            answer,
        )
        self.assertNotIn(
            "- Beta still has no citation.",
            answer,
        )

        self.assertEqual(
            answer.count("Sources:"),
            1,
        )


class AgentSynthesisConclusionCoverageTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_uncited_conclusion_is_removed_on_correction(self):
        agent = FakeAgent(
            outputs=[
                (
                    "Developments:\n"
                    "1. Alpha launched a program [1].\n"
                    "2. Beta announced an instrument [2].\n"
                    "These developments show rapid progress."
                ),
                (
                    "Developments:\n"
                    "1. Alpha launched a program [1].\n"
                    "2. Beta announced an instrument [2]."
                ),
            ]
        )

        answer = await synthesize_answer(
            "What are the latest developments?",
            web_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)

        self.assertNotIn(
            "These developments show rapid progress.",
            answer,
        )

        self.assertIn(
            "Alpha launched a program [1].",
            answer,
        )
        self.assertIn(
            "Beta announced an instrument [2].",
            answer,
        )

        self.assertIn(
            "remove that line entirely",
            agent.prompts[1],
        )


class AgentSynthesisDeterministicRepairTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_second_uncited_conclusion_is_removed(self):
        agent = FakeAgent(
            outputs=[
                (
                    "Developments:\n"
                    "1. Alpha launched a program [1].\n"
                    "Uncited first conclusion."
                ),
                (
                    "Developments:\n"
                    "1. Alpha launched a program [1].\n"
                    "2. Beta announced an instrument [2].\n"
                    "Uncited corrected conclusion."
                ),
            ]
        )

        answer = await synthesize_answer(
            "What are the developments?",
            web_evidence(),
            agent=agent,
        )

        self.assertEqual(len(agent.prompts), 2)

        self.assertNotIn(
            "Uncited corrected conclusion.",
            answer,
        )
        self.assertIn(
            "1. Alpha launched a program [1].",
            answer,
        )
        self.assertIn(
            "2. Beta announced an instrument [2].",
            answer,
        )
        self.assertEqual(
            answer.count("Sources:"),
            1,
        )

    async def test_invalid_source_index_still_fails_closed(self):
        from app.agent_output_validator import (
            AgentOutputValidationError,
        )

        agent = FakeAgent(
            outputs=[
                "Unsupported claim [99].",
                "Still unsupported [99].",
            ]
        )

        with self.assertRaisesRegex(
            AgentOutputValidationError,
            "after one correction attempt",
        ):
            await synthesize_answer(
                "What are the developments?",
                web_evidence(),
                agent=agent,
            )

    async def test_model_sources_block_still_fails_if_repeated(self):
        from app.agent_output_validator import (
            AgentOutputValidationError,
        )

        bad = (
            "Supported statement [1].\n\n"
            "Sources:\n"
            "[1] Model-created source"
        )

        agent = FakeAgent(
            outputs=[
                bad,
                bad,
            ]
        )

        with self.assertRaisesRegex(
            AgentOutputValidationError,
            "after one correction attempt",
        ):
            await synthesize_answer(
                "What are the developments?",
                web_evidence(),
                agent=agent,
            )
