import unittest
from datetime import datetime, timezone

from app.agent_graph import Route, route_question


class AgentGraphRoutingTests(unittest.TestCase):
    def test_latest_ai_news_forces_web_search(self):
        result = route_question(
            "What's the latest news about artificial intelligence?"
        )
        self.assertEqual(result.route, Route.WEB_SEARCH)

    def test_airy_cultivar_list_forces_web_search(self):
        result = route_question(
            "Give me a list of cannabis cultivars known for airy buds."
        )
        self.assertEqual(result.route, Route.WEB_SEARCH)

    def test_explicit_web_search_forces_web(self):
        result = route_question(
            "Search the internet for Ollama VRAM requirements."
        )
        self.assertEqual(result.route, Route.WEB_SEARCH)

    def test_current_hive_block_producer_routes_to_hive(self):
        result = route_question(
            "Who is producing the current Hive block?"
        )

        self.assertEqual(
            result.route,
            Route.HIVE,
        )

    def test_hive_block_producer_routes_to_hive(self):
        result = route_question(
            "Who produces a Hive block?"
        )

        self.assertEqual(
            result.route,
            Route.HIVE,
        )

    def test_unrelated_current_block_question_still_routes_web(self):
        result = route_question(
            "What is the current Bitcoin block?"
        )

        self.assertEqual(
            result.route,
            Route.WEB_SEARCH,
        )

    def test_hive_account_request_routes_to_hive(self):
        result = route_question(
            "What comments has @futuremind made recently?"
        )
        self.assertEqual(result.route, Route.HIVE)

    def test_hive_post_request_routes_to_hive(self):
        result = route_question(
            "Tell me about recent Hive posts."
        )
        self.assertEqual(result.route, Route.HIVE)

    def test_normal_conversation_does_not_force_retrieval(self):
        result = route_question("Tell me a joke.")
        self.assertEqual(result.route, Route.CONVERSATION)

    def test_temporal_casual_conversation_does_not_force_web(self):
        result = route_question(
            "How are you doing today?"
        )

        self.assertEqual(
            result.route,
            Route.CONVERSATION,
        )

    def test_today_news_still_forces_web_search(self):
        result = route_question(
            "What happened in AI news today?"
        )

        self.assertEqual(
            result.route,
            Route.WEB_SEARCH,
        )

    def test_explicit_today_web_search_still_forces_web(self):
        result = route_question(
            "Search the web for what happened in technology today."
        )

        self.assertEqual(
            result.route,
            Route.WEB_SEARCH,
        )

    def test_current_opinion_stays_conversational(self):
        result = route_question(
            "What is your current opinion of your mothership design?"
        )

        self.assertEqual(
            result.route,
            Route.CONVERSATION,
        )

    def test_current_preference_stays_conversational(self):
        result = route_question(
            "What is your current favorite part of this design?"
        )

        self.assertEqual(
            result.route,
            Route.CONVERSATION,
        )

    def test_metaphorical_research_stays_conversational(self):
        result = route_question(
            "You've done your research on me by now. "
            "What kind of builder do I seem to be?"
        )

        self.assertEqual(
            result.route,
            Route.CONVERSATION,
        )

    def test_session_research_wording_stays_conversational(self):
        result = route_question(
            "Based on what you've researched about me here, "
            "what do I seem to value?"
        )

        self.assertEqual(
            result.route,
            Route.CONVERSATION,
        )

    def test_explicit_research_request_still_routes_web(self):
        result = route_question(
            "Research the latest Ollama release."
        )

        self.assertEqual(
            result.route,
            Route.WEB_SEARCH,
        )

    def test_current_external_fact_still_routes_web(self):
        result = route_question(
            "What is the current Bitcoin block?"
        )

        self.assertEqual(
            result.route,
            Route.WEB_SEARCH,
        )

    def test_empty_message_is_rejected(self):
        with self.assertRaises(ValueError):
            route_question("   ")


if __name__ == "__main__":
    unittest.main()


class AgentGraphTraversalTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, message):
        from app.agent_graph import GraphState, build_routing_graph

        def fake_web_search(query, *, max_results=5):
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [
                    {
                        "title": "Test evidence",
                        "url": "https://example.com/test",
                        "content": "Offline test evidence.",
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    }
                ],
            }

        async def fake_synthesizer(message, evidence):
            return "OFFLINE SYNTHESIS"

        graph = build_routing_graph(
            web_search=fake_web_search,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        result = await graph.run(
            inputs=message,
            state=state,
        )

        return state, result

    async def test_current_information_must_traverse_web_retrieval(self):
        state, _ = await self._run(
            "What's the latest news about artificial intelligence?"
        )

        self.assertEqual(state.route, Route.WEB_SEARCH)
        self.assertEqual(
            state.path,
            ["classify", "web_retrieval", "research_depth", "evidence_gate", "synthesis_ready"],
        )
        self.assertTrue(state.evidence_ready)
        self.assertNotIn("conversation", state.path)

    async def test_hive_request_must_traverse_hive_retrieval(self):
        state, _ = await self._run(
            "What comments has @futuremind made recently?"
        )

        self.assertEqual(state.route, Route.HIVE)
        self.assertEqual(
            state.path,
            ["classify", "hive_retrieval"],
        )
        self.assertTrue(state.evidence_ready)
        self.assertNotIn("web_retrieval", state.path)

    async def test_conversation_does_not_fake_evidence(self):
        state, _ = await self._run(
            "Tell me a joke."
        )

        self.assertEqual(state.route, Route.CONVERSATION)
        self.assertEqual(
            state.path,
            ["classify", "conversation"],
        )
        self.assertFalse(state.evidence_ready)
        self.assertNotIn("web_retrieval", state.path)
        self.assertNotIn("hive_retrieval", state.path)


class AgentGraphWebRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_airy_cultivar_request_must_retrieve_web_evidence(self):
        from app.agent_graph import GraphState, build_routing_graph

        calls = []

        def fake_web_search(query, *, max_results=5):
            calls.append(
                {
                    "query": query,
                    "max_results": max_results,
                }
            )
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [
                    {
                        "title": "Cultivar evidence",
                        "url": "https://example.com/cultivars",
                        "content": (
                            "Example evidence about naturally "
                            "airy flower structure."
                        ),
                    }
                ],
            }

        async def fake_synthesizer(message, evidence):
            return "AIRY CULTIVAR SYNTHESIS"

        graph = build_routing_graph(
            web_search=fake_web_search,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        await graph.run(
            inputs=(
                "Give me a list of cannabis cultivars "
                "known for airy buds."
            ),
            state=state,
        )

        self.assertEqual(state.route, Route.WEB_SEARCH)
        self.assertEqual(
            state.path,
            ["classify", "web_retrieval", "research_depth", "evidence_gate", "synthesis_ready"],
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0]["query"],
            (
                "Give me a list of cannabis cultivars "
                "known for airy buds."
            ),
        )
        self.assertEqual(calls[0]["max_results"], 10)

        self.assertTrue(state.evidence_ready)
        self.assertIsNotNone(state.evidence)
        self.assertEqual(
            state.evidence["retrieval_type"],
            "web_search",
        )
        self.assertEqual(
            len(state.evidence["results"]),
            1,
        )


class AgentGraphEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_web_results_are_not_marked_as_ready(self):
        from app.agent_graph import GraphState, build_routing_graph

        def empty_web_search(query, *, max_results=5):
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [],
            }

        graph = build_routing_graph(
            web_search=empty_web_search,
        )
        state = GraphState()

        await graph.run(
            inputs="What's the latest news about artificial intelligence?",
            state=state,
        )

        self.assertEqual(state.route, Route.WEB_SEARCH)
        self.assertEqual(
            state.path,
            [
                "classify",
                "web_retrieval",
                "research_depth",
                "evidence_gate",
                "no_evidence",
            ],
        )
        self.assertIsNotNone(state.evidence)
        self.assertEqual(state.evidence["results"], [])
        self.assertFalse(state.evidence_ready)
        self.assertNotIn("synthesis_ready", state.path)


if __name__ == "__main__":
    unittest.main()


class AgentGraphSynthesisTests(unittest.IsolatedAsyncioTestCase):
    async def test_synthesis_receives_exact_web_evidence(self):
        from app.agent_graph import GraphState, build_routing_graph

        captured = {}

        expected_evidence = {
            "source": "Tavily web search",
            "retrieval_type": "web_search",
            "query": "airy cultivar evidence",
            "results": [
                {
                    "title": "Evidence source",
                    "url": "https://example.com/evidence",
                    "content": "TEST-CULTIVAR-ALPHA has airy flowers.",
                }
            ],
        }

        def fake_web_search(query, *, max_results=5):
            return expected_evidence

        async def fake_synthesizer(message, evidence):
            captured["message"] = message
            captured["evidence"] = evidence
            return "TEST-CULTIVAR-ALPHA"

        graph = build_routing_graph(
            web_search=fake_web_search,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        question = (
            "Give me a list of cannabis cultivars "
            "known for airy buds."
        )

        await graph.run(
            inputs=question,
            state=state,
        )

        self.assertEqual(
            state.path,
            [
                "classify",
                "web_retrieval",
                "research_depth",
                "evidence_gate",
                "synthesis_ready",
            ],
        )
        self.assertEqual(captured["message"], question)
        self.assertIsNot(
            captured["evidence"],
            expected_evidence,
        )
        self.assertEqual(
            captured["evidence"]["results"],
            expected_evidence["results"],
        )
        self.assertTrue(
            captured["evidence"]["source_quality_applied"]
        )
        self.assertEqual(
            captured["evidence"]["source_count_before_quality"],
            1,
        )
        self.assertEqual(
            captured["evidence"]["source_count_after_quality"],
            1,
        )
        self.assertEqual(
            state.answer,
            "TEST-CULTIVAR-ALPHA",
        )

    async def test_empty_evidence_never_calls_synthesizer(self):
        from app.agent_graph import GraphState, build_routing_graph

        synthesis_called = False

        def empty_web_search(query, *, max_results=5):
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [],
            }

        async def forbidden_synthesizer(message, evidence):
            nonlocal synthesis_called
            synthesis_called = True
            return "SHOULD NOT RUN"

        graph = build_routing_graph(
            web_search=empty_web_search,
            synthesizer=forbidden_synthesizer,
        )
        state = GraphState()

        await graph.run(
            inputs="What's the latest AI news?",
            state=state,
        )

        self.assertFalse(synthesis_called)
        self.assertIsNone(state.answer)
        self.assertEqual(
            state.path,
            [
                "classify",
                "web_retrieval",
                "research_depth",
                "evidence_gate",
                "no_evidence",
            ],
        )


class AgentGraphHiveProtocolPrecedenceTests(unittest.TestCase):
    def test_current_hive_witnesses_do_not_route_to_web(self):
        result = route_question(
            "Who are the current witnesses?"
        )

        self.assertEqual(
            result.route,
            Route.HIVE,
        )

    def test_current_hive_witness_voting_does_not_route_to_web(self):
        result = route_question(
            "Explain the current Hive witness voting system."
        )

        self.assertEqual(
            result.route,
            Route.HIVE,
        )

class AgentGraphSourceQualityTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_blocked_social_source_never_reaches_synthesis(self):
        from app.agent_graph import GraphState, build_routing_graph

        captured = {}

        def fake_web_search(query, *, max_results=5):
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [
                    {
                        "title": "Social post",
                        "url": "https://facebook.com/example",
                        "content": "Weak social evidence.",
                        "score": 0.99,
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    },
                    {
                        "title": "NASA release",
                        "url": "https://nasa.gov/example",
                        "content": "Primary NASA evidence.",
                        "score": 0.70,
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    },
                ],
            }

        async def fake_synthesizer(message, evidence):
            captured["evidence"] = evidence
            return "NASA evidence [1]."

        graph = build_routing_graph(
            web_search=fake_web_search,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        await graph.run(
            inputs="What's the latest space news?",
            state=state,
        )

        results = captured["evidence"]["results"]

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["title"],
            "NASA release",
        )
        self.assertNotIn(
            "facebook.com",
            results[0]["url"],
        )

        self.assertEqual(
            state.path,
            [
                "classify",
                "web_retrieval",
                "research_depth",
                "evidence_gate",
                "synthesis_ready",
            ],
        )

    async def test_quality_ranking_reorders_before_synthesis(self):
        from app.agent_graph import GraphState, build_routing_graph

        captured = {}

        def fake_web_search(query, *, max_results=5):
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [
                    {
                        "title": "Wikipedia",
                        "url": "https://en.wikipedia.org/wiki/Space",
                        "content": "General evidence.",
                        "score": 0.95,
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    },
                    {
                        "title": "NASA",
                        "url": "https://nasa.gov/news",
                        "content": "Primary evidence.",
                        "score": 0.60,
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    },
                    {
                        "title": "Britannica",
                        "url": "https://britannica.com/space",
                        "content": "Institutional evidence.",
                        "score": 0.80,
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    },
                ],
            }

        async def fake_synthesizer(message, evidence):
            captured["evidence"] = evidence
            return "Grounded answer [1]."

        graph = build_routing_graph(
            web_search=fake_web_search,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        await graph.run(
            inputs="What's the latest space news?",
            state=state,
        )

        titles = [
            item["title"]
            for item in captured["evidence"]["results"]
        ]

        self.assertEqual(
            titles,
            [
                "NASA",
                "Britannica",
                "Wikipedia",
            ],
        )


class DeepWebResearchDetectionTests(unittest.TestCase):
    def test_explicit_research_requires_extraction(self):
        from app.agent_graph import requires_deep_web_research

        self.assertTrue(
            requires_deep_web_research(
                "Research the latest Ollama release and explain "
                "the two most important changes using the release "
                "information itself rather than roundup articles."
            )
        )

    def test_detailed_research_requires_extraction(self):
        from app.agent_graph import requires_deep_web_research

        self.assertTrue(
            requires_deep_web_research(
                "Research the latest AI developments in detail."
            )
        )

    def test_source_comparison_requires_extraction(self):
        from app.agent_graph import requires_deep_web_research

        self.assertTrue(
            requires_deep_web_research(
                "Compare the official release notes with two "
                "other sources and explain the differences."
            )
        )

    def test_ordinary_latest_lookup_does_not_require_extraction(self):
        from app.agent_graph import requires_deep_web_research

        self.assertFalse(
            requires_deep_web_research(
                "What is the latest Ollama release?"
            )
        )

    def test_ordinary_news_lookup_does_not_require_extraction(self):
        from app.agent_graph import requires_deep_web_research

        self.assertFalse(
            requires_deep_web_research(
                "What is the latest AI news?"
            )
        )

    def test_metaphorical_research_is_not_deep_web_research(self):
        from app.agent_graph import requires_deep_web_research

        self.assertFalse(
            requires_deep_web_research(
                "You've done your research on me by now. "
                "What kind of builder do I seem to be?"
            )
        )

    def test_non_string_is_not_deep_research(self):
        from app.agent_graph import requires_deep_web_research

        self.assertFalse(
            requires_deep_web_research(None)
        )

    def test_empty_message_is_not_deep_research(self):
        from app.agent_graph import requires_deep_web_research

        self.assertFalse(
            requires_deep_web_research("   ")
        )


class DeepWebResearchTraversalTests(unittest.IsolatedAsyncioTestCase):
    async def test_deep_research_searches_then_extracts_returned_urls(self):
        from app.agent_graph import GraphState, build_routing_graph

        calls = []

        def fake_web_search(query, *, max_results=5):
            calls.append(("search", query))
            fresh_date = datetime.now(
                timezone.utc
            ).strftime(
                "%a, %d %b %Y %H:%M:%S GMT"
            )

            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [
                    {
                        "title": "Official release",
                        "url": "https://example.com/release",
                        "content": "Search snippet.",
                        "published_date": fresh_date,
                    },
                    {
                        "title": "Secondary source",
                        "url": "https://example.org/report",
                        "content": "Second snippet.",
                        "published_date": fresh_date,
                    },
                ],
            }

        def fake_web_extract(urls, *, query):
            calls.append(
                ("extract", tuple(urls), query)
            )

            return {
                "source": "Tavily web extract",
                "retrieval_type": "web_extract",
                "query": query,
                "results": [
                    {
                        "url": "https://example.com/release",
                        "content": "Detailed release evidence.",
                    },
                    {
                        "url": "https://example.org/report",
                        "content": "Detailed secondary evidence.",
                    },
                ],
                "failed_results": [],
            }

        async def fake_synthesizer(message, evidence):
            return "DEEP RESEARCH SYNTHESIS"

        graph = build_routing_graph(
            web_search=fake_web_search,
            web_extract=fake_web_extract,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        await graph.run(
            inputs=(
                "Research the latest Ollama release in detail "
                "using the release information itself."
            ),
            state=state,
        )

        self.assertEqual(
            calls[0][0],
            "search",
        )
        self.assertEqual(
            calls[1],
            (
                "extract",
                (
                    "https://example.com/release",
                    "https://example.org/report",
                ),
                "site:github.com/ollama/ollama/releases Ollama release notes",
            ),
        )

        self.assertEqual(
            state.path,
            [
                "classify",
                "web_retrieval",
                "research_depth",
                "web_extract",
                "evidence_gate",
                "synthesis_ready",
            ],
        )

        self.assertEqual(
            state.tools_used,
            [
                "get_web_search",
                "get_web_extract",
            ],
        )

    async def test_ordinary_lookup_remains_search_only(self):
        from app.agent_graph import GraphState, build_routing_graph

        extract_calls = []

        def fake_web_search(query, *, max_results=5):
            fresh_date = datetime.now(
                timezone.utc
            ).strftime(
                "%a, %d %b %Y %H:%M:%S GMT"
            )

            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [
                    {
                        "title": "Release result",
                        "url": "https://example.com/release",
                        "content": "Enough search evidence.",
                        "published_date": fresh_date,
                    }
                ],
            }

        def fake_web_extract(urls, *, query):
            extract_calls.append((urls, query))
            raise AssertionError(
                "Ordinary lookup must not extract."
            )

        async def fake_synthesizer(message, evidence):
            return "ORDINARY LOOKUP SYNTHESIS"

        graph = build_routing_graph(
            web_search=fake_web_search,
            web_extract=fake_web_extract,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        await graph.run(
            inputs="What is the latest Ollama release?",
            state=state,
        )

        self.assertEqual(extract_calls, [])
        self.assertEqual(
            state.tools_used,
            ["get_web_search"],
        )


class WebSearchQueryBuilderTests(unittest.TestCase):
    def test_deep_release_research_builds_focused_query(self):
        from app.agent_graph import build_web_search_query

        self.assertEqual(
            build_web_search_query(
                "Research the latest Ollama release and explain "
                "the two most important changes using the release "
                "information itself rather than roundup articles."
            ),
            "site:github.com/ollama/ollama/releases Ollama release notes",
        )

    def test_detailed_release_research_builds_focused_query(self):
        from app.agent_graph import build_web_search_query

        self.assertEqual(
            build_web_search_query(
                "Research the latest Ollama release in detail."
            ),
            "site:github.com/ollama/ollama/releases Ollama release notes",
        )

    def test_ordinary_lookup_is_preserved(self):
        from app.agent_graph import build_web_search_query

        question = "What is the latest Ollama release?"

        self.assertEqual(
            build_web_search_query(question),
            question,
        )

    def test_news_lookup_is_preserved(self):
        from app.agent_graph import build_web_search_query

        question = (
            "What's the latest news about artificial intelligence?"
        )

        self.assertEqual(
            build_web_search_query(question),
            question,
        )

    def test_non_string_returns_empty_query(self):
        from app.agent_graph import build_web_search_query

        self.assertEqual(
            build_web_search_query(None),
            "",
        )

    def test_empty_query_remains_empty(self):
        from app.agent_graph import build_web_search_query

        self.assertEqual(
            build_web_search_query("   "),
            "",
        )


class FocusedDeepResearchQueryTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_focused_query_is_used_only_for_retrieval(self):
        from datetime import datetime, timezone
        from app.agent_graph import GraphState, build_routing_graph

        captured = {}
        original = (
            "Research the latest Ollama release and explain "
            "the two most important changes using the release "
            "information itself rather than roundup articles."
        )
        focused = "site:github.com/ollama/ollama/releases Ollama release notes"

        fresh_date = datetime.now(
            timezone.utc
        ).strftime(
            "%a, %d %b %Y %H:%M:%S GMT"
        )

        def fake_web_search(query, *, max_results=5):
            captured["search_query"] = query

            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [
                    {
                        "title": "Official Ollama release",
                        "url": "https://ollama.com/release",
                        "content": "Search snippet.",
                        "published_date": fresh_date,
                    }
                ],
            }

        def fake_web_extract(urls, *, query):
            captured["extract_query"] = query

            return {
                "source": "Tavily web extract",
                "retrieval_type": "web_extract",
                "query": query,
                "results": [
                    {
                        "url": "https://ollama.com/release",
                        "content": "Detailed release information.",
                        "published_date": fresh_date,
                    }
                ],
                "failed_results": [],
            }

        async def fake_synthesizer(message, evidence):
            captured["synthesis_message"] = message
            captured["synthesis_evidence"] = evidence
            return "RESEARCH SYNTHESIS"

        graph = build_routing_graph(
            web_search=fake_web_search,
            web_extract=fake_web_extract,
            synthesizer=fake_synthesizer,
        )
        state = GraphState()

        await graph.run(
            inputs=original,
            state=state,
        )

        self.assertEqual(
            captured["search_query"],
            focused,
        )
        self.assertEqual(
            captured["extract_query"],
            focused,
        )
        self.assertEqual(
            captured["synthesis_message"],
            original,
        )

        self.assertEqual(
            state.tools_used,
            [
                "get_web_search",
                "get_web_extract",
            ],
        )


class EthereumTransactionResearchQueryTests(unittest.TestCase):
    def test_builds_official_ethereum_transaction_query(self):
        from app.agent_graph import build_web_search_query

        self.assertEqual(
            build_web_search_query(
                "Research Ethereum's transaction fee and gas "
                "model using official ethereum.org documentation. "
                "Inspect the source material itself and explain "
                "how transaction access is paid for."
            ),
            "site:ethereum.org transaction fees gas",
        )

    def test_plain_ethereum_question_is_preserved(self):
        from app.agent_graph import build_web_search_query

        question = "What is Ethereum gas?"

        self.assertEqual(
            build_web_search_query(question),
            question,
        )
