import unittest

from app.agent_graph_sync import (
    AgentGraphSyncError,
    run_web_graph_sync,
)


def fake_web_search(query, *, max_results=5):
    return {
        "source": "Tavily web search",
        "retrieval_type": "web_search",
        "query": query,
        "results": [
            {
                "title": "Test source",
                "url": "https://example.com",
                "content": "Evidence-backed fact.",
                "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
            }
        ],
    }


async def fake_synthesizer(message, evidence):
    return "Grounded graph answer."


class AgentGraphSyncTests(unittest.TestCase):
    def test_sync_adapter_returns_tool_agent_result(self):
        result = run_web_graph_sync(
            "What's the latest AI news?",
            web_search=fake_web_search,
            synthesizer=fake_synthesizer,
        )

        self.assertEqual(
            result.answer,
            "Grounded graph answer.",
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
        self.assertIsNone(result.account)

    def test_non_web_route_is_rejected(self):
        with self.assertRaisesRegex(
            AgentGraphSyncError,
            "non-web route",
        ):
            run_web_graph_sync(
                "Tell me a joke.",
                web_search=fake_web_search,
                synthesizer=fake_synthesizer,
            )

    def test_empty_web_evidence_is_rejected(self):
        def empty_search(query, *, max_results=5):
            return {
                "source": "Tavily web search",
                "retrieval_type": "web_search",
                "query": query,
                "results": [],
            }

        with self.assertRaisesRegex(
            AgentGraphSyncError,
            "no usable evidence",
        ):
            run_web_graph_sync(
                "What's the latest AI news?",
                web_search=empty_search,
                synthesizer=fake_synthesizer,
            )

    def test_empty_message_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Message cannot be empty",
        ):
            run_web_graph_sync(
                "   ",
                web_search=fake_web_search,
                synthesizer=fake_synthesizer,
            )


class AgentGraphSyncRunningLoopTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_adapter_works_inside_running_event_loop(self):
        result = run_web_graph_sync(
            "What's the latest AI news?",
            web_search=fake_web_search,
            synthesizer=fake_synthesizer,
        )

        self.assertEqual(
            result.answer,
            "Grounded graph answer.",
        )
        self.assertTrue(result.grounded)

    async def test_worker_thread_propagates_graph_error(self):
        def broken_search(query, *, max_results=5):
            raise RuntimeError(
                "simulated retrieval failure"
            )

        with self.assertRaisesRegex(
            RuntimeError,
            "simulated retrieval failure",
        ):
            run_web_graph_sync(
                "What's the latest AI news?",
                web_search=broken_search,
                synthesizer=fake_synthesizer,
            )


if __name__ == "__main__":
    unittest.main()


class AgentGraphDeepResearchSyncTests(unittest.TestCase):
    def test_deep_research_reports_search_then_extract(self):
        calls = []

        def deep_search(query, *, max_results=5):
            from datetime import datetime, timezone

            fresh_date = datetime.now(
                timezone.utc
            ).strftime(
                "%a, %d %b %Y %H:%M:%S GMT"
            )

            calls.append(("search", query))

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
                    }
                ],
            }

        def deep_extract(urls, *, query):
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
                    }
                ],
                "failed_results": [],
            }

        result = run_web_graph_sync(
            "Research the latest Ollama release in detail.",
            web_search=deep_search,
            web_extract=deep_extract,
            synthesizer=fake_synthesizer,
        )

        self.assertEqual(
            result.tools_used,
            (
                "get_web_search",
                "get_web_extract",
            ),
        )

        self.assertEqual(
            calls[0][0],
            "search",
        )
        self.assertEqual(
            calls[1][0],
            "extract",
        )

    def test_ordinary_lookup_reports_search_only(self):
        def forbidden_extract(urls, *, query):
            raise AssertionError(
                "Ordinary lookup must not extract."
            )

        result = run_web_graph_sync(
            "What's the latest AI news?",
            web_search=fake_web_search,
            web_extract=forbidden_extract,
            synthesizer=fake_synthesizer,
        )

        self.assertEqual(
            result.tools_used,
            ("get_web_search",),
        )
