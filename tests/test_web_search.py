import json
import os
import unittest
from unittest.mock import patch

from app.web_search import (
    WebSearchError,
    search_web,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class WebSearchTests(unittest.TestCase):
    def test_search_returns_normalized_bounded_evidence(self):
        payload = {
            "results": [
                {
                    "title": "Result One",
                    "url": "https://example.com/one",
                    "content": "First relevant passage.",
                    "published_date": "Mon, 07 Dec 2026 12:00:00 GMT",
                    "score": 0.91,
                },
                {
                    "title": "Result Two",
                    "url": "https://example.com/two",
                    "content": "Second relevant passage.",
                    "score": 0.82,
                },
            ],
        }

        with (
            patch.dict(
                os.environ,
                {"TAVILY_API_KEY": "test-key"},
            ),
            patch(
                "app.web_search.urllib.request.urlopen",
                return_value=FakeResponse(payload),
            ) as urlopen,
        ):
            result = search_web(
                "latest example topic",
                max_results=5,
            )

        self.assertEqual(
            result["source"],
            "Tavily web search",
        )
        self.assertEqual(
            result["retrieval_type"],
            "web_search",
        )
        self.assertEqual(
            result["query"],
            "latest example topic",
        )
        self.assertEqual(len(result["results"]), 2)

        self.assertEqual(
            result["results"][0],
            {
                "title": "Result One",
                "url": "https://example.com/one",
                "content": "First relevant passage.",
                "published_date": "Mon, 07 Dec 2026 12:00:00 GMT",
                "score": 0.91,
            },
        )

        request = urlopen.call_args.args[0]
        body = json.loads(
            request.data.decode("utf-8")
        )

        self.assertEqual(body["query"], "latest example topic")
        self.assertEqual(body["search_depth"], "basic")
        self.assertEqual(body["max_results"], 5)
        self.assertFalse(body["include_answer"])
        self.assertFalse(body["include_raw_content"])

        self.assertEqual(
            request.headers["Authorization"],
            "Bearer test-key",
        )

    def test_latest_news_query_uses_news_topic(self):
        payload = {"results": []}

        with (
            patch.dict(
                os.environ,
                {"TAVILY_API_KEY": "test-key"},
            ),
            patch(
                "app.web_search.urllib.request.urlopen",
                return_value=FakeResponse(payload),
            ) as urlopen,
        ):
            search_web(
                "latest developments in artificial intelligence"
            )

        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))

        self.assertEqual(body["topic"], "news")
        self.assertTrue(body["include_published_date"])

    def test_explicit_news_query_uses_news_topic(self):
        payload = {"results": []}

        with (
            patch.dict(
                os.environ,
                {"TAVILY_API_KEY": "test-key"},
            ),
            patch(
                "app.web_search.urllib.request.urlopen",
                return_value=FakeResponse(payload),
            ) as urlopen,
        ):
            search_web("news about artificial intelligence")

        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))

        self.assertEqual(body["topic"], "news")
        self.assertTrue(body["include_published_date"])

    def test_general_lookup_keeps_general_topic(self):
        payload = {"results": []}

        with (
            patch.dict(
                os.environ,
                {"TAVILY_API_KEY": "test-key"},
            ),
            patch(
                "app.web_search.urllib.request.urlopen",
                return_value=FakeResponse(payload),
            ) as urlopen,
        ):
            search_web("how neural networks work")

        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))

        self.assertEqual(body["topic"], "general")
        self.assertFalse(body["include_published_date"])

    def test_result_limit_is_clamped_to_five(self):
        payload = {"results": []}

        with (
            patch.dict(
                os.environ,
                {"TAVILY_API_KEY": "test-key"},
            ),
            patch(
                "app.web_search.urllib.request.urlopen",
                return_value=FakeResponse(payload),
            ) as urlopen,
        ):
            search_web("test query", max_results=99)

        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))

        self.assertEqual(body["max_results"], 5)

    def test_missing_key_fails_closed(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                WebSearchError,
                "not configured",
            ):
                search_web("test query")

    def test_empty_query_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "cannot be empty",
        ):
            search_web("   ")

    def test_malformed_response_fails_closed(self):
        with (
            patch.dict(
                os.environ,
                {"TAVILY_API_KEY": "test-key"},
            ),
            patch(
                "app.web_search.urllib.request.urlopen",
                return_value=FakeResponse(
                    {"unexpected": True}
                ),
            ),
        ):
            with self.assertRaisesRegex(
                WebSearchError,
                "unexpected response",
            ):
                search_web("test query")


if __name__ == "__main__":
    unittest.main()
