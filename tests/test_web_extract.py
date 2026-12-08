import json
import os
import unittest
from unittest.mock import patch

from app.web_search import (
    WebSearchError,
    extract_web,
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


class WebExtractTests(unittest.TestCase):
    def test_extract_returns_normalized_bounded_evidence(self):
        payload = {
            "results": [
                {
                    "url": "https://example.com/one",
                    "raw_content": (
                        "Detailed content from the first source."
                    ),
                    "published_date": (
                        "Mon, 07 Dec 2026 12:00:00 GMT"
                    ),
                },
                {
                    "url": "https://example.org/two",
                    "raw_content": (
                        "Detailed content from the second source."
                    ),
                },
            ],
            "failed_results": [],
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
            result = extract_web(
                [
                    "https://example.com/one",
                    "https://example.org/two",
                ],
                query="What are the important findings?",
            )

        self.assertEqual(
            result["source"],
            "Tavily web extract",
        )
        self.assertEqual(
            result["retrieval_type"],
            "web_extract",
        )
        self.assertEqual(
            result["query"],
            "What are the important findings?",
        )
        self.assertEqual(
            result["results"][0],
            {
                "url": "https://example.com/one",
                "content": (
                    "Detailed content from the first source."
                ),
                "published_date": (
                    "Mon, 07 Dec 2026 12:00:00 GMT"
                ),
            },
        )
        self.assertEqual(result["failed_results"], [])

        request = urlopen.call_args.args[0]
        body = json.loads(
            request.data.decode("utf-8")
        )

        self.assertEqual(
            body["urls"],
            [
                "https://example.com/one",
                "https://example.org/two",
            ],
        )
        self.assertEqual(
            body["query"],
            "What are the important findings?",
        )
        self.assertEqual(body["chunks_per_source"], 3)
        self.assertEqual(body["extract_depth"], "basic")
        self.assertEqual(body["format"], "text")
        self.assertTrue(body["include_published_date"])
        self.assertFalse(body["include_images"])

        self.assertEqual(
            request.headers["Authorization"],
            "Bearer test-key",
        )

    def test_extract_limits_request_to_three_urls(self):
        payload = {
            "results": [
                {
                    "url": "https://example.com/0",
                    "raw_content": "Successful extraction.",
                },
            ],
            "failed_results": [],
        }

        urls = [
            f"https://example.com/{index}"
            for index in range(5)
        ]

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
            extract_web(
                urls,
                query="test query",
            )

        request = urlopen.call_args.args[0]
        body = json.loads(
            request.data.decode("utf-8")
        )

        self.assertEqual(body["urls"], urls[:3])

    def test_extract_preserves_partial_failures(self):
        payload = {
            "results": [
                {
                    "url": "https://example.com/good",
                    "raw_content": "Successful extraction.",
                },
            ],
            "failed_results": [
                {
                    "url": "https://example.com/bad",
                    "error": "Failed to retrieve content",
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
            ),
        ):
            result = extract_web(
                [
                    "https://example.com/good",
                    "https://example.com/bad",
                ],
                query="test query",
            )

        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(
            result["failed_results"],
            [
                {
                    "url": "https://example.com/bad",
                    "error": "Failed to retrieve content",
                },
            ],
        )

    def test_extract_all_failed_fails_closed(self):
        payload = {
            "results": [],
            "failed_results": [
                {
                    "url": "https://example.com/one",
                    "error": "Failed to retrieve content",
                },
                {
                    "url": "https://example.org/two",
                    "error": "Failed to retrieve content",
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
            ),
        ):
            with self.assertRaisesRegex(
                WebSearchError,
                "no usable content",
            ):
                extract_web(
                    [
                        "https://example.com/one",
                        "https://example.org/two",
                    ],
                    query="test query",
                )

    def test_extract_rejects_empty_url_list(self):
        with self.assertRaisesRegex(
            ValueError,
            "at least one URL",
        ):
            extract_web(
                [],
                query="test query",
            )

    def test_extract_rejects_empty_query(self):
        with self.assertRaisesRegex(
            ValueError,
            "cannot be empty",
        ):
            extract_web(
                ["https://example.com"],
                query="   ",
            )

    def test_extract_missing_key_fails_closed(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                WebSearchError,
                "not configured",
            ):
                extract_web(
                    ["https://example.com"],
                    query="test query",
                )

    def test_extract_malformed_response_fails_closed(self):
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
                extract_web(
                    ["https://example.com"],
                    query="test query",
                )


if __name__ == "__main__":
    unittest.main()
