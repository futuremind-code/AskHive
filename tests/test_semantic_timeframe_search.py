import unittest
from unittest.mock import patch

from app.hive import HiveError
from app.post_search import semantic_search_account_timeframe


class FakeEmbeddingProvider:
    def embed(self, texts):
        return [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.2, 0.8],
        ]


class SemanticTimeframeSearchTests(unittest.TestCase):
    def test_complete_timeframe_is_semantically_ranked(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_start_time": "START",
            "requested_end_time": "END",
            "posts_scanned": 3,
            "retrieved_posts": 2,
            "coverage_complete": True,
            "posts": [
                {
                    "author": "alice",
                    "title": "AI Project",
                    "created": "2026-06-01T00:00:00",
                    "community": None,
                    "body_excerpt": "Building software with AI.",
                    "url": "https://hive.blog/@alice/ai-project",
                },
                {
                    "author": "alice",
                    "title": "Garden",
                    "created": "2026-05-01T00:00:00",
                    "community": None,
                    "body_excerpt": "Growing vegetables.",
                    "url": "https://hive.blog/@alice/garden",
                },
            ],
        }

        provider = FakeEmbeddingProvider()

        with patch(
            "app.post_search.fetch_account_posts_by_time",
            return_value=corpus,
        ) as fetch:
            result = semantic_search_account_timeframe(
                "alice",
                "software development and AI",
                start_time="START",
                end_time="END",
                max_scan=33000,
                max_candidates=500,
                max_results=2,
                provider=provider,
            )

        fetch.assert_called_once_with(
            "alice",
            start_time="START",
            end_time="END",
            max_scan=33000,
            max_results=500,
            cursor_store=None,
        )

        self.assertEqual(
            result["retrieval_type"],
            "account_timeframe_semantic_search",
        )
        self.assertEqual(result["posts_scanned"], 3)
        self.assertEqual(result["candidate_posts"], 2)
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(
            [post["title"] for post in result["matches"]],
            ["AI Project", "Garden"],
        )

    def test_incomplete_timeframe_fails_closed(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_start_time": "START",
            "requested_end_time": "END",
            "posts_scanned": 5000,
            "retrieved_posts": 100,
            "coverage_complete": False,
            "scan_limit_reached": True,
            "posts": [],
        }

        with (
            patch(
                "app.post_search.fetch_account_posts_by_time",
                return_value=corpus,
            ),
            patch(
                "app.post_search.rank_posts_semantically",
            ) as rank,
        ):
            with self.assertRaisesRegex(
                HiveError,
                "could not completely cover",
            ):
                semantic_search_account_timeframe(
                    "alice",
                    "software",
                    start_time="START",
                    end_time="END",
                )

        rank.assert_not_called()

    def test_preserves_requested_boundaries(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_start_time": "2026-01-01T00:00:00+00:00",
            "requested_end_time": "2026-12-31T23:59:59+00:00",
            "posts_scanned": 1,
            "retrieved_posts": 0,
            "coverage_complete": True,
            "posts": [],
        }

        with patch(
            "app.post_search.fetch_account_posts_by_time",
            return_value=corpus,
        ) as fetch:
            result = semantic_search_account_timeframe(
                "alice",
                "AI",
                start_time="2026-01-01T00:00:00Z",
                end_time="2026-12-31T23:59:59Z",
            )

        fetch.assert_called_once_with(
            "alice",
            start_time="2026-01-01T00:00:00Z",
            end_time="2026-12-31T23:59:59Z",
            max_scan=33000,
            max_results=500,
            cursor_store=None,
        )

        self.assertEqual(
            result["requested_start_time"],
            "2026-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["requested_end_time"],
            "2026-12-31T23:59:59+00:00",
        )


if __name__ == "__main__":
    unittest.main()
