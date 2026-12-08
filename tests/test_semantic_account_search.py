import unittest
from unittest.mock import patch

from app.post_search import semantic_search_account_posts


class FakeEmbeddingProvider:
    def embed(self, texts):
        return [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.2, 0.8],
        ]


class SemanticAccountSearchTests(unittest.TestCase):
    def test_composes_corpus_retrieval_and_semantic_ranking(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_posts": 100,
            "retrieved_posts": 2,
            "posts": [
                {
                    "author": "alice",
                    "title": "AI Project",
                    "created": "2025-01-02T00:00:00",
                    "community": None,
                    "body_excerpt": "Building software with AI.",
                    "url": "https://hive.blog/@alice/ai-project",
                },
                {
                    "author": "alice",
                    "title": "Garden",
                    "created": "2025-01-01T00:00:00",
                    "community": None,
                    "body_excerpt": "Growing vegetables.",
                    "url": "https://hive.blog/@alice/garden",
                },
            ],
        }

        provider = FakeEmbeddingProvider()

        with patch(
            "app.post_search.fetch_account_post_corpus",
            return_value=corpus,
        ) as fetch:
            result = semantic_search_account_posts(
                "alice",
                "software development",
                candidate_limit=100,
                max_results=2,
                provider=provider,
            )

        fetch.assert_called_once_with(
            "alice",
            limit=100,
        )

        self.assertEqual(
            result["retrieval_type"],
            "account_semantic_post_search",
        )
        self.assertEqual(result["account"], "alice")
        self.assertEqual(result["candidate_posts"], 2)
        self.assertEqual(result["matches_found"], 2)

        self.assertEqual(
            [post["title"] for post in result["matches"]],
            ["AI Project", "Garden"],
        )

        self.assertGreater(
            result["matches"][0]["semantic_score"],
            result["matches"][1]["semantic_score"],
        )

    def test_candidate_limit_is_clamped(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_posts": 200,
            "retrieved_posts": 0,
            "posts": [],
        }

        with patch(
            "app.post_search.fetch_account_post_corpus",
            return_value=corpus,
        ) as fetch:
            semantic_search_account_posts(
                "alice",
                "software",
                candidate_limit=1000,
            )

        fetch.assert_called_once_with(
            "alice",
            limit=200,
        )

    def test_rejects_empty_query_before_retrieval(self):
        with patch(
            "app.post_search.fetch_account_post_corpus",
        ) as fetch:
            with self.assertRaisesRegex(
                ValueError,
                "cannot be empty",
            ):
                semantic_search_account_posts(
                    "alice",
                    "   ",
                )

        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
