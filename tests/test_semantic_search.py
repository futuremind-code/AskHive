import unittest

from app.semantic_search import (
    _cosine_similarity,
    _post_embedding_text,
    rank_posts_semantically,
)


class FakeEmbeddingProvider:
    def __init__(self, vectors):
        self.vectors = vectors
        self.inputs = None

    def embed(self, texts):
        self.inputs = texts
        return self.vectors


class SemanticSearchTests(unittest.TestCase):
    def test_cosine_similarity_identical_vectors(self):
        score = _cosine_similarity(
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        )

        self.assertAlmostEqual(score, 1.0)

    def test_cosine_similarity_orthogonal_vectors(self):
        score = _cosine_similarity(
            [1.0, 0.0],
            [0.0, 1.0],
        )

        self.assertAlmostEqual(score, 0.0)

    def test_rejects_mismatched_vector_dimensions(self):
        with self.assertRaisesRegex(
            ValueError,
            "equal dimensions",
        ):
            _cosine_similarity(
                [1.0, 0.0],
                [1.0],
            )

    def test_builds_embedding_text_from_title_and_body(self):
        text = _post_embedding_text({
            "title": "Cannabis Butter Guide",
            "body_excerpt": "A practical cooking process.",
        })

        self.assertEqual(
            text,
            "Cannabis Butter Guide\n\nA practical cooking process.",
        )

    def test_semantic_ranking_orders_highest_similarity_first(self):
        posts = [
            {
                "title": "Cooking",
                "body_excerpt": "Cannabis butter.",
            },
            {
                "title": "Server",
                "body_excerpt": "Linux HTTPS configuration.",
            },
            {
                "title": "Harvest",
                "body_excerpt": "Trimming cannabis plants.",
            },
        ]

        provider = FakeEmbeddingProvider([
            [1.0, 0.0],
            [0.9, 0.1],
            [0.1, 0.9],
            [0.7, 0.3],
        ])

        ranked = rank_posts_semantically(
            "preparing cannabis for cooking",
            posts,
            max_results=3,
            provider=provider,
        )

        self.assertEqual(
            [post["title"] for post in ranked],
            ["Cooking", "Harvest", "Server"],
        )
        self.assertGreater(
            ranked[0]["semantic_score"],
            ranked[1]["semantic_score"],
        )
        self.assertGreater(
            ranked[1]["semantic_score"],
            ranked[2]["semantic_score"],
        )

    def test_provider_receives_query_followed_by_documents(self):
        posts = [
            {
                "title": "One",
                "body_excerpt": "First body",
            },
            {
                "title": "Two",
                "body_excerpt": "Second body",
            },
        ]

        provider = FakeEmbeddingProvider([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])

        rank_posts_semantically(
            "query text",
            posts,
            provider=provider,
        )

        self.assertEqual(
            provider.inputs,
            [
                "query text",
                "One\n\nFirst body",
                "Two\n\nSecond body",
            ],
        )

    def test_limits_number_of_results(self):
        posts = [
            {
                "title": str(index),
                "body_excerpt": "body",
            }
            for index in range(3)
        ]

        provider = FakeEmbeddingProvider([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.8, 0.2],
            [0.6, 0.4],
        ])

        ranked = rank_posts_semantically(
            "query",
            posts,
            max_results=2,
            provider=provider,
        )

        self.assertEqual(len(ranked), 2)

    def test_empty_post_list_requires_no_embedding_request(self):
        provider = FakeEmbeddingProvider([])

        ranked = rank_posts_semantically(
            "query",
            [],
            provider=provider,
        )

        self.assertEqual(ranked, [])
        self.assertIsNone(provider.inputs)

    def test_rejects_empty_query(self):
        with self.assertRaisesRegex(
            ValueError,
            "query cannot be empty",
        ):
            rank_posts_semantically(
                "   ",
                [],
            )


if __name__ == "__main__":
    unittest.main()
