import unittest

from app.semantic_query import extract_semantic_concept


class SemanticQueryTests(unittest.TestCase):
    def test_extracts_concept_before_year(self):
        self.assertEqual(
            extract_semantic_concept(
                "What did @futuremind write about software development "
                "and artificial intelligence during 2026?"
            ),
            "software development and artificial intelligence",
        )

    def test_extracts_concept_before_month(self):
        self.assertEqual(
            extract_semantic_concept(
                "What did @futuremind post regarding local AI models "
                "in January 2025?"
            ),
            "local AI models",
        )

    def test_extracts_concept_before_relative_year(self):
        self.assertEqual(
            extract_semantic_concept(
                "Did @futuremind write about growing plants last year?"
            ),
            "growing plants",
        )

    def test_extracts_concept_before_relative_month(self):
        self.assertEqual(
            extract_semantic_concept(
                "What did @futuremind post about open source this month?"
            ),
            "open source",
        )

    def test_extracts_concept_before_month_range(self):
        self.assertEqual(
            extract_semantic_concept(
                "What did @futuremind write about gardening "
                "from January through March 2025?"
            ),
            "gardening",
        )

    def test_removes_account_handle(self):
        concept = extract_semantic_concept(
            "What did @futuremind write about artificial intelligence "
            "during 2026?"
        )

        self.assertNotIn("@futuremind", concept)
        self.assertEqual(
            concept,
            "artificial intelligence",
        )

    def test_returns_none_for_timeframe_only_post_question(self):
        self.assertIsNone(
            extract_semantic_concept(
                "What did @futuremind post in January 2025?"
            )
        )

    def test_returns_none_for_empty_message(self):
        self.assertIsNone(
            extract_semantic_concept("   ")
        )

    def test_rejects_non_string(self):
        with self.assertRaisesRegex(
            TypeError,
            "message must be a string",
        ):
            extract_semantic_concept(None)


    def test_about_followed_only_by_timeframe_has_no_concept(self):
        self.assertIsNone(
            extract_semantic_concept(
                "What did @futuremind post about in January 2025?"
            )
        )


if __name__ == "__main__":
    unittest.main()
