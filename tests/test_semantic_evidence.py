import unittest

import app.main as main
from unittest.mock import patch

from app.main import build_semantic_timeframe_evidence


class SemanticEvidenceTests(unittest.TestCase):
    def test_builds_grounded_semantic_evidence_without_scores(self):
        timeframe = {
            "kind": "year",
            "start_time": "START",
            "end_time": "END",
            "matched_text": "during 2026",
        }

        search_result = {
            "source": "Hive blockchain public API",
            "account": "futuremind",
            "query": "software development and artificial intelligence",
            "retrieval_type": "account_timeframe_semantic_search",
            "requested_start_time": "2026-01-01T00:00:00+00:00",
            "requested_end_time": "2026-12-31T23:59:59.999999+00:00",
            "posts_scanned": 4,
            "candidate_posts": 3,
            "coverage_complete": True,
            "matches_found": 1,
            "matches": [{
                "author": "futuremind",
                "title": "Ask Hive",
                "created": "2026-12-06T17:47:21",
                "community": "test",
                "body_excerpt": "Ask Hive uses local AI.",
                "url": "https://hive.blog/@futuremind/ask-hive",
                "semantic_score": 0.42,
            }],
        }

        with (
            patch(
                "app.main.parse_timeframe",
                return_value=timeframe,
            ),
            patch(
                "app.main.extract_semantic_concept",
                return_value=(
                    "software development and artificial intelligence"
                ),
            ),
            patch(
                "app.main.semantic_search_account_timeframe",
                return_value=search_result,
            ) as search,
        ):
            evidence = build_semantic_timeframe_evidence(
                "futuremind",
                (
                    "What did @futuremind write about software development "
                    "and artificial intelligence during 2026?"
                ),
            )

        search.assert_called_once_with(
            "futuremind",
            "software development and artificial intelligence",
            start_time="START",
            end_time="END",
            max_scan=33000,
            max_candidates=500,
            max_results=5,
            cursor_store=main._historical_cursor_store,
        )

        self.assertEqual(
            evidence["retrieval_type"],
            "account_timeframe_semantic_search",
        )
        self.assertEqual(
            evidence["semantic_concept"],
            "software development and artificial intelligence",
        )
        self.assertEqual(
            evidence["timeframe"],
            "during 2026",
        )
        self.assertEqual(evidence["candidate_posts"], 3)
        self.assertTrue(evidence["coverage_complete"])

        post = evidence["matching_posts"][0]

        self.assertEqual(post["title"], "Ask Hive")
        self.assertEqual(
            post["body_excerpt"],
            "Ask Hive uses local AI.",
        )
        self.assertNotIn("semantic_score", post)

    def test_rejects_missing_semantic_concept(self):
        with (
            patch(
                "app.main.parse_timeframe",
                return_value={
                    "kind": "year",
                    "start_time": "START",
                    "end_time": "END",
                    "matched_text": "2026",
                },
            ),
            patch(
                "app.main.extract_semantic_concept",
                return_value=None,
            ),
            patch(
                "app.main.semantic_search_account_timeframe",
            ) as search,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "does not contain a semantic search concept",
            ):
                build_semantic_timeframe_evidence(
                    "futuremind",
                    "What did @futuremind post during 2026?",
                )

        search.assert_not_called()

    def test_rejects_missing_timeframe(self):
        with (
            patch(
                "app.main.parse_timeframe",
                return_value=None,
            ),
            patch(
                "app.main.extract_semantic_concept",
                return_value="AI",
            ),
            patch(
                "app.main.semantic_search_account_timeframe",
            ) as search,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "does not contain a supported timeframe",
            ):
                build_semantic_timeframe_evidence(
                    "futuremind",
                    "What did @futuremind write about AI?",
                )

        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
