import unittest
from unittest.mock import patch

from app.corpus_analyzer import (
    analyze_account_corpus,
    analyze_corpus,
)


def make_clean_post(title, created):
    return {
        "author": "alice",
        "title": title,
        "created": created,
        "community": None,
        "body_excerpt": f"Body for {title}",
        "url": f"https://hive.blog/@alice/{title.lower()}",
    }


class CorpusAnalyzerTests(unittest.TestCase):
    def test_analyze_corpus_preserves_time_coverage_metadata(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_start_time": "2025-01-01T00:00:00+00:00",
            "requested_end_time": "2025-01-31T23:59:59+00:00",
            "posts_scanned": 5,
            "retrieved_posts": 2,
            "start_boundary_crossed": True,
            "history_exhausted": False,
            "coverage_complete": True,
            "reached_start_boundary": True,
            "scan_limit_reached": False,
            "result_limit_reached": False,
            "posts": [
                make_clean_post(
                    "Newer",
                    "2025-01-20T00:00:00",
                ),
                make_clean_post(
                    "Older",
                    "2025-01-05T00:00:00",
                ),
            ],
        }

        with (
            patch(
                "app.corpus_analyzer.analyze_batches",
                return_value=[{
                    "batch_number": 1,
                    "post_start": 1,
                    "post_end": 2,
                    "summary": "summary",
                }],
            ) as analyze_batches,
            patch(
                "app.corpus_analyzer.synthesize_analysis",
                return_value="final answer",
            ) as synthesize,
        ):
            result = analyze_corpus(
                corpus,
                "What did Alice write about?",
            )

        self.assertEqual(result["answer"], "final answer")
        self.assertEqual(result["retrieved_posts"], 2)
        self.assertEqual(result["posts_scanned"], 5)
        self.assertTrue(result["coverage_complete"])
        self.assertTrue(result["start_boundary_crossed"])
        self.assertFalse(result["history_exhausted"])
        self.assertFalse(result["scan_limit_reached"])
        self.assertFalse(result["result_limit_reached"])
        analyze_batches.assert_called_once()
        synthesize.assert_called_once()

    def test_analyze_account_corpus_uses_existing_latest_retrieval(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_posts": 20,
            "retrieved_posts": 1,
            "posts": [
                make_clean_post(
                    "Latest",
                    "2025-01-20T00:00:00",
                ),
            ],
        }

        with (
            patch(
                "app.corpus_analyzer.fetch_account_post_corpus",
                return_value=corpus,
            ) as fetch,
            patch(
                "app.corpus_analyzer.analyze_corpus",
                return_value={"answer": "ok"},
            ) as analyze,
        ):
            result = analyze_account_corpus(
                "alice",
                "Analyze the latest posts",
                limit=20,
            )

        self.assertEqual(result, {"answer": "ok"})
        fetch.assert_called_once_with(
            "alice",
            limit=20,
        )
        analyze.assert_called_once_with(
            corpus,
            "Analyze the latest posts",
            batch_size=20,
            progress=None,
        )

    def test_analyze_corpus_rejects_empty_corpus(self):
        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "retrieved_posts": 0,
            "posts": [],
        }

        with self.assertRaisesRegex(
            Exception,
            "No authored posts were retrieved",
        ):
            analyze_corpus(
                corpus,
                "Analyze this period",
            )


if __name__ == "__main__":
    unittest.main()
