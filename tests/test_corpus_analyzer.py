import unittest
from unittest.mock import Mock, patch

from app.corpus_analyzer import (
    CorpusAnalyzerError,
    analyze_account_corpus,
    analyze_account_timeframe,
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


    def test_timeframe_analysis_connects_parser_retrieval_and_analyzer(self):
        timeframe = {
            "kind": "month",
            "start_time": "START",
            "end_time": "END",
            "matched_text": "January 2025",
        }

        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "requested_start_time": "START",
            "requested_end_time": "END",
            "posts_scanned": 5,
            "retrieved_posts": 2,
            "coverage_complete": True,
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
                "app.corpus_analyzer.parse_timeframe",
                return_value=timeframe,
            ) as parse,
            patch(
                "app.corpus_analyzer.fetch_account_posts_by_time",
                return_value=corpus,
            ) as fetch,
            patch(
                "app.corpus_analyzer.analyze_corpus",
                return_value={"answer": "historical answer"},
            ) as analyze,
        ):
            cursor_store = Mock()

            result = analyze_account_timeframe(
                "alice",
                "What did @alice post about in January 2025?",
                max_scan=5000,
                max_results=500,
                cursor_store=cursor_store,
            )

        self.assertEqual(
            result["answer"],
            "historical answer",
        )
        self.assertEqual(result["timeframe_kind"], "month")
        self.assertEqual(
            result["timeframe_text"],
            "January 2025",
        )

        parse.assert_called_once_with(
            "What did @alice post about in January 2025?",
            reference_time=None,
        )
        fetch.assert_called_once_with(
            "alice",
            start_time="START",
            end_time="END",
            max_scan=5000,
            max_results=500,
            cursor_store=cursor_store,
            progress=None,
        )
        analyze.assert_called_once_with(
            corpus,
            "What did @alice post about in January 2025?",
            batch_size=20,
            progress=None,
            mode="analysis",
        )

    def test_timeframe_analysis_fails_closed_on_incomplete_coverage(self):
        timeframe = {
            "kind": "year",
            "start_time": "START",
            "end_time": "END",
            "matched_text": "2025",
        }

        corpus = {
            "source": "Hive blockchain public API",
            "account": "alice",
            "posts_scanned": 5000,
            "retrieved_posts": 10,
            "coverage_complete": False,
            "scan_limit_reached": True,
            "result_limit_reached": False,
            "posts": [
                make_clean_post(
                    "Partial",
                    "2025-12-01T00:00:00",
                ),
            ],
        }

        with (
            patch(
                "app.corpus_analyzer.parse_timeframe",
                return_value=timeframe,
            ),
            patch(
                "app.corpus_analyzer.fetch_account_posts_by_time",
                return_value=corpus,
            ),
            patch(
                "app.corpus_analyzer.analyze_corpus",
            ) as analyze,
        ):
            with self.assertRaisesRegex(
                CorpusAnalyzerError,
                "could not completely cover",
            ):
                analyze_account_timeframe(
                    "alice",
                    "Analyze 2025",
                )

        analyze.assert_not_called()

    def test_timeframe_analysis_rejects_question_without_timeframe(self):
        with patch(
            "app.corpus_analyzer.parse_timeframe",
            return_value=None,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "does not contain a supported timeframe",
            ):
                analyze_account_timeframe(
                    "alice",
                    "What does Alice write about?",
                )


    def test_content_mode_uses_content_batch_prompt(self):
        batched = {
            "account": "alice",
            "retrieved_posts": 1,
            "batches": [{
                "batch_number": 1,
                "post_start": 1,
                "post_end": 1,
                "posts": [{
                    "title": "Example",
                    "created": "2025-01-01T00:00:00",
                    "community": None,
                    "excerpt": "Example body",
                    "url": "https://hive.blog/@alice/example",
                }],
            }],
        }

        with patch(
            "app.corpus_analyzer._ollama_chat",
            return_value="content notes",
        ) as ollama:
            from app.corpus_analyzer import (
                CONTENT_BATCH_SYSTEM_PROMPT,
                analyze_batches,
            )

            analyze_batches(
                batched,
                "What did Alice post about?",
                mode="content",
            )

        self.assertEqual(
            ollama.call_args.args[0],
            CONTENT_BATCH_SYSTEM_PROMPT,
        )

    def test_analysis_mode_uses_analysis_batch_prompt(self):
        batched = {
            "account": "alice",
            "retrieved_posts": 1,
            "batches": [{
                "batch_number": 1,
                "post_start": 1,
                "post_end": 1,
                "posts": [{
                    "title": "Example",
                    "created": "2025-01-01T00:00:00",
                    "community": None,
                    "excerpt": "Example body",
                    "url": "https://hive.blog/@alice/example",
                }],
            }],
        }

        with patch(
            "app.corpus_analyzer._ollama_chat",
            return_value="analysis notes",
        ) as ollama:
            from app.corpus_analyzer import (
                BATCH_SYSTEM_PROMPT,
                analyze_batches,
            )

            analyze_batches(
                batched,
                "Analyze Alice's writing style.",
                mode="analysis",
            )

        self.assertEqual(
            ollama.call_args.args[0],
            BATCH_SYSTEM_PROMPT,
        )

    def test_content_mode_uses_content_synthesis_prompt(self):
        with patch(
            "app.corpus_analyzer._ollama_chat",
            return_value="content answer",
        ) as ollama:
            from app.corpus_analyzer import (
                CONTENT_SYNTHESIS_SYSTEM_PROMPT,
                synthesize_analysis,
            )

            synthesize_analysis(
                account="alice",
                question="What did Alice post about?",
                retrieved_posts=2,
                newest_post={"created": "2025-01-20T00:00:00"},
                oldest_post={"created": "2025-01-05T00:00:00"},
                batch_summaries=[{"summary": "notes"}],
                mode="content",
            )

        self.assertEqual(
            ollama.call_args.args[0],
            CONTENT_SYNTHESIS_SYSTEM_PROMPT,
        )

    def test_invalid_mode_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported corpus analysis mode",
        ):
            from app.corpus_analyzer import analyze_batches

            analyze_batches(
                {
                    "account": "alice",
                    "retrieved_posts": 0,
                    "batches": [],
                },
                "question",
                mode="invalid",
            )


if __name__ == "__main__":
    unittest.main()
