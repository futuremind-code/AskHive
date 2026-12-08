import unittest

import app.main as main
from app.hive import HiveUnavailable
from datetime import datetime, timezone
from unittest.mock import patch

from app.main import (
    ChatRequest,
    chat,
    is_account_semantic_timeframe_request,
    is_account_timeframe_request,
)


class TimeframeRouteTests(unittest.TestCase):
    def setUp(self):
        self.reference = datetime(
            2026, 12, 7, 12, 0,
            tzinfo=timezone.utc,
        )

    def _route(self, message, username="futuremind"):
        with patch(
            "app.main.parse_timeframe",
        ) as parse:
            from app.timeframe import parse_timeframe

            parse.side_effect = lambda text: parse_timeframe(
                text,
                reference_time=self.reference,
            )

            return is_account_timeframe_request(
                message,
                username,
            )

    def test_routes_post_question_with_explicit_month(self):
        self.assertTrue(
            self._route(
                "What did @futuremind post about in January 2025?"
            )
        )

    def test_routes_writing_question_with_relative_time(self):
        self.assertTrue(
            self._route(
                "Analyze @futuremind's writing last year."
            )
        )

    def test_does_not_route_without_account(self):
        self.assertFalse(
            self._route(
                "What posts were written in January 2025?",
                username=None,
            )
        )

    def test_does_not_route_account_without_timeframe(self):
        self.assertFalse(
            self._route(
                "Tell me about @futuremind."
            )
        )

    def test_does_not_route_post_topic_without_timeframe(self):
        self.assertFalse(
            self._route(
                "What posts did @futuremind write about gardening?"
            )
        )

    def test_does_not_route_non_post_timeframe_question(self):
        self.assertFalse(
            self._route(
                "What was HBD in January 2025?"
            )
        )


    def test_chat_routes_timeframe_question_before_account_summary(self):
        result_packet = {
            "timeframe_text": "January 2025",
            "requested_start_time": "2025-01-01T00:00:00+00:00",
            "requested_end_time": "2025-01-31T23:59:59.999999+00:00",
            "posts_scanned": 9,
            "retrieved_posts": 5,
            "coverage_complete": True,
            "oldest_post_date": "2025-01-06T18:38:57",
            "newest_post_date": "2025-01-23T08:00:09",
            "answer": "Historical answer",
        }

        with (
            patch(
                "app.main.analyze_account_timeframe",
                return_value=result_packet,
            ) as timeframe_analysis,
            patch(
                "app.main.build_account_evidence",
            ) as account_summary,
        ):
            result = chat(
                ChatRequest(
                    message=(
                        "What did @futuremind post about "
                        "in January 2025?"
                    )
                )
            )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "account_timeframe_analysis",
        )
        self.assertEqual(result["retrieved_posts"], 5)
        self.assertEqual(result["answer"], "Historical answer")

        timeframe_analysis.assert_called_once_with(
            "futuremind",
            "What did @futuremind post about in January 2025?",
            batch_size=20,
            progress=None,
            mode="content",
            cursor_store=main._historical_cursor_store,
        )
        account_summary.assert_not_called()

    @patch("app.main.analyze_account_timeframe")
    def test_timeframe_route_updates_progress_state(
        self,
        timeframe_analysis,
    ):
        progress_id = "progress_timeframe_0001"

        def run_analysis(
            username,
            message,
            *,
            batch_size,
            progress,
            mode,
            cursor_store,
        ):
            self.assertIsNotNone(progress)

            progress("retrieving", 100, 1000)
            progress("analyzing", 2, 4)

            state = main.progress(progress_id)

            self.assertEqual(state["status"], "active")
            self.assertEqual(state["stage"], "analyzing")
            self.assertEqual(state["current"], 2)
            self.assertEqual(state["total"], 4)
            self.assertEqual(state["percent"], 72)

            return {
                "timeframe_text": "January 2025",
                "requested_start_time": (
                    "2025-01-01T00:00:00+00:00"
                ),
                "requested_end_time": (
                    "2025-01-31T23:59:59.999999+00:00"
                ),
                "posts_scanned": 100,
                "retrieved_posts": 4,
                "coverage_complete": True,
                "oldest_post_date": "2025-01-01T00:00:00",
                "newest_post_date": "2025-01-31T00:00:00",
                "answer": "Historical answer",
            }

        timeframe_analysis.side_effect = run_analysis

        response = chat(
            ChatRequest(
                message=(
                    "What did @futuremind post about "
                    "in January 2025?"
                ),
                progress_id=progress_id,
            )
        )

        self.assertEqual(response["status"], "ok")

        state = main.progress(progress_id)

        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["stage"], "complete")
        self.assertEqual(state["percent"], 100)

    @patch("app.main.analyze_account_timeframe")
    def test_timeframe_route_marks_progress_error(
        self,
        timeframe_analysis,
    ):
        progress_id = "progress_timeframe_error_0001"

        timeframe_analysis.side_effect = HiveUnavailable(
            "Hive unavailable."
        )

        response = chat(
            ChatRequest(
                message=(
                    "What did @futuremind post about "
                    "in January 2025?"
                ),
                progress_id=progress_id,
            )
        )

        self.assertEqual(response["status"], "error")

        state = main.progress(progress_id)

        self.assertEqual(state["status"], "error")
        self.assertEqual(state["stage"], "error")
        self.assertEqual(state["percent"], 0)
        self.assertNotIn("message", state)
        self.assertNotIn("error", state)

    def test_named_account_and_past_year_routes_historically(self):
        question = (
            "tell me something about @futuremind "
            "back in the year 2019"
        )

        result_packet = {
            "timeframe_text": "2019",
            "requested_start_time": "2019-01-01T00:00:00+00:00",
            "requested_end_time": "2019-12-31T23:59:59+00:00",
            "posts_scanned": 50,
            "retrieved_posts": 10,
            "coverage_complete": True,
            "oldest_post_date": "2019-01-05T00:00:00",
            "newest_post_date": "2019-12-20T00:00:00",
            "answer": "Historical answer",
        }

        with (
            patch(
                "app.main.analyze_account_timeframe",
                return_value=result_packet,
            ) as timeframe_analysis,
            patch(
                "app.main.build_account_evidence",
            ) as account_summary,
        ):
            result = chat(
                ChatRequest(message=question)
            )

        self.assertEqual(
            result["retrieval_type"],
            "account_timeframe_analysis",
        )
        self.assertEqual(
            result["answer"],
            "Historical answer",
        )

        timeframe_analysis.assert_called_once()
        account_summary.assert_not_called()

    def test_chat_keeps_ordinary_account_summary_without_timeframe(self):
        evidence = {
            "source": "Hive blockchain public API",
            "retrieved_account": "futuremind",
        }

        with (
            patch(
                "app.main.build_account_evidence",
                return_value=evidence,
            ) as account_summary,
            patch(
                "app.main.generate",
                return_value="Account answer",
            ),
            patch(
                "app.main.analyze_account_timeframe",
            ) as timeframe_analysis,
        ):
            result = chat(
                ChatRequest(
                    message="Tell me about @futuremind."
                )
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(
            result["retrieval_type"],
            "account_summary",
        )
        account_summary.assert_called_once_with("futuremind")
        timeframe_analysis.assert_not_called()

    def test_chat_does_not_timeframe_route_non_post_question(self):
        evidence = {
            "source": "Hive blockchain public API",
            "retrieved_account": "futuremind",
        }

        with (
            patch(
                "app.main.build_account_evidence",
                return_value=evidence,
            ),
            patch(
                "app.main.generate",
                return_value="Account answer",
            ),
            patch(
                "app.main.analyze_account_timeframe",
            ) as timeframe_analysis,
        ):
            result = chat(
                ChatRequest(
                    message=(
                        "Tell me about @futuremind in January 2025."
                    )
                )
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(
            result["retrieval_type"],
            "account_summary",
        )
        timeframe_analysis.assert_not_called()


    def test_simple_timeframe_question_selects_content_mode(self):
        from app.main import timeframe_analysis_mode

        self.assertEqual(
            timeframe_analysis_mode(
                "What did @futuremind post about in January 2025?"
            ),
            "content",
        )

    def test_explicit_analysis_question_selects_analysis_mode(self):
        from app.main import timeframe_analysis_mode

        self.assertEqual(
            timeframe_analysis_mode(
                "Analyze the themes in @futuremind's writing "
                "in January 2025."
            ),
            "analysis",
        )


    def test_semantic_timeframe_routes_account_concept_and_time(self):
        self.assertTrue(
            is_account_semantic_timeframe_request(
                (
                    "What did @futuremind write about software development "
                    "and artificial intelligence during 2026?"
                ),
                "futuremind",
            )
        )

    def test_semantic_timeframe_does_not_route_timeframe_only(self):
        self.assertFalse(
            is_account_semantic_timeframe_request(
                "What did @futuremind post during 2026?",
                "futuremind",
            )
        )

    def test_semantic_timeframe_does_not_route_without_timeframe(self):
        self.assertFalse(
            is_account_semantic_timeframe_request(
                "What did @futuremind write about artificial intelligence?",
                "futuremind",
            )
        )

    def test_semantic_timeframe_does_not_route_without_account(self):
        self.assertFalse(
            is_account_semantic_timeframe_request(
                "What posts discussed artificial intelligence during 2026?",
                None,
            )
        )

    def test_semantic_timeframe_does_not_route_non_post_protocol_question(self):
        self.assertFalse(
            is_account_semantic_timeframe_request(
                "What was HBD during 2026?",
                "futuremind",
            )
        )

    def test_deep_timeframe_analysis_without_subject_is_not_semantic(self):
        self.assertFalse(
            is_account_semantic_timeframe_request(
                "Analyze @futuremind's writing during 2026.",
                "futuremind",
            )
        )


    def test_chat_semantic_timeframe_route_wins_when_concept_exists(self):
        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_timeframe_semantic_search",
            "account": "futuremind",
            "timeframe": "during 2026",
            "semantic_concept": (
                "software development and artificial intelligence"
            ),
            "posts_scanned": 4,
            "candidate_posts": 3,
            "coverage_complete": True,
            "matches_found": 3,
            "matching_posts": [],
        }

        question = (
            "What did @futuremind write about software development "
            "and artificial intelligence during 2026?"
        )

        with (
            patch(
                "app.main.build_semantic_timeframe_evidence",
                return_value=evidence,
            ) as semantic_evidence,
            patch(
                "app.main.generate",
                return_value="Semantic grounded answer",
            ) as generate,
            patch(
                "app.main.analyze_account_timeframe",
            ) as timeframe_analysis,
        ):
            result = chat(
                ChatRequest(message=question)
            )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "account_timeframe_semantic_search",
        )
        self.assertEqual(
            result["semantic_concept"],
            "software development and artificial intelligence",
        )
        self.assertEqual(result["matches_found"], 3)
        self.assertEqual(
            result["answer"],
            "Semantic grounded answer",
        )

        semantic_evidence.assert_called_once_with(
            "futuremind",
            question,
        )
        generate.assert_called_once_with(
            question,
            evidence=evidence,
            history=[],
        )
        timeframe_analysis.assert_not_called()

    def test_chat_timeframe_only_question_keeps_existing_route(self):
        result_packet = {
            "timeframe_text": "during 2026",
            "requested_start_time": "2026-01-01T00:00:00+00:00",
            "requested_end_time": "2026-12-31T23:59:59.999999+00:00",
            "posts_scanned": 4,
            "retrieved_posts": 3,
            "coverage_complete": True,
            "oldest_post_date": "2026-12-06T17:47:21",
            "newest_post_date": "2026-12-07T21:29:30",
            "answer": "Timeframe summary",
        }

        question = "What did @futuremind post during 2026?"

        with (
            patch(
                "app.main.build_semantic_timeframe_evidence",
            ) as semantic_evidence,
            patch(
                "app.main.analyze_account_timeframe",
                return_value=result_packet,
            ) as timeframe_analysis,
        ):
            result = chat(
                ChatRequest(message=question)
            )

        self.assertEqual(
            result["retrieval_type"],
            "account_timeframe_analysis",
        )
        self.assertEqual(
            result["answer"],
            "Timeframe summary",
        )

        semantic_evidence.assert_not_called()
        timeframe_analysis.assert_called_once_with(
            "futuremind",
            question,
            batch_size=20,
            progress=None,
            mode="content",
            cursor_store=main._historical_cursor_store,
        )


if __name__ == "__main__":
    unittest.main()
