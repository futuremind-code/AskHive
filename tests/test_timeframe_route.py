import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from app.main import ChatRequest, chat, is_account_timeframe_request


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
            mode="content",
        )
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


if __name__ == "__main__":
    unittest.main()
