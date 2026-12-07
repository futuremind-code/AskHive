import unittest
from datetime import datetime, timezone

from app.timeframe import parse_timeframe


class TimeframeTests(unittest.TestCase):
    def test_parses_single_month(self):
        result = parse_timeframe(
            "What did @futuremind write about in January 2025?"
        )

        self.assertEqual(result["kind"], "month")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2025-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2025-01-31T23:59:59.999999+00:00",
        )

    def test_parses_month_range_through(self):
        result = parse_timeframe(
            "Analyze @futuremind from January through March 2025."
        )

        self.assertEqual(result["kind"], "month_range")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2025-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2025-03-31T23:59:59.999999+00:00",
        )

    def test_parses_between_months(self):
        result = parse_timeframe(
            "What changed between January and March 2025?"
        )

        self.assertEqual(result["kind"], "month_range")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2025-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2025-03-31T23:59:59.999999+00:00",
        )

    def test_parses_full_year(self):
        result = parse_timeframe(
            "What did @futuremind post during 2025?"
        )

        self.assertEqual(result["kind"], "year")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2025-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2025-12-31T23:59:59.999999+00:00",
        )

    def test_rejects_reverse_month_range(self):
        with self.assertRaisesRegex(
            ValueError,
            "Month range must run forward",
        ):
            parse_timeframe(
                "September through March 2025"
            )

    def test_returns_none_without_timeframe(self):
        self.assertIsNone(
            parse_timeframe(
                "What has @futuremind written about gardening?"
            )
        )


    def test_parses_last_month(self):
        reference = datetime(
            2026, 12, 7, 12, 0,
            tzinfo=timezone.utc,
        )

        result = parse_timeframe(
            "What did @futuremind post last month?",
            reference_time=reference,
        )

        self.assertEqual(result["kind"], "last_month")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2026-11-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2026-11-30T23:59:59.999999+00:00",
        )

    def test_last_month_crosses_year_boundary(self):
        reference = datetime(
            2026, 1, 15, 12, 0,
            tzinfo=timezone.utc,
        )

        result = parse_timeframe(
            "Show posts from last month",
            reference_time=reference,
        )

        self.assertEqual(
            result["start_time"].isoformat(),
            "2025-12-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2025-12-31T23:59:59.999999+00:00",
        )

    def test_parses_this_month(self):
        reference = datetime(
            2026, 12, 7, 12, 0,
            tzinfo=timezone.utc,
        )

        result = parse_timeframe(
            "What has @futuremind posted this month?",
            reference_time=reference,
        )

        self.assertEqual(result["kind"], "this_month")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2026-12-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2026-12-07T12:00:00+00:00",
        )

    def test_parses_last_year(self):
        reference = datetime(
            2026, 12, 7, 12, 0,
            tzinfo=timezone.utc,
        )

        result = parse_timeframe(
            "What did they write last year?",
            reference_time=reference,
        )

        self.assertEqual(result["kind"], "last_year")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2025-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2025-12-31T23:59:59.999999+00:00",
        )

    def test_parses_this_year(self):
        reference = datetime(
            2026, 12, 7, 12, 0,
            tzinfo=timezone.utc,
        )

        result = parse_timeframe(
            "Analyze this year",
            reference_time=reference,
        )

        self.assertEqual(result["kind"], "this_year")
        self.assertEqual(
            result["start_time"].isoformat(),
            "2026-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            result["end_time"].isoformat(),
            "2026-12-07T12:00:00+00:00",
        )


if __name__ == "__main__":
    unittest.main()
