import unittest
from unittest.mock import Mock, patch

from app.corpus_analysis import fetch_account_posts_by_time


def make_post(permlink, created):
    return {
        "author": "alice",
        "permlink": permlink,
        "title": permlink.replace("-", " ").title(),
        "body": f"Body for {permlink}",
        "created": created,
        "json_metadata": "{}",
        "category": "test",
        "community": "",
        "url": f"/@alice/{permlink}",
    }


class CorpusTimeRetrievalTests(unittest.TestCase):
    def test_selects_posts_inside_inclusive_time_range(self):
        page = [
            make_post("newer", "2024-04-01T00:00:00"),
            make_post("end", "2024-03-31T23:59:59"),
            make_post("middle", "2024-02-15T12:00:00"),
            make_post("start", "2024-01-01T00:00:00"),
            make_post("older", "2023-12-31T23:59:59"),
        ]

        with patch(
            "app.corpus_analysis._get_post_page",
            return_value=page,
        ):
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2024-01-01T00:00:00Z",
                end_time="2024-03-31T23:59:59Z",
                page_size=20,
            )

        self.assertEqual(
            [post["title"] for post in result["posts"]],
            ["End", "Middle", "Start"],
        )
        self.assertEqual(result["posts_scanned"], 5)
        self.assertEqual(result["retrieved_posts"], 3)
        self.assertTrue(result["start_boundary_crossed"])
        self.assertFalse(result["history_exhausted"])
        self.assertTrue(result["coverage_complete"])
        self.assertTrue(result["reached_start_boundary"])
        self.assertFalse(result["scan_limit_reached"])
        self.assertFalse(result["result_limit_reached"])

    def test_paginates_and_deduplicates_cursor_post(self):
        pages = [
            [
                make_post("p4", "2024-04-01T00:00:00"),
                make_post("p3", "2024-03-01T00:00:00"),
            ],
            [
                make_post("p3", "2024-03-01T00:00:00"),
                make_post("p2", "2024-02-01T00:00:00"),
            ],
            [
                make_post("p2", "2024-02-01T00:00:00"),
                make_post("p1", "2024-01-01T00:00:00"),
            ],
            [
                make_post("p1", "2024-01-01T00:00:00"),
                make_post("old", "2023-12-01T00:00:00"),
            ],
        ]

        with patch(
            "app.corpus_analysis._get_post_page",
            side_effect=pages,
        ) as mocked:
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2024-01-01T00:00:00Z",
                end_time="2024-03-31T23:59:59Z",
                page_size=2,
            )

        self.assertEqual(
            [post["title"] for post in result["posts"]],
            ["P3", "P2", "P1"],
        )
        self.assertEqual(result["posts_scanned"], 5)
        self.assertTrue(result["start_boundary_crossed"])
        self.assertFalse(result["history_exhausted"])
        self.assertTrue(result["coverage_complete"])
        self.assertTrue(result["reached_start_boundary"])
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual(result["pages_requested"], 4)
        self.assertEqual(
            result["newest_scanned_date"],
            "2024-04-01T00:00:00",
        )
        self.assertEqual(
            result["oldest_scanned_date"],
            "2023-12-01T00:00:00",
        )
        self.assertGreaterEqual(
            result["elapsed_seconds"],
            0.0,
        )

    def test_reports_scan_limit_truncation(self):
        page = [
            make_post("p5", "2024-05-01T00:00:00"),
            make_post("p4", "2024-04-01T00:00:00"),
            make_post("p3", "2024-03-01T00:00:00"),
        ]

        with patch(
            "app.corpus_analysis._get_post_page",
            return_value=page,
        ):
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2020-01-01T00:00:00Z",
                max_scan=3,
                page_size=3,
            )

        self.assertEqual(result["posts_scanned"], 3)
        self.assertTrue(result["scan_limit_reached"])
        self.assertFalse(result["start_boundary_crossed"])
        self.assertFalse(result["history_exhausted"])
        self.assertFalse(result["coverage_complete"])
        self.assertFalse(result["reached_start_boundary"])
        self.assertFalse(result["result_limit_reached"])

    def test_reports_result_limit_truncation(self):
        page = [
            make_post("p3", "2024-03-01T00:00:00"),
            make_post("p2", "2024-02-01T00:00:00"),
            make_post("p1", "2024-01-01T00:00:00"),
        ]

        with patch(
            "app.corpus_analysis._get_post_page",
            return_value=page,
        ):
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2024-01-01T00:00:00Z",
                max_results=2,
                page_size=3,
            )

        self.assertEqual(
            [post["title"] for post in result["posts"]],
            ["P3", "P2"],
        )
        self.assertTrue(result["result_limit_reached"])
        self.assertFalse(result["start_boundary_crossed"])
        self.assertFalse(result["history_exhausted"])
        self.assertFalse(result["coverage_complete"])
        self.assertFalse(result["reached_start_boundary"])

    def test_uses_safe_cursor_checkpoint_as_start_position(self):
        cursor_store = Mock()
        cursor_store.find_checkpoint.return_value = {
            "account": "alice",
            "cursor_author": "alice",
            "cursor_permlink": "checkpoint-2019",
            "cursor_created": "2019-01-05T00:00:00",
        }

        page = [
            make_post(
                "checkpoint-2019",
                "2019-01-05T00:00:00",
            ),
            make_post(
                "late-2018",
                "2018-12-20T00:00:00",
            ),
            make_post(
                "early-2018",
                "2018-01-05T00:00:00",
            ),
            make_post(
                "older",
                "2017-12-31T00:00:00",
            ),
        ]

        with patch(
            "app.corpus_analysis._get_post_page",
            return_value=page,
        ) as mocked:
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2018-01-01T00:00:00Z",
                end_time="2018-12-31T23:59:59Z",
                page_size=20,
                cursor_store=cursor_store,
            )

        cursor_store.find_checkpoint.assert_called_once_with(
            account="alice",
            target_end_time="2018-12-31T23:59:59+00:00",
        )

        first_call = mocked.call_args_list[0]

        self.assertEqual(
            first_call.kwargs["start_author"],
            "alice",
        )
        self.assertEqual(
            first_call.kwargs["start_permlink"],
            "checkpoint-2019",
        )

        self.assertEqual(result["pages_requested"], 1)
        self.assertEqual(result["posts_scanned"], 4)
        self.assertEqual(result["retrieved_posts"], 2)
        self.assertTrue(result["coverage_complete"])

    def test_reports_page_level_retrieval_progress(self):
        pages = [
            [
                make_post("p4", "2024-04-01T00:00:00"),
                make_post("p3", "2024-03-01T00:00:00"),
            ],
            [
                make_post("p3", "2024-03-01T00:00:00"),
                make_post("p2", "2024-02-01T00:00:00"),
            ],
            [
                make_post("p2", "2024-02-01T00:00:00"),
                make_post("old", "2023-12-01T00:00:00"),
            ],
        ]
        progress = Mock()

        with patch(
            "app.corpus_analysis._get_post_page",
            side_effect=pages,
        ):
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2024-01-01T00:00:00Z",
                end_time="2024-12-31T23:59:59Z",
                max_scan=10,
                page_size=2,
                progress=progress,
            )

        self.assertTrue(result["coverage_complete"])

        progress.assert_any_call(
            "retrieving",
            2,
            10,
        )
        progress.assert_any_call(
            "retrieving",
            3,
            10,
        )
        progress.assert_any_call(
            "retrieving",
            4,
            10,
        )

        self.assertGreaterEqual(
            progress.call_count,
            3,
        )

    def test_saves_page_cursor_checkpoints(self):
        pages = [
            [
                make_post("p4", "2024-04-01T00:00:00"),
                make_post("p3", "2024-03-01T00:00:00"),
            ],
            [
                make_post("p3", "2024-03-01T00:00:00"),
                make_post("p2", "2024-02-01T00:00:00"),
            ],
            [
                make_post("p2", "2024-02-01T00:00:00"),
                make_post("old", "2023-12-01T00:00:00"),
            ],
        ]
        cursor_store = Mock()

        with patch(
            "app.corpus_analysis._get_post_page",
            side_effect=pages,
        ):
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2024-01-01T00:00:00Z",
                end_time="2024-12-31T23:59:59Z",
                page_size=2,
                cursor_store=cursor_store,
            )

        self.assertTrue(result["coverage_complete"])
        self.assertEqual(
            cursor_store.save_checkpoint.call_count,
            3,
        )
        cursor_store.save_checkpoint.assert_any_call(
            account="alice",
            cursor_author="alice",
            cursor_permlink="p3",
            cursor_created="2024-03-01T00:00:00",
        )
        cursor_store.save_checkpoint.assert_any_call(
            account="alice",
            cursor_author="alice",
            cursor_permlink="p2",
            cursor_created="2024-02-01T00:00:00",
        )
        cursor_store.save_checkpoint.assert_any_call(
            account="alice",
            cursor_author="alice",
            cursor_permlink="old",
            cursor_created="2023-12-01T00:00:00",
        )

    def test_result_limit_continues_scanning_for_coverage(self):
        page = [
            make_post("p4", "2024-04-01T00:00:00"),
            make_post("p3", "2024-03-01T00:00:00"),
            make_post("p2", "2024-02-01T00:00:00"),
            make_post("p1", "2024-01-01T00:00:00"),
            make_post("older", "2023-12-01T00:00:00"),
        ]

        with patch(
            "app.corpus_analysis._get_post_page",
            return_value=page,
        ):
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2024-01-01T00:00:00Z",
                end_time="2024-12-31T23:59:59Z",
                max_results=2,
                page_size=5,
            )

        self.assertEqual(result["retrieved_posts"], 2)
        self.assertEqual(
            [post["title"] for post in result["posts"]],
            ["P4", "P3"],
        )
        self.assertEqual(result["posts_scanned"], 5)
        self.assertTrue(result["result_limit_reached"])
        self.assertTrue(result["start_boundary_crossed"])
        self.assertTrue(result["coverage_complete"])
        self.assertFalse(result["scan_limit_reached"])
        self.assertEqual(
            result["oldest_scanned_date"],
            "2023-12-01T00:00:00",
        )

    def test_rejects_reversed_time_range(self):
        with self.assertRaisesRegex(
            ValueError,
            "start_time must be earlier",
        ):
            fetch_account_posts_by_time(
                "alice",
                start_time="2024-04-01T00:00:00Z",
                end_time="2024-03-01T00:00:00Z",
            )

    def test_rejects_invalid_timestamp(self):
        with self.assertRaisesRegex(
            ValueError,
            "ISO-8601",
        ):
            fetch_account_posts_by_time(
                "alice",
                start_time="not-a-date",
            )


    def test_reports_history_exhaustion_as_complete_coverage(self):
        page = [
            make_post("only", "2024-03-01T00:00:00"),
        ]

        with patch(
            "app.corpus_analysis._get_post_page",
            return_value=page,
        ):
            result = fetch_account_posts_by_time(
                "alice",
                start_time="2020-01-01T00:00:00Z",
                page_size=20,
            )

        self.assertEqual(result["retrieved_posts"], 1)
        self.assertFalse(result["start_boundary_crossed"])
        self.assertTrue(result["history_exhausted"])
        self.assertTrue(result["coverage_complete"])
        self.assertTrue(result["reached_start_boundary"])
        self.assertFalse(result["scan_limit_reached"])
        self.assertFalse(result["result_limit_reached"])


if __name__ == "__main__":
    unittest.main()
