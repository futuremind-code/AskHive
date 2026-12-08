import tempfile
import unittest
from pathlib import Path

from app.historical_cursor_cache import HistoricalCursorStore


class HistoricalCursorStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = (
            Path(self.tempdir.name)
            / "historical_cursors.sqlite3"
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_selects_closest_safe_cursor_newer_than_target(self):
        store = HistoricalCursorStore(self.db_path)

        store.save_checkpoint(
            account="alice",
            cursor_author="alice",
            cursor_permlink="checkpoint-2021",
            cursor_created="2021-01-05T00:00:00",
        )
        store.save_checkpoint(
            account="alice",
            cursor_author="alice",
            cursor_permlink="checkpoint-2019",
            cursor_created="2019-01-05T00:00:00",
        )
        store.save_checkpoint(
            account="alice",
            cursor_author="alice",
            cursor_permlink="inside-2018",
            cursor_created="2018-12-15T00:00:00",
        )

        checkpoint = store.find_checkpoint(
            account="alice",
            target_end_time="2018-12-31T23:59:59Z",
        )

        self.assertEqual(
            checkpoint["cursor_permlink"],
            "checkpoint-2019",
        )
        self.assertEqual(
            checkpoint["cursor_created"],
            "2019-01-05T00:00:00",
        )

    def test_does_not_cross_account_boundaries(self):
        store = HistoricalCursorStore(self.db_path)

        store.save_checkpoint(
            account="alice",
            cursor_author="alice",
            cursor_permlink="alice-checkpoint",
            cursor_created="2019-01-05T00:00:00",
        )

        checkpoint = store.find_checkpoint(
            account="bob",
            target_end_time="2018-12-31T23:59:59Z",
        )

        self.assertIsNone(checkpoint)

    def test_checkpoint_survives_store_reopen(self):
        first = HistoricalCursorStore(self.db_path)

        first.save_checkpoint(
            account="alice",
            cursor_author="alice",
            cursor_permlink="persistent-checkpoint",
            cursor_created="2019-01-05T00:00:00",
        )

        second = HistoricalCursorStore(self.db_path)

        checkpoint = second.find_checkpoint(
            account="alice",
            target_end_time="2018-12-31T23:59:59Z",
        )

        self.assertEqual(
            checkpoint["cursor_permlink"],
            "persistent-checkpoint",
        )


if __name__ == "__main__":
    unittest.main()
