import unittest
from unittest.mock import patch

from app.progress_state import ProgressStore


class ProgressStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = ProgressStore(
            ttl_seconds=60,
            max_entries=100,
        )

    def test_creates_privacy_safe_pending_state(self):
        with patch(
            "app.progress_state.time.time",
            return_value=1000.0,
        ):
            state = self.store.create("progress_test_0001")

        self.assertEqual(
            state,
            {
                "progress_id": "progress_test_0001",
                "status": "pending",
                "stage": "waiting",
                "current": 0,
                "total": 0,
                "percent": 0,
                "updated_at": 1000.0,
            },
        )

    def test_updates_stage_and_calculates_percentage(self):
        self.store.create("progress_test_0001")

        state = self.store.update(
            "progress_test_0001",
            stage="analyzing",
            current=3,
            total=10,
        )

        self.assertEqual(state["status"], "active")
        self.assertEqual(state["stage"], "analyzing")
        self.assertEqual(state["current"], 3)
        self.assertEqual(state["total"], 10)
        self.assertEqual(state["percent"], 66)

    def test_percentage_is_clamped(self):
        self.store.create("progress_test_0001")

        state = self.store.update(
            "progress_test_0001",
            stage="retrieving",
            current=120,
            total=100,
        )

        self.assertEqual(state["percent"], 55)

    def test_retrieving_uses_overall_stage_range(self):
        self.store.create("progress_test_0001")

        start = self.store.update(
            "progress_test_0001",
            stage="retrieving",
            current=0,
            total=100,
        )
        midpoint = self.store.update(
            "progress_test_0001",
            stage="retrieving",
            current=50,
            total=100,
        )
        end = self.store.update(
            "progress_test_0001",
            stage="retrieving",
            current=100,
            total=100,
        )

        self.assertEqual(start["percent"], 5)
        self.assertEqual(midpoint["percent"], 30)
        self.assertEqual(end["percent"], 55)

    def test_analyzing_uses_overall_stage_range(self):
        self.store.create("progress_test_0001")

        start = self.store.update(
            "progress_test_0001",
            stage="analyzing",
            current=0,
            total=10,
        )
        end = self.store.update(
            "progress_test_0001",
            stage="analyzing",
            current=10,
            total=10,
        )

        self.assertEqual(start["percent"], 55)
        self.assertEqual(end["percent"], 90)

    def test_synthesizing_stays_below_complete(self):
        self.store.create("progress_test_0001")

        state = self.store.update(
            "progress_test_0001",
            stage="synthesizing",
            current=1,
            total=1,
        )

        self.assertEqual(state["percent"], 99)

    def test_marks_request_complete(self):
        self.store.create("progress_test_0001")

        state = self.store.complete(
            "progress_test_0001"
        )

        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["stage"], "complete")
        self.assertEqual(state["percent"], 100)

    def test_marks_request_failed_without_storing_error_text(self):
        self.store.create("progress_test_0001")

        state = self.store.fail(
            "progress_test_0001"
        )

        self.assertEqual(state["status"], "error")
        self.assertEqual(state["stage"], "error")
        self.assertNotIn("message", state)
        self.assertNotIn("error", state)

    def test_get_returns_defensive_copy(self):
        self.store.create("progress_test_0001")

        state = self.store.get("progress_test_0001")
        state["stage"] = "changed"

        fresh = self.store.get("progress_test_0001")

        self.assertEqual(fresh["stage"], "waiting")

    def test_expired_state_is_removed(self):
        with patch(
            "app.progress_state.time.time",
            return_value=1000.0,
        ):
            self.store.create("progress_test_0001")

        with patch(
            "app.progress_state.time.time",
            return_value=1061.0,
        ):
            state = self.store.get("progress_test_0001")

        self.assertIsNone(state)

    def test_rejects_invalid_progress_id(self):
        with self.assertRaisesRegex(
            ValueError,
            "invalid progress ID",
        ):
            self.store.create("bad id with spaces")


if __name__ == "__main__":
    unittest.main()
