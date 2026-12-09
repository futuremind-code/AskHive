import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.question_activity import record_question_event


class QuestionActivityTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.log_path = (
            Path(self.temp_directory.name)
            / "question_activity.jsonl"
        )

    def tearDown(self):
        self.temp_directory.cleanup()

    def read_entries(self):
        return [
            json.loads(line)
            for line in self.log_path.read_text().splitlines()
        ]

    def test_records_privacy_safe_web_event(self):
        with patch(
            "app.question_activity.DEFAULT_ACTIVITY_LOG",
            str(self.log_path),
        ):
            record_question_event(
                "web",
                "completed",
                requester="203.0.113.10",
                duration=1.23456,
                status="ok",
            )

        entries = self.read_entries()

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["source"], "web")
        self.assertEqual(entries[0]["event"], "completed")
        self.assertEqual(entries[0]["requester"], "203.0.113.10")
        self.assertEqual(entries[0]["duration"], 1.235)
        self.assertEqual(entries[0]["status"], "ok")

        serialized = self.log_path.read_text()
        self.assertNotIn("question", serialized)
        self.assertNotIn("answer", serialized)

    def test_records_discord_busy_event(self):
        with patch(
            "app.question_activity.DEFAULT_ACTIVITY_LOG",
            str(self.log_path),
        ):
            record_question_event(
                "discord",
                "busy",
                requester="user:111",
            )

        entry = self.read_entries()[0]

        self.assertEqual(entry["source"], "discord")
        self.assertEqual(entry["event"], "busy")
        self.assertEqual(entry["requester"], "user:111")

    def test_rejects_unknown_source(self):
        with patch(
            "app.question_activity.DEFAULT_ACTIVITY_LOG",
            str(self.log_path),
        ):
            with self.assertRaises(ValueError):
                record_question_event(
                    "email",
                    "started",
                )

    def test_rejects_unknown_event(self):
        with patch(
            "app.question_activity.DEFAULT_ACTIVITY_LOG",
            str(self.log_path),
        ):
            with self.assertRaises(ValueError):
                record_question_event(
                    "web",
                    "question body",
                )


if __name__ == "__main__":
    unittest.main()
