import io
import unittest
from contextlib import redirect_stdout

from tools.live_monitor import (
    create_state,
    process_activity_entry,
)


class LiveMonitorActivityTests(unittest.TestCase):
    def capture_event(self, entry):
        state = create_state()
        output = io.StringIO()

        with redirect_stdout(output):
            process_activity_entry(entry, state)

        return output.getvalue(), state

    def test_web_question_started_is_identified(self):
        output, state = self.capture_event(
            {
                "ts": 1765256400.0,
                "source": "web",
                "event": "started",
                "requester": "203.0.113.10",
            }
        )

        self.assertIn("[WEB QUESTION]", output)
        self.assertIn("203.0.113.10", output)
        self.assertEqual(state["web_questions"], 1)

    def test_discord_question_started_is_identified(self):
        output, state = self.capture_event(
            {
                "ts": 1765256400.0,
                "source": "discord",
                "event": "started",
                "requester": "user:111",
            }
        )

        self.assertIn("[DISCORD QUESTION]", output)
        self.assertIn("user:111", output)
        self.assertEqual(state["discord_questions"], 1)

    def test_completed_event_includes_duration(self):
        output, state = self.capture_event(
            {
                "ts": 1765256400.0,
                "source": "discord",
                "event": "completed",
                "requester": "user:111",
                "duration": 2.345,
                "status": "ok",
            }
        )

        self.assertIn("[DISCORD DONE]", output)
        self.assertIn("reasoned=2.35s", output)
        self.assertIn("status=ok", output)
        self.assertEqual(state["completed"], 1)

    def test_busy_event_is_counted(self):
        output, state = self.capture_event(
            {
                "ts": 1765256400.0,
                "source": "web",
                "event": "busy",
                "requester": "203.0.113.10",
                "status": "server_busy",
            }
        )

        self.assertIn("[WEB BUSY]", output)
        self.assertEqual(state["busy"], 1)

    def test_question_and_answer_fields_are_never_displayed(self):
        output, _ = self.capture_event(
            {
                "ts": 1765256400.0,
                "source": "discord",
                "event": "started",
                "requester": "user:111",
                "question": "PRIVATE QUESTION BODY",
                "answer": "PRIVATE ANSWER BODY",
            }
        )

        self.assertNotIn("PRIVATE QUESTION BODY", output)
        self.assertNotIn("PRIVATE ANSWER BODY", output)

    def test_unknown_activity_is_ignored(self):
        output, state = self.capture_event(
            {
                "source": "unknown",
                "event": "started",
                "requester": "someone",
            }
        )

        self.assertEqual(output, "")
        self.assertEqual(state["web_questions"], 0)
        self.assertEqual(state["discord_questions"], 0)


if __name__ == "__main__":
    unittest.main()
