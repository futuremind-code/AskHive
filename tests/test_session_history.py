import unittest
from unittest.mock import patch

import app.main as main


class SessionHistoryTests(unittest.TestCase):
    def setUp(self):
        with main._sessions_lock:
            main._sessions.clear()

    def tearDown(self):
        with main._sessions_lock:
            main._sessions.clear()

    def test_no_session_id_has_no_memory(self):
        main.append_session_turn(
            None,
            "Hello",
            "Hi there",
        )

        self.assertEqual(
            main.get_session_history(None),
            [],
        )

    def test_session_stores_complete_turn(self):
        session_id = "session_history_0001"

        main.append_session_turn(
            session_id,
            "Hello",
            "Hi there",
        )

        self.assertEqual(
            main.get_session_history(session_id),
            [
                {
                    "role": "user",
                    "content": "Hello",
                },
                {
                    "role": "assistant",
                    "content": "Hi there",
                },
            ],
        )

    def test_sessions_are_isolated(self):
        first = "session_history_0001"
        second = "session_history_0002"

        main.append_session_turn(
            first,
            "First question",
            "First answer",
        )
        main.append_session_turn(
            second,
            "Second question",
            "Second answer",
        )

        first_history = main.get_session_history(first)
        second_history = main.get_session_history(second)

        self.assertEqual(
            first_history[0]["content"],
            "First question",
        )
        self.assertEqual(
            second_history[0]["content"],
            "Second question",
        )

    def test_history_is_bounded_to_complete_turns(self):
        session_id = "session_history_0001"

        for index in range(
            main.MAX_HISTORY_TURNS + 2
        ):
            main.append_session_turn(
                session_id,
                f"user-{index}",
                f"assistant-{index}",
            )

        history = main.get_session_history(session_id)

        self.assertEqual(
            len(history),
            main.MAX_HISTORY_TURNS * 2,
        )
        self.assertEqual(
            history[0],
            {
                "role": "user",
                "content": "user-2",
            },
        )
        self.assertEqual(
            history[1],
            {
                "role": "assistant",
                "content": "assistant-2",
            },
        )

    def test_account_update_preserves_history(self):
        session_id = "session_history_0001"

        main.append_session_turn(
            session_id,
            "Tell me about Hive",
            "Hive is a blockchain.",
        )

        main.set_session_account(
            session_id,
            "futuremind",
        )

        self.assertEqual(
            main.get_session_account(session_id),
            "futuremind",
        )
        self.assertEqual(
            main.get_session_history(session_id),
            [
                {
                    "role": "user",
                    "content": "Tell me about Hive",
                },
                {
                    "role": "assistant",
                    "content": "Hive is a blockchain.",
                },
            ],
        )

    def test_get_history_returns_defensive_copy(self):
        session_id = "session_history_0001"

        main.append_session_turn(
            session_id,
            "Original",
            "Answer",
        )

        history = main.get_session_history(session_id)
        history[0]["content"] = "Changed"

        fresh = main.get_session_history(session_id)

        self.assertEqual(
            fresh[0]["content"],
            "Original",
        )

    def test_expired_session_history_is_pruned(self):
        session_id = "session_history_0001"

        with patch(
            "app.main.time.time",
            return_value=1000.0,
        ):
            main.append_session_turn(
                session_id,
                "Old question",
                "Old answer",
            )

        expired_time = (
            1000.0
            + main.SESSION_TTL_SECONDS
            + 1
        )

        with patch(
            "app.main.time.time",
            return_value=expired_time,
        ):
            history = main.get_session_history(
                session_id
            )

        self.assertEqual(history, [])

    def test_account_created_first_then_history_survives(self):
        session_id = "session_history_0001"

        main.set_session_account(
            session_id,
            "futuremind",
        )

        main.append_session_turn(
            session_id,
            "What did they write?",
            "They wrote about Ask Hive.",
        )

        self.assertEqual(
            main.get_session_account(session_id),
            "futuremind",
        )
        self.assertEqual(
            len(main.get_session_history(session_id)),
            2,
        )


if __name__ == "__main__":
    unittest.main()
