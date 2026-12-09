import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

from discord_bot.bot import (
    DISCORD_TOKEN_ENV,
    answer_discord_question,
    ask_command,
    build_session_id,
    get_bot_token,
    split_discord_message,
)


class FakeUser:
    def __init__(self, user_id):
        self.id = user_id


class FakeInteraction:
    def __init__(
        self,
        user_id=111,
        channel_id=222,
        guild_id=333,
    ):
        self.user = FakeUser(user_id)
        self.channel_id = channel_id
        self.guild_id = guild_id
        self.response = AsyncMock()
        self.followup = AsyncMock()


class DiscordBotAdapterTests(unittest.TestCase):
    def setUp(self):
        self.activity_patcher = patch(
            "discord_bot.bot.record_question_event"
        )
        self.activity = self.activity_patcher.start()
        self.addCleanup(self.activity_patcher.stop)

    def test_builds_namespaced_guild_session_id(self):
        result = build_session_id(
            user_id=111,
            channel_id=222,
            guild_id=333,
        )

        self.assertEqual(
            result,
            "discord_g333_c222_u111",
        )

    def test_builds_namespaced_dm_session_id(self):
        result = build_session_id(
            user_id=111,
            channel_id=222,
            guild_id=None,
        )

        self.assertEqual(
            result,
            "discord_c222_u111",
        )

    @patch("discord_bot.bot.answer_question")
    def test_adapter_calls_shared_ask_hive_engine(
        self,
        answer,
    ):
        answer.return_value = {
            "status": "ok",
            "grounded": True,
            "retrieval_type": "account_comments",
            "answer": "Grounded Ask Hive answer.",
        }

        result = answer_discord_question(
            "What comments has @futuremind made recently?",
            user_id=111,
            channel_id=222,
            guild_id=333,
        )

        answer.assert_called_once_with(
            "What comments has @futuremind made recently?",
            session_id="discord_g333_c222_u111",
            progress_id=None,
        )

        self.assertEqual(
            result["answer"],
            "Grounded Ask Hive answer.",
        )
        self.assertTrue(result["grounded"])

    def test_short_response_remains_one_message(self):
        self.assertEqual(
            split_discord_message("Short answer."),
            ["Short answer."],
        )

    def test_long_response_is_split(self):
        text = "\n\n".join(
            f"Paragraph {i}: " + ("x" * 500)
            for i in range(1, 8)
        )

        chunks = split_discord_message(
            text,
            limit=1000,
        )

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:
            self.assertLessEqual(
                len(chunk),
                1000,
            )

    def test_empty_response_is_safe(self):
        self.assertEqual(
            split_discord_message(""),
            ["Ask Hive did not return an answer."],
        )

    def test_token_is_loaded_from_environment(self):
        with patch.dict(
            os.environ,
            {DISCORD_TOKEN_ENV: "test-token"},
            clear=False,
        ):
            self.assertEqual(
                get_bot_token(),
                "test-token",
            )

    def test_missing_token_fails_closed(self):
        with patch.dict(
            os.environ,
            {},
            clear=True,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                DISCORD_TOKEN_ENV,
            ):
                get_bot_token()

    @patch("discord_bot.bot.answer_discord_question")
    def test_slash_command_defers_then_sends_answer(
        self,
        answer,
    ):
        answer.return_value = {
            "status": "ok",
            "grounded": True,
            "answer": "Discord Ask Hive answer.",
        }

        interaction = FakeInteraction()

        asyncio.run(
            ask_command(
                interaction,
                "Explain Hive Resource Credits.",
            )
        )

        interaction.response.defer.assert_awaited_once()

        answer.assert_called_once_with(
            "Explain Hive Resource Credits.",
            user_id=111,
            channel_id=222,
            guild_id=333,
        )

        interaction.followup.send.assert_awaited_once_with(
            "Discord Ask Hive answer.",
            suppress_embeds=True,
        )

    @patch("discord_bot.bot.answer_discord_question")
    def test_slash_command_sends_controlled_error(
        self,
        answer,
    ):
        answer.side_effect = RuntimeError("boom")

        interaction = FakeInteraction()

        asyncio.run(
            ask_command(
                interaction,
                "Question",
            )
        )

        interaction.response.defer.assert_awaited_once()

        interaction.followup.send.assert_awaited_once_with(
            (
                "Ask Hive encountered an unexpected error "
                "while answering that question."
            ),
            suppress_embeds=True,
        )

    @patch("discord_bot.bot.answer_discord_question")
    @patch("discord_bot.bot.question_gate")
    def test_busy_gate_rejects_second_discord_question(
        self,
        gate,
        answer,
    ):
        gate.acquire.return_value = None
        interaction = FakeInteraction()

        asyncio.run(
            ask_command(
                interaction,
                "Question that must not reach the engine",
            )
        )

        interaction.response.defer.assert_awaited_once()
        answer.assert_not_called()
        gate.release.assert_not_called()
        interaction.followup.send.assert_awaited_once_with(
            (
                "Ask Hive is busy answering another question. "
                "Please try again shortly."
            ),
            suppress_embeds=True,
        )

    @patch("discord_bot.bot.answer_discord_question")
    @patch("discord_bot.bot.question_gate")
    def test_discord_gate_is_released_after_success(
        self,
        gate,
        answer,
    ):
        lease = object()
        gate.acquire.return_value = lease
        answer.return_value = {
            "status": "ok",
            "grounded": True,
            "answer": "Protected answer.",
        }

        interaction = FakeInteraction()

        asyncio.run(
            ask_command(
                interaction,
                "Protected question",
            )
        )

        gate.acquire.assert_called_once_with()
        gate.release.assert_called_once_with(lease)
        answer.assert_called_once()

    @patch("discord_bot.bot.answer_discord_question")
    @patch("discord_bot.bot.question_gate")
    def test_discord_gate_is_released_after_error(
        self,
        gate,
        answer,
    ):
        lease = object()
        gate.acquire.return_value = lease
        answer.side_effect = RuntimeError("boom")

        interaction = FakeInteraction()

        asyncio.run(
            ask_command(
                interaction,
                "Failing protected question",
            )
        )

        gate.release.assert_called_once_with(lease)


if __name__ == "__main__":
    unittest.main()
