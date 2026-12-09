import asyncio
import os
import time

import discord
from discord import app_commands

from app.main import answer_question
from app.question_activity import record_question_event
from app.question_gate import question_gate


DISCORD_MESSAGE_LIMIT = 1900
DISCORD_TOKEN_ENV = "ASKHIVE_DISCORD_TOKEN"


def build_session_id(
    user_id,
    channel_id=None,
    guild_id=None,
):
    """
    Build a stable Ask Hive session identifier for Discord.

    Sessions are intentionally namespaced so Discord context can never
    collide with website/browser session identifiers.
    """

    user_id = str(user_id)

    if guild_id is not None and channel_id is not None:
        return (
            f"discord_g{guild_id}_c{channel_id}_u{user_id}"
        )

    if channel_id is not None:
        return f"discord_c{channel_id}_u{user_id}"

    return f"discord_u{user_id}"


def split_discord_message(
    text,
    limit=DISCORD_MESSAGE_LIMIT,
):
    """
    Split an Ask Hive response into Discord-safe message chunks.

    Prefer paragraph and line boundaries, then fall back to a hard split.
    """

    text = str(text or "").strip()

    if not text:
        return ["Ask Hive did not return an answer."]

    limit = max(100, int(limit))

    if len(text) <= limit:
        return [text]

    chunks = []
    remaining = text

    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break

        window = remaining[:limit]

        split_at = window.rfind("\n\n")

        if split_at < limit // 2:
            split_at = window.rfind("\n")

        if split_at < limit // 2:
            split_at = window.rfind(" ")

        if split_at < limit // 2:
            split_at = limit

        chunk = remaining[:split_at].strip()

        if not chunk:
            chunk = remaining[:limit]
            split_at = limit

        chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    return chunks


def answer_discord_question(
    question,
    *,
    user_id,
    channel_id=None,
    guild_id=None,
):
    """
    Adapt Discord identity/context to the shared Ask Hive engine.
    """

    session_id = build_session_id(
        user_id=user_id,
        channel_id=channel_id,
        guild_id=guild_id,
    )

    result = answer_question(
        question,
        session_id=session_id,
        progress_id=None,
    )

    if not isinstance(result, dict):
        return {
            "status": "error",
            "grounded": False,
            "answer": (
                "Ask Hive returned an unexpected response."
            ),
        }

    answer = str(result.get("answer") or "").strip()

    if not answer:
        answer = "Ask Hive did not return an answer."

    return {
        **result,
        "answer": answer,
    }


async def ask_command(
    interaction,
    question,
):
    """
    Handle the Discord /ask command.

    The synchronous Ask Hive engine runs in a worker thread so long-running
    retrieval or local-model work does not block the Discord event loop.
    """

    await interaction.response.defer()

    requester = f"user:{interaction.user.id}"
    question_lease = question_gate.acquire()

    if question_lease is None:
        record_question_event(
            "discord",
            "busy",
            requester=requester,
            status="server_busy",
        )
        await interaction.followup.send(
            (
                "Ask Hive is already answering another question. "
                "Please try again shortly."
            ),
            suppress_embeds=True,
        )
        return

    started_at = time.monotonic()
    record_question_event(
        "discord",
        "started",
        requester=requester,
    )

    try:
        result = await asyncio.to_thread(
            answer_discord_question,
            question,
            user_id=interaction.user.id,
            channel_id=interaction.channel_id,
            guild_id=interaction.guild_id,
        )

        record_question_event(
            "discord",
            "completed",
            requester=requester,
            duration=time.monotonic() - started_at,
            status=result.get("status", "unknown"),
        )

        chunks = split_discord_message(
            result.get("answer")
        )

        for chunk in chunks:
            await interaction.followup.send(
                chunk,
                suppress_embeds=True,
            )

    except Exception:
        record_question_event(
            "discord",
            "error",
            requester=requester,
            duration=time.monotonic() - started_at,
            status="exception",
        )
        await interaction.followup.send(
            (
                "Ask Hive encountered an unexpected error "
                "while answering that question."
            ),
            suppress_embeds=True,
        )

    finally:
        question_gate.release(question_lease)


class AskHiveDiscordClient(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()

        super().__init__(intents=intents)

        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self):
        await self.tree.sync()

    async def on_ready(self):
        print(
            f"Ask Hive Discord connected as {self.user}"
        )


client = AskHiveDiscordClient()


@client.tree.command(
    name="ask",
    description="Ask a question using Ask Hive.",
)
@app_commands.describe(
    question="The question you want to ask Ask Hive.",
)
async def ask(
    interaction: discord.Interaction,
    question: str,
):
    await ask_command(
        interaction,
        question,
    )


def get_bot_token():
    token = os.environ.get(DISCORD_TOKEN_ENV, "").strip()

    if not token:
        raise RuntimeError(
            f"{DISCORD_TOKEN_ENV} is not configured."
        )

    return token


def run():
    client.run(
        get_bot_token(),
        log_handler=None,
    )


if __name__ == "__main__":
    run()
