from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass


PROGRAMMER = "futuremind"


@dataclass(frozen=True)
class AskHiveUpdate:
    id: str
    title: str
    summary: str
    details: str


ASK_HIVE_UPDATES = (
    AskHiveUpdate(
        id="web-research",
        title="Smarter web research",
        summary=(
            "Ask Hive can recognize when a question needs "
            "current web information and search automatically."
        ),
        details=(
            "Current-information requests can be routed through "
            "Ask Hive's web research path automatically. The "
            "retrieval system gathers a larger candidate pool "
            "before selecting evidence for the final answer."
        ),
    ),
    AskHiveUpdate(
        id="source-quality",
        title="Better source selection",
        summary=(
            "Web research now favors recent, higher-quality "
            "sources before generating an answer."
        ),
        details=(
            "Ask Hive retrieves up to 10 web candidates, removes "
            "blocked low-quality source types, ranks the remaining "
            "evidence using recency, source quality, and search "
            "relevance, then sends the best 5 sources to synthesis."
        ),
    ),
    AskHiveUpdate(
        id="citation-fidelity",
        title="Grounded web citations",
        summary=(
            "Web-grounded factual answers now include inline "
            "citations and a source list."
        ),
        details=(
            "Ask Hive validates web citation numbers against the "
            "retrieved evidence, requires citation coverage on "
            "substantive factual lines, permits one correction "
            "attempt, and can deterministically remove remaining "
            "uncited factual lines before presenting the answer."
        ),
    ),
    AskHiveUpdate(
        id="hive-comments",
        title="Better Hive post and comment handling",
        summary=(
            "Ask Hive better distinguishes a user's own posts "
            "from comments and replies on other Hive content."
        ),
        details=(
            "Comment retrieval and presentation preserve comment "
            "relationships so Ask Hive can distinguish direct "
            "replies, nested replies, and authored posts without "
            "treating every Hive posting operation as the same "
            "kind of content."
        ),
    ),
    AskHiveUpdate(
        id="historical-research",
        title="Improved historical Hive research",
        summary=(
            "Ask Hive can perform broader account-history and "
            "timeframe research across Hive posts."
        ),
        details=(
            "Account research supports timeframe retrieval, "
            "semantic timeframe searches, corpus analysis, "
            "coverage tracking, and bounded historical scanning."
        ),
    ),
    AskHiveUpdate(
        id="discord",
        title="Discord support",
        summary=(
            "Ask Hive can answer questions through Discord using "
            "the same core question engine as the website."
        ),
        details=(
            "The Discord /ask adapter uses the shared "
            "answer_question boundary, with Discord-specific "
            "session identifiers and safe response splitting."
        ),
    ),
)


PROGRAMMER_PATTERNS = (
    re.compile(
        r"\bwho (?:is|was) (?:your|ask hive'?s) "
        r"(?:programmer|developer|creator)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwho (?:programmed|developed|created|built|made) "
        r"(?:you|ask hive)\b",
        re.IGNORECASE,
    ),
)


UPDATE_PATTERNS = (
    re.compile(
        r"\b(?:recent|latest|new) updates?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recent|latest|new) "
        r"(?:ask hive'?s? )?updates?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat'?s new (?:with|in|for) ask hive\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat (?:has|have) (?:you|ask hive) "
        r"(?:improved|changed|added)\b",
        re.IGNORECASE,
    ),
)


DETAIL_PATTERNS = (
    re.compile(
        r"\b(?:more detail|more details|detailed|details|"
        r"explain more|tell me more)\b",
        re.IGNORECASE,
    ),
)


def is_programmer_question(message: str) -> bool:
    if not isinstance(message, str):
        return False

    message = message.strip()

    if not message:
        return False

    return any(
        pattern.search(message)
        for pattern in PROGRAMMER_PATTERNS
    )


def programmer_answer() -> str:
    return f"My programmer is {PROGRAMMER}."


def is_updates_question(message: str) -> bool:
    if not isinstance(message, str):
        return False

    message = message.strip()

    if not message:
        return False

    return any(
        pattern.search(message)
        for pattern in UPDATE_PATTERNS
    )


def wants_update_details(message: str) -> bool:
    if not isinstance(message, str):
        return False

    return any(
        pattern.search(message)
        for pattern in DETAIL_PATTERNS
    )


def list_recent_updates() -> tuple[AskHiveUpdate, ...]:
    return tuple(
        deepcopy(update)
        for update in ASK_HIVE_UPDATES
    )


def find_update(message: str) -> AskHiveUpdate | None:
    if not isinstance(message, str):
        return None

    normalized = message.lower()

    aliases = {
        "web-research": (
            "web",
            "search",
            "research",
            "internet",
        ),
        "source-quality": (
            "source",
            "sources",
            "quality",
            "ranking",
            "recency",
        ),
        "citation-fidelity": (
            "citation",
            "citations",
            "grounding",
            "fidelity",
        ),
        "hive-comments": (
            "comment",
            "comments",
            "reply",
            "replies",
        ),
        "historical-research": (
            "history",
            "historical",
            "timeframe",
            "corpus",
        ),
        "discord": (
            "discord",
        ),
    }

    best_match = None
    best_score = 0

    for update in ASK_HIVE_UPDATES:
        score = sum(
            1
            for alias in aliases.get(update.id, ())
            if re.search(
                rf"\b{re.escape(alias)}\b",
                normalized,
            )
        )

        if score > best_score:
            best_match = update
            best_score = score

    if best_score == 0:
        return None

    return deepcopy(best_match)


def render_recent_updates() -> str:
    lines = [
        "Here are some of my recent improvements:",
        "",
    ]

    for update in ASK_HIVE_UPDATES:
        lines.append(
            f"- **{update.title}**: {update.summary}"
        )

    lines.extend(
        [
            "",
            (
                "If you'd like, ask me for more detail about "
                "any of these improvements."
            ),
        ]
    )

    return "\n".join(lines)


def render_update_details(
    update: AskHiveUpdate,
) -> str:
    return (
        f"**{update.title}**\n\n"
        f"{update.details}"
    )
