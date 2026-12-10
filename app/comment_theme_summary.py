"""Evidence boundaries for bounded Hive comment-theme summaries."""

from __future__ import annotations

import re
from typing import Any


class CommentThemeSummaryError(ValueError):
    """Raised when a comment-theme summary violates its evidence boundary."""


_RECENT_COMMENT_THEME_PATTERN = re.compile(
    r"\b(?:"
    r"(?:talking\s+about|discussing)\s+in\s+comments|"
    r"(?:topics|things).*"
    r"(?:talking\s+about|discussing).*comments|"
    r"(?:conversations?|discussions?)\s+in\s+comments"
    r")\b",
    re.IGNORECASE,
)


_THEME_INTENT_PATTERNS = (
    re.compile(
        r"\btalking\s+to\s+people\s+about\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdiscussing\s+with\s+people\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+conversations?\s+has\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+(?:topics|things)\s+has\b.*"
        r"\b(?:discussed|talked\s+about)\b",
        re.IGNORECASE,
    ),
)


def is_comment_theme_summary_request(
    message: str,
) -> bool:
    if not isinstance(message, str):
        return False

    text = " ".join(message.strip().split())

    if not text:
        return False

    return bool(
        _RECENT_COMMENT_THEME_PATTERN.search(text)
        or any(
            pattern.search(text)
            for pattern in _THEME_INTENT_PATTERNS
        )
    )


def build_comment_theme_evidence(
    comment_packet: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(comment_packet, dict):
        raise CommentThemeSummaryError(
            "Comment evidence must be a dictionary."
        )

    if (
        comment_packet.get("retrieval_type")
        != "account_comments"
    ):
        raise CommentThemeSummaryError(
            "Theme summaries require account-comment evidence."
        )

    account = str(
        comment_packet.get("account") or ""
    ).strip()

    if not account:
        raise CommentThemeSummaryError(
            "Comment evidence must identify an account."
        )

    comments = comment_packet.get("comments")

    if not isinstance(comments, list):
        raise CommentThemeSummaryError(
            "Comment evidence must contain a comment list."
        )

    supported_comments = []

    for comment in comments:
        if not isinstance(comment, dict):
            continue

        supported_comments.append({
            "created": comment.get("created"),
            "title": comment.get("title"),
            "body_excerpt": comment.get("body_excerpt"),
            "immediate_parent_author": comment.get(
                "immediate_parent_author"
            ),
            "relationship": comment.get("relationship"),
            "url": comment.get("url"),
        })

    return {
        "source": "Hive blockchain public API",
        "retrieval_type": "account_comment_themes",
        "source_retrieval_type": "account_comments",
        "account": account,
        "scope": "bounded_recent_sample",
        "requested_comments": comment_packet.get(
            "requested_comments"
        ),
        "retrieved_comments": len(supported_comments),
        "summary_boundary": (
            "Summarize only recurring or notable topics directly "
            "supported by the supplied comment excerpts. Do not "
            "describe them as the account's complete interests, "
            "complete history, or permanent preferences."
        ),
        "required_opening": (
            "Begin by stating: Based on a bounded sample of "
            f"{len(supported_comments)} recent comments retrieved "
            "from Hive's public API..."
        ),
        "summary_rules": [
            (
                "Describe only topics directly supported by the "
                "supplied comment excerpts."
            ),
            (
                "Do not claim these topics represent the account's "
                "main, usual, permanent, or complete interests."
            ),
            (
                "Do not write an account-level personality or "
                "engagement conclusion."
            ),
            (
                "Prefer a short list of supported recent discussion "
                "themes over a broad profile of the account."
            ),
        ],
        "comments": supported_comments,
    }


def validate_comment_theme_summary(
    answer: str,
    source_evidence: dict[str, Any],
) -> str:
    if not isinstance(answer, str) or not answer.strip():
        raise CommentThemeSummaryError(
            "Theme summary cannot be empty."
        )

    if not isinstance(source_evidence, dict):
        raise CommentThemeSummaryError(
            "Source evidence must be a dictionary."
        )

    normalized = " ".join(answer.lower().split())

    has_bounded_language = (
        "bounded sample" in normalized
        or "recent sample" in normalized
    )

    has_hive_attribution = (
        "hive's public api" in normalized
        or "hive public api" in normalized
    )

    forbidden_claims = (
        "all the topics",
        "everything @" ,
        "complete history",
        "always talks about",
        "only talks about",
        "main interests are",
    )

    if not has_bounded_language:
        raise CommentThemeSummaryError(
            "Theme summary must state its bounded sample."
        )

    if not has_hive_attribution:
        raise CommentThemeSummaryError(
            "Theme summary must attribute Hive's public API."
        )

    if any(
        phrase in normalized
        for phrase in forbidden_claims
    ):
        raise CommentThemeSummaryError(
            "Theme summary makes an exhaustive claim."
        )

    return answer.strip()
