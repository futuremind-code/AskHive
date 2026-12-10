"""High-confidence bare Hive account candidate detection."""

import re

from app.hive import (
    HiveAccountNotFound,
    _normalize_username,
    get_account,
)


USERNAME = r"[a-z](?:[a-z0-9.-]{1,62}[a-z0-9])?"

_PATTERNS = (
    # How much/many RC does futuremind have?
    re.compile(
        rf"\b(?:how\s+(?:much|many)\s+)"
        rf"(?:resource\s+credits?|rc)\s+"
        rf"does\s+({USERNAME})\s+have\b",
        re.IGNORECASE,
    ),

    # How much of futuremind's RC is available?
    re.compile(
        rf"\bhow\s+much\s+of\s+"
        rf"({USERNAME})['’]s\s+"
        rf"(?:resource\s+credits?|rc)\b",
        re.IGNORECASE,
    ),

    # When will futuremind's RC recharge?
    re.compile(
        rf"\bwhen\s+will\s+"
        rf"({USERNAME})['’]s\s+"
        rf"(?:resource\s+credits?|rc)\s+"
        rf"(?:recharge|regenerate)\b",
        re.IGNORECASE,
    ),

    # What has futuremind posted recently?
    re.compile(
        rf"\bwhat\s+has\s+({USERNAME})\s+"
        rf"(?:posted|written)\b",
        re.IGNORECASE,
    ),

    # Tell me things futuremind is talking about in comments.
    re.compile(
        rf"\b(?:tell|show|give)\s+me\s+"
        rf"(?:some\s+)?(?:different\s+)?"
        rf"(?:things|topics)\s+"
        rf"({USERNAME})\s+is\s+"
        rf"(?:talking\s+about|discussing)\s+"
        rf"in\s+comments\b",
        re.IGNORECASE,
    ),

    # What topics is futuremind discussing in comments?
    re.compile(
        rf"\bwhat\s+(?:topics|things)\s+is\s+"
        rf"({USERNAME})\s+"
        rf"(?:talking\s+about|discussing)\s+"
        rf"in\s+comments\b",
        re.IGNORECASE,
    ),

    # Summarize futuremind's recent conversations in comments.
    re.compile(
        rf"\bsummarize\s+"
        rf"({USERNAME})['’]s\s+"
        rf"(?:recent\s+)?"
        rf"(?:conversations?|discussions?)\s+"
        rf"in\s+comments\b",
        re.IGNORECASE,
    ),

    # What has futuremind been talking to people about on Hive?
    re.compile(
        rf"\bwhat\s+(?:are\s+some\s+things\s+)?"
        rf"({USERNAME})\s+has\s+been\s+"
        rf"talking\s+to\s+people\b",
        re.IGNORECASE,
    ),

    # What has futuremind been talking to people about on Hive?
    re.compile(
        rf"\bwhat\s+has\s+({USERNAME})\s+"
        rf"been\s+talking\s+to\s+people\b",
        re.IGNORECASE,
    ),

    # What has futuremind been discussing with people on Hive?
    re.compile(
        rf"\bwhat\s+has\s+({USERNAME})\s+been\s+"
        rf"discussing\s+with\s+people\b",
        re.IGNORECASE,
    ),

    # What conversations has futuremind been having on Hive?
    re.compile(
        rf"\bwhat\s+conversations\s+has\s+"
        rf"({USERNAME})\s+been\s+having\b",
        re.IGNORECASE,
    ),

    # What comments has futuremind made?
    re.compile(
        rf"\bwhat\s+(?:comments|replies)\s+"
        rf"has\s+({USERNAME})\s+"
        rf"(?:made|written|posted)\b",
        re.IGNORECASE,
    ),

    # Show me futuremind's recent posts.
    re.compile(
        rf"\b(?:show|give)\s+me\s+"
        rf"({USERNAME})['’]s\s+"
        rf"(?:recent\s+)?"
        rf"(?:posts|comments|replies)\b",
        re.IGNORECASE,
    ),

    # Tell me about futuremind's Hive account.
    re.compile(
        rf"\b(?:tell|show|give)\s+me\s+"
        rf"(?:something\s+)?about\s+"
        rf"({USERNAME})['’]s\s+"
        rf"(?:hive\s+)?(?:account|profile)\b",
        re.IGNORECASE,
    ),
)


def detect_bare_account_candidate(message):
    """
    Detect a Hive username candidate only from high-confidence,
    account-oriented natural-language forms.

    Explicit @username syntax is intentionally handled elsewhere.
    This function performs no network lookup and does not establish
    that the candidate actually exists on Hive.
    """
    if not isinstance(message, str):
        return None

    text = message.strip()

    if not text:
        return None

    # Preserve the existing explicit-account path.
    if re.search(
        rf"(?<![a-z0-9.-])@{USERNAME}\b",
        text,
        re.IGNORECASE,
    ):
        return None

    for pattern in _PATTERNS:
        match = pattern.search(text)

        if match:
            return match.group(1).lower()

    return None


def resolve_bare_hive_account(message):
    """
    Resolve a high-confidence bare account candidate against live Hive.

    Returns the canonical lowercase account name when the candidate
    exists and the returned account identity matches. A missing,
    malformed, or mismatched account resolves to None.

    Connectivity failures intentionally propagate to the caller.
    """
    candidate = detect_bare_account_candidate(
        message
    )

    if candidate is None:
        return None

    try:
        account = get_account(candidate)
    except HiveAccountNotFound:
        return None

    if not isinstance(account, dict):
        return None

    returned_name = account.get("name")

    if not isinstance(returned_name, str):
        return None

    try:
        canonical = _normalize_username(
            returned_name
        )
    except ValueError:
        return None

    if canonical != candidate:
        return None

    return canonical

