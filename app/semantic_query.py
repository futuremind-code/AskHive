import re


ACCOUNT_MENTION = re.compile(
    r"(?<![a-z0-9.-])@[a-z](?:[a-z0-9.-]{1,62}[a-z0-9])?",
    re.IGNORECASE,
)

TIME_SUFFIX = re.compile(
    r"\s+(?:"
    r"during|in|from|between|last|this"
    r")\s+"
    r"(?:"
    r"\d{4}|"
    r"[a-z]+\s+\d{4}|"
    r"[a-z]+\s+(?:through|to|and)\s+[a-z]+\s+\d{4}|"
    r"month|year"
    r")"
    r"[?.!]*$",
    re.IGNORECASE,
)

CONCEPT_PATTERNS = (
    re.compile(
        r"\b(?:write|wrote|written|writing|post|posted|posts)"
        r"\s+about\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:post|posts|posted|write|wrote|written|writing)"
        r"\s+(?:regarding|on)\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\babout\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bregarding\s+(.+)$",
        re.IGNORECASE,
    ),
)


def extract_semantic_concept(message):
    if not isinstance(message, str):
        raise TypeError("message must be a string.")

    text = " ".join(message.strip().split())

    if not text:
        return None

    text = ACCOUNT_MENTION.sub("", text)
    text = " ".join(text.split())

    for pattern in CONCEPT_PATTERNS:
        match = pattern.search(text)

        if not match:
            continue

        concept = match.group(1).strip()

        concept = TIME_SUFFIX.sub("", concept)
        concept = concept.strip(" \t\r\n?.!,:;")

        if not concept:
            return None

        timeframe_only = re.fullmatch(
            r"(?:in|during|from|between|last|this)\s+"
            r"(?:"
            r"\d{4}|"
            r"[a-z]+\s+\d{4}|"
            r"[a-z]+\s+(?:through|to|and)\s+[a-z]+\s+\d{4}|"
            r"month|year"
            r")",
            concept,
            re.IGNORECASE,
        )

        if timeframe_only:
            return None

        return concept

    return None
