from __future__ import annotations

import re
from typing import Any


class AgentOutputValidationError(ValueError):
    """Raised when generated output violates a deterministic contract."""


WEB_ACCESS_DENIAL_PATTERNS = (
    re.compile(
        r"\bi (?:still |currently |currently still )?"
        r"(?:can'?t|cannot|am unable to) "
        r"(?:access|use|search|browse) "
        r"(?:the )?(?:internet|web)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi (?:don'?t|do not) have "
        r"(?:access to )?(?:the )?(?:internet|web)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi (?:still |currently |currently still )?"
        r"(?:can'?t|cannot|am unable to) "
        r"(?:browse|search) online\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi don'?t have (?:the )?latest information\b",
        re.IGNORECASE,
    ),
)


def has_usable_web_evidence(
    evidence: dict[str, Any] | None,
) -> bool:
    if not isinstance(evidence, dict):
        return False

    if evidence.get("retrieval_type") != "web_search":
        return False

    results = evidence.get("results")

    return isinstance(results, list) and bool(results)


def validate_agent_output(
    answer: str,
    evidence: dict[str, Any] | None,
) -> str:
    if not isinstance(answer, str):
        raise AgentOutputValidationError(
            "Agent output must be a string."
        )

    normalized = answer.strip()

    if not normalized:
        raise AgentOutputValidationError(
            "Agent output cannot be empty."
        )

    if has_usable_web_evidence(evidence):
        for pattern in WEB_ACCESS_DENIAL_PATTERNS:
            if pattern.search(normalized):
                raise AgentOutputValidationError(
                    "Agent contradicted successful web retrieval."
                )

    return normalized
