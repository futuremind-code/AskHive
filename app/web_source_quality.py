from __future__ import annotations

from copy import deepcopy
from typing import Any
from urllib.parse import urlparse


class WebSourceQualityError(ValueError):
    """Raised when web evidence has no acceptable sources."""


BLOCKED_HOSTS = frozenset(
    {
        "facebook.com",
        "instagram.com",
        "pinterest.com",
        "reddit.com",
        "tiktok.com",
        "x.com",
        "twitter.com",
    }
)

LOW_PRIORITY_HOSTS = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "wikipedia.org",
    }
)

TRUSTED_INSTITUTIONAL_HOSTS = frozenset(
    {
        "britannica.com",
        "nature.com",
        "sciencedaily.com",
        "scientificamerican.com",
    }
)


def normalize_hostname(url: str) -> str:
    if not isinstance(url, str):
        return ""

    try:
        hostname = urlparse(url.strip()).hostname
    except ValueError:
        return ""

    if not hostname:
        return ""

    hostname = hostname.lower().rstrip(".")

    if hostname.startswith("www."):
        hostname = hostname[4:]

    return hostname


def host_matches(
    hostname: str,
    candidate: str,
) -> bool:
    return (
        hostname == candidate
        or hostname.endswith(f".{candidate}")
    )


def is_blocked_hostname(hostname: str) -> bool:
    return any(
        host_matches(hostname, candidate)
        for candidate in BLOCKED_HOSTS
    )


def source_quality_tier(
    url: str,
) -> int:
    """
    Return a deterministic quality tier.

    Lower values have higher priority.
    """

    hostname = normalize_hostname(url)

    if not hostname:
        return 5

    if is_blocked_hostname(hostname):
        return 6

    if hostname.endswith(".gov"):
        return 0

    if hostname.endswith(".edu"):
        return 1

    if any(
        host_matches(hostname, candidate)
        for candidate in TRUSTED_INSTITUTIONAL_HOSTS
    ):
        return 2

    if any(
        host_matches(hostname, candidate)
        for candidate in LOW_PRIORITY_HOSTS
    ):
        return 4

    return 3


def source_score(item: dict[str, Any]) -> float:
    value = item.get("score")

    if isinstance(value, bool):
        return 0.0

    if isinstance(value, (int, float)):
        return float(value)

    return 0.0


def rank_web_results(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    indexed = []

    for original_index, item in enumerate(results):
        if not isinstance(item, dict):
            continue

        url = str(item.get("url") or "").strip()
        hostname = normalize_hostname(url)

        if not hostname or is_blocked_hostname(hostname):
            continue

        indexed.append(
            (
                source_quality_tier(url),
                -source_score(item),
                original_index,
                deepcopy(item),
            )
        )

    indexed.sort(
        key=lambda entry: (
            entry[0],
            entry[1],
            entry[2],
        )
    )

    return [
        item
        for _, _, _, item in indexed
    ]


def apply_web_source_quality(
    evidence: dict[str, Any],
    *,
    max_results: int = 5,
) -> dict[str, Any]:
    if not isinstance(evidence, dict):
        raise TypeError("Evidence must be a dictionary.")

    if evidence.get("retrieval_type") != "web_search":
        return deepcopy(evidence)

    results = evidence.get("results")

    if not isinstance(results, list):
        raise WebSourceQualityError(
            "Web evidence results must be a list."
        )

    max_results = max(
        1,
        min(int(max_results), 5),
    )

    if not results:
        filtered = deepcopy(evidence)
        filtered["results"] = []
        filtered["source_quality_applied"] = True
        filtered["source_count_before_quality"] = 0
        filtered["source_count_after_quality"] = 0
        return filtered

    approved = rank_web_results(results)[:max_results]

    if not approved:
        raise WebSourceQualityError(
            "Web search returned no acceptable sources."
        )

    filtered = deepcopy(evidence)
    filtered["results"] = approved
    filtered["source_quality_applied"] = True
    filtered["source_count_before_quality"] = len(results)
    filtered["source_count_after_quality"] = len(approved)

    return filtered
