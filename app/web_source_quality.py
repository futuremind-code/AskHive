from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re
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

RECENCY_QUERY_PATTERN = re.compile(
    r"\b(?:latest|recent|today|current|breaking|newest)\b",
    re.IGNORECASE,
)

LATEST_SOURCE_MAX_AGE_DAYS = 365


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


def is_recency_sensitive_query(
    query: str,
) -> bool:
    if not isinstance(query, str):
        return False

    return bool(
        RECENCY_QUERY_PATTERN.search(query)
    )


def parse_published_date(
    value: Any,
) -> datetime | None:
    if not isinstance(value, str):
        return None

    value = value.strip()

    if not value:
        return None

    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        parsed = None

    if parsed is None:
        try:
            parsed = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except (TypeError, ValueError, OverflowError):
            return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(
            tzinfo=timezone.utc
        )
    else:
        parsed = parsed.astimezone(
            timezone.utc
        )

    return parsed


def is_within_freshness_cutoff(
    published_date: Any,
    *,
    now: datetime,
    max_age_days: int = LATEST_SOURCE_MAX_AGE_DAYS,
) -> bool:
    parsed = parse_published_date(
        published_date
    )

    if parsed is None:
        return False

    if now.tzinfo is None:
        now = now.replace(
            tzinfo=timezone.utc
        )
    else:
        now = now.astimezone(
            timezone.utc
        )

    age_seconds = (
        now - parsed
    ).total_seconds()

    if age_seconds < 0:
        return False

    age_days = age_seconds / 86400

    return age_days <= max_age_days


def filter_results_by_freshness(
    results: list[dict[str, Any]],
    *,
    query: str,
    now: datetime,
    max_age_days: int = LATEST_SOURCE_MAX_AGE_DAYS,
) -> list[dict[str, Any]]:
    if not is_recency_sensitive_query(query):
        return [
            deepcopy(item)
            for item in results
            if isinstance(item, dict)
        ]

    return [
        deepcopy(item)
        for item in results
        if (
            isinstance(item, dict)
            and is_within_freshness_cutoff(
                item.get("published_date"),
                now=now,
                max_age_days=max_age_days,
            )
        )
    ]


def freshness_bucket(
    published_date: Any,
    *,
    now: datetime,
) -> int:
    """
    Return a deterministic freshness tier.

    Lower values have higher priority:
    0: published within 30 days
    1: published within 180 days
    2: published within 365 days
    3: older than 365 days
    4: missing, invalid, or implausibly future-dated
    """

    parsed = parse_published_date(
        published_date
    )

    if parsed is None:
        return 4

    if now.tzinfo is None:
        now = now.replace(
            tzinfo=timezone.utc
        )
    else:
        now = now.astimezone(
            timezone.utc
        )

    age_seconds = (
        now - parsed
    ).total_seconds()

    if age_seconds < 0:
        return 4

    age_days = age_seconds / 86400

    if age_days <= 30:
        return 0

    if age_days <= 180:
        return 1

    if age_days <= 365:
        return 2

    return 3


def rank_web_results(
    results: list[dict[str, Any]],
    *,
    query: str = "",
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    indexed = []
    recency_sensitive = is_recency_sensitive_query(
        query
    )

    if now is None:
        now = datetime.now(timezone.utc)

    for original_index, item in enumerate(results):
        if not isinstance(item, dict):
            continue

        url = str(item.get("url") or "").strip()
        hostname = normalize_hostname(url)

        if not hostname or is_blocked_hostname(hostname):
            continue

        quality_tier = source_quality_tier(url)
        relevance = -source_score(item)

        if recency_sensitive:
            sort_key = (
                freshness_bucket(
                    item.get("published_date"),
                    now=now,
                ),
                quality_tier,
                relevance,
                original_index,
            )
        else:
            sort_key = (
                quality_tier,
                relevance,
                original_index,
            )

        indexed.append(
            (
                sort_key,
                deepcopy(item),
            )
        )

    indexed.sort(
        key=lambda entry: entry[0]
    )

    return [
        item
        for _, item in indexed
    ]


def apply_web_source_quality(
    evidence: dict[str, Any],
    *,
    max_results: int = 5,
    now: datetime | None = None,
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

    query = str(
        evidence.get("query") or ""
    ).strip()

    if now is None:
        now = datetime.now(timezone.utc)

    freshness_eligible = filter_results_by_freshness(
        results,
        query=query,
        now=now,
    )

    if (
        is_recency_sensitive_query(query)
        and not freshness_eligible
    ):
        raise WebSourceQualityError(
            "Web search returned no sufficiently fresh sources."
        )

    approved = rank_web_results(
        freshness_eligible,
        query=query,
        now=now,
    )[:max_results]

    if not approved:
        raise WebSourceQualityError(
            "Web search returned no acceptable sources."
        )

    filtered = deepcopy(evidence)
    filtered["results"] = approved
    filtered["source_quality_applied"] = True
    filtered["recency_ranking_applied"] = (
        is_recency_sensitive_query(query)
    )
    filtered["freshness_cutoff_applied"] = (
        is_recency_sensitive_query(query)
    )
    filtered["freshness_cutoff_days"] = (
        LATEST_SOURCE_MAX_AGE_DAYS
        if is_recency_sensitive_query(query)
        else None
    )
    filtered["source_count_before_quality"] = len(results)
    filtered["source_count_after_freshness"] = len(
        freshness_eligible
    )
    filtered["source_count_after_quality"] = len(approved)

    return filtered
