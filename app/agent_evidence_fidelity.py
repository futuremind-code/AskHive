from __future__ import annotations

import re
from typing import Any


class EvidenceFidelityError(ValueError):
    """Raised when an answer violates the evidence citation contract."""


class UncitedFactualLinesError(EvidenceFidelityError):
    """Raised when substantive answer lines lack source citations."""

    def __init__(
        self,
        uncited_lines: tuple[tuple[int, str], ...],
    ):
        self.uncited_lines = uncited_lines

        line_numbers = ", ".join(
            str(line_number)
            for line_number, _ in uncited_lines
        )

        super().__init__(
            "Web-grounded output contains uncited "
            f"factual lines: {line_numbers}."
        )


INLINE_CITATION_PATTERN = re.compile(
    r"\[(\d+)\]"
)

MODEL_SOURCES_HEADING_PATTERN = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?sources\s*:\s*$"
)

MARKDOWN_HEADING_PATTERN = re.compile(
    r"^#{1,6}\s+\S"
)

MARKDOWN_HORIZONTAL_RULE_PATTERN = re.compile(
    r"^(?:-{3,}|\*{3,}|_{3,})$"
)

MARKDOWN_BOLD_HEADING_PATTERN = re.compile(
    r"^\*\*[^*]+\*\*:?$"
)


def get_web_results(
    evidence: dict[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(evidence, dict):
        raise TypeError("Evidence must be a dictionary.")

    if evidence.get("retrieval_type") != "web_search":
        return []

    results = evidence.get("results")

    if not isinstance(results, list):
        return []

    return [
        item
        for item in results
        if isinstance(item, dict)
    ]


def format_numbered_web_evidence(
    evidence: dict[str, Any],
) -> str:
    results = get_web_results(evidence)

    if not results:
        raise EvidenceFidelityError(
            "Numbered web evidence requires results."
        )

    sections = []

    for index, item in enumerate(results, start=1):
        title = str(
            item.get("title") or ""
        ).strip()
        published_date = str(
            item.get("published_date") or ""
        ).strip()
        content = str(
            item.get("content") or ""
        ).strip()

        sections.append(
            "\n".join(
                [
                    f"WEB SOURCE [{index}]",
                    f"title: {title or 'Untitled source'}",
                    (
                        "published_date: "
                        f"{published_date or 'date unavailable'}"
                    ),
                    f"content: {content}",
                ]
            )
        )

    return (
        "WEB SEARCH EVIDENCE:\n\n"
        + "\n\n".join(sections)
    )


def extract_inline_citations(
    answer: str,
) -> tuple[int, ...]:
    if not isinstance(answer, str):
        raise TypeError("Answer must be a string.")

    return tuple(
        int(match)
        for match in INLINE_CITATION_PATTERN.findall(answer)
    )


def find_uncited_factual_lines(
    answer: str,
) -> tuple[tuple[int, str], ...]:
    if not isinstance(answer, str):
        raise TypeError("Answer must be a string.")

    uncited = []

    for line_number, raw_line in enumerate(
        answer.splitlines(),
        start=1,
    ):
        line = raw_line.strip()

        if not line:
            continue

        if MARKDOWN_HEADING_PATTERN.match(line):
            continue

        if MARKDOWN_HORIZONTAL_RULE_PATTERN.match(line):
            continue

        if MARKDOWN_BOLD_HEADING_PATTERN.match(line):
            continue

        # Permit short structural lead-ins such as:
        # "The latest developments include:"
        # Factual content beneath them must still be cited.
        if line.endswith(":"):
            continue

        if INLINE_CITATION_PATTERN.search(line):
            continue

        uncited.append(
            (
                line_number,
                line,
            )
        )

    return tuple(uncited)


def validate_web_citations(
    answer: str,
    evidence: dict[str, Any],
) -> str:
    if not isinstance(answer, str):
        raise EvidenceFidelityError(
            "Answer must be a string."
        )

    normalized = answer.strip()

    if not normalized:
        raise EvidenceFidelityError(
            "Answer cannot be empty."
        )

    results = get_web_results(evidence)

    if not results:
        return normalized

    if MODEL_SOURCES_HEADING_PATTERN.search(normalized):
        raise EvidenceFidelityError(
            "The model must not generate its own Sources block."
        )

    citations = extract_inline_citations(normalized)

    if not citations:
        raise EvidenceFidelityError(
            "Web-grounded output requires inline citations."
        )

    highest_valid_index = len(results)
    invalid = sorted(
        {
            index
            for index in citations
            if index < 1 or index > highest_valid_index
        }
    )

    if invalid:
        invalid_text = ", ".join(
            str(index)
            for index in invalid
        )
        raise EvidenceFidelityError(
            "Web-grounded output referenced invalid "
            f"source indexes: {invalid_text}."
        )

    uncited_lines = find_uncited_factual_lines(
        normalized
    )

    if uncited_lines:
        raise UncitedFactualLinesError(
            uncited_lines
        )

    return normalized


def remove_uncited_factual_lines(
    answer: str,
    error: UncitedFactualLinesError,
) -> str:
    if not isinstance(answer, str):
        raise TypeError("Answer must be a string.")

    rejected_line_numbers = {
        line_number
        for line_number, _ in error.uncited_lines
    }

    kept_lines = [
        line
        for line_number, line in enumerate(
            answer.splitlines(),
            start=1,
        )
        if line_number not in rejected_line_numbers
    ]

    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()

    repaired = "\n".join(kept_lines).strip()

    if not repaired:
        raise EvidenceFidelityError(
            "Removing uncited lines left no answer."
        )

    return repaired


def render_web_sources(
    evidence: dict[str, Any],
) -> str:
    results = get_web_results(evidence)
    lines = []

    for index, item in enumerate(results, start=1):
        title = str(
            item.get("title") or ""
        ).strip()
        url = str(
            item.get("url") or ""
        ).strip()
        published_date = str(
            item.get("published_date") or ""
        ).strip()

        if not title or not url:
            continue

        lines.append(
            f"[{index}] {title} — "
            f"{published_date or 'date unavailable'} — "
            f"{url}"
        )

    if not lines:
        raise EvidenceFidelityError(
            "Web evidence has no renderable sources."
        )

    return "Sources:\n" + "\n".join(lines)


def finalize_web_answer(
    answer: str,
    evidence: dict[str, Any],
) -> str:
    validated = validate_web_citations(
        answer,
        evidence,
    )

    sources = render_web_sources(evidence)

    return f"{validated}\n\n{sources}"
