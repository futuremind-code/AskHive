from __future__ import annotations

from app.protocol_knowledge import (
    InvalidEvidenceSelection,
    get_hive_protocol_knowledge,
    render_evidence_statements,
)


_SECTION_DEFINITIONS = {
    "witnesses": [
        {
            "title": "Witnesses and consensus",
            "evidence_ids": ["P1", "P2", "P3", "P4"],
        },
        {
            "title": "Block production",
            "evidence_ids": ["P5"],
        },
        {
            "title": "Voting and governance",
            "evidence_ids": ["P6", "P7"],
        },
    ],
    "hive_power": [
        {
            "title": "Hive Power and VESTS",
            "evidence_ids": ["HP1", "HP2"],
        },
        {
            "title": "Powering up",
            "evidence_ids": ["HP3"],
        },
        {
            "title": "Converting VESTS",
            "evidence_ids": ["HP4", "HP5"],
        },
        {
            "title": "Powering down",
            "evidence_ids": ["HP6"],
        },
    ],
    "hive_hbd": [
        {
            "title": "HIVE and HBD",
            "evidence_ids": ["HH1", "HH2"],
        },
        {
            "title": "Converting HBD to HIVE",
            "evidence_ids": ["HH3", "HH4"],
        },
        {
            "title": "Converting HIVE to HBD",
            "evidence_ids": ["HH5"],
        },
        {
            "title": "HBD savings",
            "evidence_ids": ["HH6", "HH7"],
        },
    ],
    "resource_credits": [
        {
            "title": "Resource Credits",
            "evidence_ids": ["RC1", "RC2", "RC3"],
        },
        {
            "title": "Transactions and RC",
            "evidence_ids": ["RC4", "RC5"],
        },
        {
            "title": "RC regeneration",
            "evidence_ids": ["RC6"],
        },
        {
            "title": "Resource usage",
            "evidence_ids": ["RC7"],
        },
    ],
}


def _validate_limitation_ids(
    packet: dict,
    limitation_ids: list[str] | None,
) -> list[str]:
    if limitation_ids is None:
        return []

    if not isinstance(limitation_ids, list):
        raise InvalidEvidenceSelection(
            "Limitation selection must be a list."
        )

    allowed = packet["unsupported_details"]
    validated = []
    seen = set()

    for limitation_id in limitation_ids:
        if not isinstance(limitation_id, str):
            raise InvalidEvidenceSelection(
                "Every limitation ID must be a string."
            )

        if limitation_id not in allowed:
            raise InvalidEvidenceSelection(
                f"Unknown limitation ID: {limitation_id}"
            )

        if limitation_id not in seen:
            validated.append(limitation_id)
            seen.add(limitation_id)

    return validated


def render_protocol_answer(
    topic: str,
    evidence_ids: list[str],
    limitation_ids: list[str] | None = None,
) -> str:
    """
    Render a natural-looking answer from reviewed evidence only.

    Qwen may choose evidence and limitation IDs, but all factual
    sentences, headings, limitation text, and source links are rendered
    deterministically by Python from the reviewed evidence contract.
    """

    packet = get_hive_protocol_knowledge(topic)
    canonical_topic = packet["topic"]

    statements = render_evidence_statements(
        canonical_topic,
        evidence_ids,
    )

    validated_limitations = _validate_limitation_ids(
        packet,
        limitation_ids,
    )

    statement_by_id = {
        item["evidence_id"]: item
        for item in statements
    }

    selected_ids = set(statement_by_id)
    sections = _SECTION_DEFINITIONS.get(canonical_topic)

    if sections is None:
        raise InvalidEvidenceSelection(
            f"No presentation template for topic: {canonical_topic}"
        )

    lines = []
    rendered_ids = set()
    used_source_ids = []

    for section in sections:
        section_ids = [
            evidence_id
            for evidence_id in section["evidence_ids"]
            if evidence_id in selected_ids
        ]

        if not section_ids:
            continue

        lines.append(f"### {section['title']}")
        lines.append("")

        for evidence_id in section_ids:
            item = statement_by_id[evidence_id]
            source_labels = ", ".join(
                f"[{source_id}]"
                for source_id in item["source_ids"]
            )

            lines.append(
                f"{item['statement']} {source_labels}"
            )

            rendered_ids.add(evidence_id)

            for source_id in item["source_ids"]:
                if source_id not in used_source_ids:
                    used_source_ids.append(source_id)

        lines.append("")

    unrendered_ids = selected_ids - rendered_ids

    if unrendered_ids:
        raise InvalidEvidenceSelection(
            "Selected evidence has no deterministic presentation "
            f"mapping: {sorted(unrendered_ids)}"
        )

    if validated_limitations:
        lines.append("### Evidence boundaries")
        lines.append("")

        for limitation_id in validated_limitations:
            lines.append(
                f"- {packet['unsupported_details'][limitation_id]}"
            )

        lines.append("")

    if used_source_ids:
        lines.append("### Official sources")
        lines.append("")

        for source_id in used_source_ids:
            source = packet["sources"][source_id]
            lines.append(
                f"- [{source_id}] "
                f"[{source['title']}]({source['url']})"
                f", {source['publisher']}"
            )

    return "\n".join(lines).strip()
