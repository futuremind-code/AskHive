"""Deterministic synthesis for experimental evidence plans."""

from __future__ import annotations

from dataclasses import dataclass

from app.evidence_planner import (
    EvidenceBundle,
    EvidenceKind,
    QuestionPlan,
    SynthesisMode,
)


class EvidenceSynthesisError(RuntimeError):
    """Raised when evidence cannot be safely synthesized."""


@dataclass(frozen=True)
class EvidenceSynthesisResult:
    answer: str
    grounded: bool
    retrieval_type: str
    tools_used: tuple[str, ...]


_REQUIRED_PROTOCOL_IDS = (
    "P1",
    "P2",
    "P4",
    "P5",
)


def _index_bundles(
    bundles,
) -> dict[str, EvidenceBundle]:
    indexed = {}

    for bundle in bundles:
        if not isinstance(
            bundle,
            EvidenceBundle,
        ):
            raise EvidenceSynthesisError(
                "Synthesis requires EvidenceBundle "
                "inputs."
            )

        if bundle.need_id in indexed:
            raise EvidenceSynthesisError(
                "Duplicate evidence bundle identity."
            )

        indexed[bundle.need_id] = bundle

    return indexed


def _require_live_witness(
    bundle: EvidenceBundle,
) -> str:
    if (
        bundle.kind
        != EvidenceKind.HIVE_LIVE
    ):
        raise EvidenceSynthesisError(
            "Current-witness bundle has the "
            "wrong evidence kind."
        )

    if not bundle.grounded:
        raise EvidenceSynthesisError(
            "Current-witness bundle is not grounded."
        )

    evidence = bundle.evidence

    if not isinstance(evidence, dict):
        raise EvidenceSynthesisError(
            "Current-witness evidence is invalid."
        )

    dynamic = evidence.get(
        "dynamic_global_properties"
    )

    if not isinstance(dynamic, dict):
        raise EvidenceSynthesisError(
            "Current-witness evidence does not "
            "contain dynamic global properties."
        )

    current_witness = str(
        dynamic.get("current_witness") or ""
    ).strip()

    if not current_witness:
        raise EvidenceSynthesisError(
            "Current-witness evidence does not "
            "identify the current witness."
        )

    return current_witness


def _require_protocol_statements(
    bundle: EvidenceBundle,
) -> tuple[tuple[str, str], ...]:
    if (
        bundle.kind
        != EvidenceKind.HIVE_PROTOCOL
    ):
        raise EvidenceSynthesisError(
            "Witness-protocol bundle has the "
            "wrong evidence kind."
        )

    if not bundle.grounded:
        raise EvidenceSynthesisError(
            "Witness-protocol bundle is not grounded."
        )

    if bundle.topic != "witnesses":
        raise EvidenceSynthesisError(
            "Witness-protocol bundle has the "
            "wrong topic."
        )

    packet = bundle.evidence

    if not isinstance(packet, dict):
        raise EvidenceSynthesisError(
            "Witness-protocol evidence is invalid."
        )

    evidence = packet.get("evidence")

    if not isinstance(evidence, dict):
        raise EvidenceSynthesisError(
            "Witness-protocol evidence contract "
            "is missing its evidence map."
        )

    selected = []

    for evidence_id in _REQUIRED_PROTOCOL_IDS:
        item = evidence.get(evidence_id)

        if not isinstance(item, dict):
            raise EvidenceSynthesisError(
                f"Required protocol evidence "
                f"{evidence_id} is missing."
            )

        statement = str(
            item.get("statement") or ""
        ).strip()

        if not statement:
            raise EvidenceSynthesisError(
                f"Required protocol evidence "
                f"{evidence_id} has no statement."
            )

        live_state_phrases = (
            "current witness",
            "current block producer",
            "current hive block producer",
            "active witness",
            "active witnesses",
            "current witness schedule",
            "currently producing",
        )

        normalized_statement = (
            " ".join(statement.lower().split())
        )

        if any(
            phrase in normalized_statement
            for phrase in live_state_phrases
        ):
            raise EvidenceSynthesisError(
                f"Protocol evidence {evidence_id} "
                "attempts to assert live witness state."
            )

        source_ids = item.get(
            "source_ids"
        )

        if (
            not isinstance(source_ids, list)
            or not source_ids
            or not all(
                isinstance(source_id, str)
                and source_id.strip()
                for source_id in source_ids
            )
        ):
            raise EvidenceSynthesisError(
                f"Protocol evidence {evidence_id} "
                "has no valid source IDs."
            )

        selected.append(
            (
                evidence_id,
                statement,
                tuple(
                    source_id.strip()
                    for source_id in source_ids
                ),
            )
        )

    return tuple(selected)


def _protocol_boundaries(
    bundle: EvidenceBundle,
) -> tuple[str, ...]:
    packet = bundle.evidence

    if not isinstance(packet, dict):
        return ()

    raw = packet.get(
        "unsupported_details"
    )

    if not isinstance(raw, dict):
        return tuple(
            boundary
            for boundary in bundle.limitations
            if str(boundary).strip()
        )

    return tuple(
        str(value).strip()
        for value in raw.values()
        if str(value).strip()
    )


def _collect_protocol_sources(
    protocol: EvidenceBundle,
    statements,
):
    packet = protocol.evidence

    sources = packet.get("sources")

    if not isinstance(sources, dict):
        raise EvidenceSynthesisError(
            "Witness protocol contract is missing "
            "its source inventory."
        )

    ordered_source_ids = []

    for _, _, source_ids in statements:
        for source_id in source_ids:
            if source_id not in ordered_source_ids:
                ordered_source_ids.append(
                    source_id
                )

    selected = []

    for source_id in ordered_source_ids:
        source = sources.get(source_id)

        if not isinstance(source, dict):
            raise EvidenceSynthesisError(
                f"Referenced source {source_id} "
                "is missing."
            )

        publisher = str(
            source.get("publisher") or ""
        ).strip()
        title = str(
            source.get("title") or ""
        ).strip()
        url = str(
            source.get("url") or ""
        ).strip()

        if not publisher or not title or not url:
            raise EvidenceSynthesisError(
                f"Referenced source {source_id} "
                "is incomplete."
            )

        selected.append(
            (
                source_id,
                title,
                publisher,
                url,
            )
        )

    return tuple(selected)


def synthesize_witness_plan(
    plan: QuestionPlan,
    bundles: tuple[EvidenceBundle, ...],
) -> EvidenceSynthesisResult:
    """
    Deterministically synthesize the supported witness plan.

    No language model is called. Live witness identity comes only
    from live Hive state, while witness-role claims come only from
    explicitly approved reviewed protocol evidence IDs.
    """

    if not isinstance(plan, QuestionPlan):
        raise EvidenceSynthesisError(
            "Witness synthesis requires "
            "a QuestionPlan."
        )

    if (
        plan.synthesis.mode
        != SynthesisMode.SUMMARY
    ):
        raise EvidenceSynthesisError(
            "Witness synthesis requires "
            "summary mode."
        )

    expected_need_ids = (
        "current_witness",
        "witness_protocol",
    )

    if (
        tuple(plan.synthesis.need_ids)
        != expected_need_ids
    ):
        raise EvidenceSynthesisError(
            "Witness synthesis received an "
            "unsupported synthesis plan."
        )

    indexed = _index_bundles(bundles)

    if set(indexed) != set(
        expected_need_ids
    ):
        raise EvidenceSynthesisError(
            "Witness synthesis requires exactly "
            "the live-witness and protocol bundles."
        )

    live = indexed["current_witness"]
    protocol = indexed["witness_protocol"]

    current_witness = _require_live_witness(
        live
    )

    statements = (
        _require_protocol_statements(
            protocol
        )
    )

    sources = _collect_protocol_sources(
        protocol,
        statements,
    )

    boundaries = _protocol_boundaries(
        protocol
    )

    lines = [
        "## Current Hive state",
        "",
        (
            "The current Hive block producer is "
            f"@{current_witness}."
        ),
        "",
        "## Witness protocol",
    ]

    for _, statement, source_ids in statements:
        citations = "".join(
            f"[{source_id}]"
            for source_id in source_ids
        )

        lines.extend([
            "",
            f"{statement} {citations}",
        ])

    lines.extend([
        "",
        "## Evidence boundaries",
    ])

    for boundary in boundaries:
        lines.extend([
            "",
            f"- {boundary}",
        ])

    lines.extend([
        "",
        "## Official sources",
    ])

    for (
        source_id,
        title,
        publisher,
        url,
    ) in sources:
        lines.extend([
            "",
            (
                f"- [{source_id}] {title} "
                f"({url}), {publisher}"
            ),
        ])

    answer = "\n".join(lines)

    return EvidenceSynthesisResult(
        answer=answer,
        grounded=True,
        retrieval_type=(
            "planned_witness_evidence"
        ),
        tools_used=(
            "get_current_hive_witness_state",
            "get_hive_protocol_facts",
        ),
    )


def _require_active_witnesses(
    bundle: EvidenceBundle,
) -> tuple[tuple[str, ...], str | None]:
    if (
        bundle.kind
        != EvidenceKind.HIVE_LIVE
    ):
        raise EvidenceSynthesisError(
            "Active-witness bundle has the "
            "wrong evidence kind."
        )

    if not bundle.grounded:
        raise EvidenceSynthesisError(
            "Active-witness bundle is not grounded."
        )

    evidence = bundle.evidence

    if not isinstance(evidence, dict):
        raise EvidenceSynthesisError(
            "Active-witness evidence is invalid."
        )

    raw_active = evidence.get(
        "active_witnesses"
    )

    if (
        not isinstance(raw_active, list)
        or not raw_active
    ):
        raise EvidenceSynthesisError(
            "Active-witness evidence does not "
            "contain an active witness list."
        )

    active = []

    for item in raw_active:
        witness = str(item or "").strip()

        if not witness:
            raise EvidenceSynthesisError(
                "Active-witness evidence contains "
                "an invalid witness."
            )

        if witness not in active:
            active.append(witness)

    dynamic = evidence.get(
        "dynamic_global_properties",
        {},
    )

    if not isinstance(dynamic, dict):
        dynamic = {}

    current_witness = str(
        dynamic.get("current_witness") or ""
    ).strip() or None

    return tuple(active), current_witness


def synthesize_active_witness_overview(
    plan: QuestionPlan,
    bundles: tuple[EvidenceBundle, ...],
) -> EvidenceSynthesisResult:
    """
    Deterministically combine the current active Hive witness list
    with reviewed witness protocol evidence.
    """

    if not isinstance(plan, QuestionPlan):
        raise EvidenceSynthesisError(
            "Active-witness synthesis requires "
            "a QuestionPlan."
        )

    if (
        plan.synthesis.mode
        != SynthesisMode.SUMMARY
    ):
        raise EvidenceSynthesisError(
            "Active-witness synthesis requires "
            "summary mode."
        )

    expected_need_ids = (
        "active_witnesses",
        "witness_protocol",
    )

    if (
        tuple(plan.synthesis.need_ids)
        != expected_need_ids
    ):
        raise EvidenceSynthesisError(
            "Active-witness synthesis received "
            "an unsupported synthesis plan."
        )

    indexed = _index_bundles(
        bundles
    )

    if set(indexed) != set(
        expected_need_ids
    ):
        raise EvidenceSynthesisError(
            "Active-witness synthesis requires "
            "exactly the active-witness and "
            "protocol bundles."
        )

    live = indexed[
        "active_witnesses"
    ]
    protocol = indexed[
        "witness_protocol"
    ]

    active, current_witness = (
        _require_active_witnesses(
            live
        )
    )

    statements = (
        _require_protocol_statements(
            protocol
        )
    )

    sources = _collect_protocol_sources(
        protocol,
        statements,
    )

    boundaries = _protocol_boundaries(
        protocol
    )

    lines = [
        "## Current Hive witness state",
        "",
        "### Active witnesses",
        "",
    ]

    lines.extend(
        f"- @{witness}"
        for witness in active
    )

    if current_witness:
        lines.extend([
            "",
            (
                "Current block producer: "
                f"**@{current_witness}**"
            ),
        ])

    lines.extend([
        "",
        "## About Hive witnesses",
    ])

    for (
        _,
        statement,
        source_ids,
    ) in statements:
        citations = "".join(
            f"[{source_id}]"
            for source_id in source_ids
        )

        lines.extend([
            "",
            f"{statement} {citations}",
        ])

    lines.extend([
        "",
        "## Evidence boundaries",
    ])

    for boundary in boundaries:
        lines.extend([
            "",
            f"- {boundary}",
        ])

    lines.extend([
        "",
        "## Official sources",
    ])

    for (
        source_id,
        title,
        publisher,
        url,
    ) in sources:
        lines.extend([
            "",
            (
                f"- [{source_id}] {title} "
                f"({url}), {publisher}"
            ),
        ])

    return EvidenceSynthesisResult(
        answer="\n".join(lines),
        grounded=True,
        retrieval_type=(
            "planned_witness_overview"
        ),
        tools_used=(
            "get_current_hive_witness_state",
            "get_hive_protocol_facts",
        ),
    )
