"""Real retrieval adapters for experimental evidence-plan execution."""

from __future__ import annotations

from app.evidence_planner import (
    EvidenceBundle,
    EvidenceKind,
    EvidenceNeed,
    EvidenceScope,
)
from app.hive import get_hive_witness_state
from app.protocol_knowledge import (
    get_hive_protocol_knowledge,
)


class EvidenceAdapterError(RuntimeError):
    """Raised when an evidence need cannot be safely adapted."""


def _packet_source(
    packet: dict,
    *,
    fallback: str,
) -> str:
    source = str(
        packet.get("source") or ""
    ).strip()

    return source or fallback


def _packet_retrieval_type(
    packet: dict,
    *,
    fallback: str,
) -> str:
    retrieval_type = str(
        packet.get("retrieval_type") or ""
    ).strip()

    return retrieval_type or fallback


def retrieve_current_witness(
    need: EvidenceNeed,
) -> EvidenceBundle:
    """
    Retrieve the real current Hive witness-state packet.

    The complete production packet is preserved without
    reinterpretation inside EvidenceBundle.evidence.
    """

    if not isinstance(need, EvidenceNeed):
        raise EvidenceAdapterError(
            "Current-witness adapter requires "
            "an EvidenceNeed."
        )

    supported_need_ids = {
        "current_witness",
        "active_witnesses",
    }

    if (
        need.need_id not in supported_need_ids
        or need.kind != EvidenceKind.HIVE_LIVE
        or not need.requires_current_state
    ):
        raise EvidenceAdapterError(
            "Witness-state adapter received "
            "an incompatible evidence need."
        )

    packet = get_hive_witness_state()

    if not isinstance(packet, dict):
        raise EvidenceAdapterError(
            "Witness-state retrieval returned "
            "an invalid evidence packet."
        )

    if need.need_id == "current_witness":
        dynamic = packet.get(
            "dynamic_global_properties"
        )

        if not isinstance(dynamic, dict):
            raise EvidenceAdapterError(
                "Witness-state packet is missing "
                "dynamic global properties."
            )

        current_witness = str(
            dynamic.get("current_witness") or ""
        ).strip()

        if not current_witness:
            raise EvidenceAdapterError(
                "Witness-state packet does not "
                "identify the current witness."
            )

    if need.need_id == "active_witnesses":
        active_witnesses = packet.get(
            "active_witnesses"
        )

        if (
            not isinstance(active_witnesses, list)
            or not active_witnesses
        ):
            raise EvidenceAdapterError(
                "Witness-state packet does not "
                "contain active witnesses."
            )

        if not all(
            isinstance(witness, str)
            and witness.strip()
            for witness in active_witnesses
        ):
            raise EvidenceAdapterError(
                "Witness-state packet contains "
                "an invalid active witness."
            )

    return EvidenceBundle(
        need_id=need.need_id,
        kind=need.kind,
        source=_packet_source(
            packet,
            fallback="Hive blockchain public API",
        ),
        retrieval_type=_packet_retrieval_type(
            packet,
            fallback="witness_state",
        ),
        grounded=True,
        scope=EvidenceScope.EXACT,
        tools_used=(
            "get_current_hive_witness_state",
        ),
        evidence=packet,
        limitations=(),
    )


def retrieve_witness_protocol(
    need: EvidenceNeed,
) -> EvidenceBundle:
    """
    Retrieve the reviewed static Hive witness protocol contract.

    The complete production packet is preserved without
    reinterpretation inside EvidenceBundle.evidence.
    """

    if not isinstance(need, EvidenceNeed):
        raise EvidenceAdapterError(
            "Witness-protocol adapter requires "
            "an EvidenceNeed."
        )

    if (
        need.need_id != "witness_protocol"
        or need.kind != EvidenceKind.HIVE_PROTOCOL
        or need.topic != "witnesses"
    ):
        raise EvidenceAdapterError(
            "Witness-protocol adapter received "
            "an incompatible evidence need."
        )

    packet = get_hive_protocol_knowledge(
        "witnesses"
    )

    if not isinstance(packet, dict):
        raise EvidenceAdapterError(
            "Witness-protocol retrieval returned "
            "an invalid evidence packet."
        )

    raw_limitations = packet.get(
        "limitations"
    )

    if not raw_limitations:
        raw_limitations = packet.get(
            "unsupported_details"
        ) or ()

    if isinstance(raw_limitations, str):
        limitations = (
            raw_limitations.strip(),
        ) if raw_limitations.strip() else ()
    elif isinstance(
        raw_limitations,
        dict,
    ):
        limitations = tuple(
            str(value).strip()
            for value in raw_limitations.values()
            if str(value).strip()
        )
    elif isinstance(
        raw_limitations,
        (list, tuple),
    ):
        limitations = tuple(
            str(item).strip()
            for item in raw_limitations
            if str(item).strip()
        )
    else:
        limitations = ()

    return EvidenceBundle(
        need_id=need.need_id,
        kind=need.kind,
        source=_packet_source(
            packet,
            fallback=(
                "Reviewed Hive protocol evidence"
            ),
        ),
        retrieval_type=_packet_retrieval_type(
            packet,
            fallback=(
                "protocol_evidence_contract"
            ),
        ),
        grounded=True,
        scope=EvidenceScope.STATIC_CONTRACT,
        topic="witnesses",
        tools_used=(
            "get_hive_protocol_facts",
        ),
        evidence=packet,
        limitations=limitations,
    )
