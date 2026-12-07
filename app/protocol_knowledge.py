from __future__ import annotations

from copy import deepcopy


EVIDENCE_CONTRACT_VERSION = 1


class ProtocolKnowledgeError(RuntimeError):
    pass


class ProtocolTopicNotFound(ProtocolKnowledgeError):
    pass


class InvalidEvidenceSelection(ProtocolKnowledgeError):
    pass


_SOURCES = {
    "S1": {
        "title": "Witness node",
        "publisher": "Hive Developer Portal",
        "url": "https://developers.hive.io/nodeop/witness-node.html",
    },
    "S2": {
        "title": "Hive Blockchain",
        "publisher": "Hive",
        "url": "https://hive.io/",
    },
    "S3": {
        "title": "Broadcast Operations",
        "publisher": "Hive Developer Portal",
        "url": (
            "https://developers.hive.io/"
            "apidefinitions/broadcast-ops.html"
        ),
    },
}


_WITNESS_EVIDENCE = {
    "P1": {
        "statement": (
            "Hive witnesses are also referred to as block producers."
        ),
        "source_ids": ["S1"],
        "tags": ["witnesses", "block-production"],
    },
    "P2": {
        "statement": (
            "Witnesses contribute to Hive's decentralization and "
            "participate in blockchain consensus."
        ),
        "source_ids": ["S1"],
        "tags": ["witnesses", "consensus", "decentralization"],
    },
    "P3": {
        "statement": (
            "Hive describes its blockchain as secured through "
            "Delegated Proof of Stake."
        ),
        "source_ids": ["S2"],
        "tags": ["governance", "dpos"],
    },
    "P4": {
        "statement": (
            "Hive describes witnesses as stakeholder-elected."
        ),
        "source_ids": ["S2"],
        "tags": ["witnesses", "witness-voting", "governance"],
    },
    "P5": {
        "statement": (
            "Hive states that witnesses produce blocks every "
            "three seconds."
        ),
        "source_ids": ["S2"],
        "tags": ["witnesses", "block-production"],
    },
    "P6": {
        "statement": (
            "Hive states that staked HIVE is used to vote on "
            "governance."
        ),
        "source_ids": ["S2"],
        "tags": ["governance", "staking"],
    },
    "P7": {
        "statement": (
            "The Hive protocol defines an account_witness_vote "
            "operation for account witness voting."
        ),
        "source_ids": ["S3"],
        "tags": ["witness-voting", "operations"],
    },
}


_UNSUPPORTED_DETAILS = {
    "U1": (
        "The evidence contract does not establish that witnesses "
        "are selected randomly."
    ),
    "U2": (
        "The evidence contract does not establish that a witness "
        "must produce six consecutive blocks."
    ),
    "U3": (
        "The evidence contract does not establish fixed positive "
        "or negative Hive Power amounts for witness votes."
    ),
    "U4": (
        "The evidence contract does not establish a negative "
        "witness-vote mechanism."
    ),
    "U5": (
        "The evidence contract does not establish exact witness "
        "vote-weight calculations."
    ),
    "U6": (
        "The evidence contract does not establish that governance "
        "proposal votes directly enact protocol upgrades."
    ),
    "U7": (
        "Current active witnesses and the current schedule require "
        "live blockchain state rather than protocol evidence."
    ),
}


_PROTOCOL_TOPICS = {
    "witnesses": {
        "topic": "witnesses",
        "retrieval_type": "protocol_evidence_contract",
        "contract_version": EVIDENCE_CONTRACT_VERSION,
        "evidence": _WITNESS_EVIDENCE,
        "unsupported_details": _UNSUPPORTED_DETAILS,
        "sources": _SOURCES,
    },
}


_TOPIC_ALIASES = {
    "witness": "witnesses",
    "witnesses": "witnesses",
    "witness voting": "witnesses",
    "witness_voting": "witnesses",
    "block production": "witnesses",
    "block_production": "witnesses",
    "governance": "witnesses",
    "delegated proof of stake": "witnesses",
    "dpos": "witnesses",
}


def _normalize_topic(topic: str) -> str:
    if not isinstance(topic, str):
        raise ValueError("Protocol topic must be a string.")

    normalized = " ".join(
        topic.strip().lower().replace("-", " ").split()
    )

    if not normalized:
        raise ValueError("Protocol topic is empty.")

    return normalized


def get_hive_protocol_knowledge(topic: str) -> dict:
    """
    Return a versioned, source-attributed evidence contract.

    Every supported factual statement has an immutable evidence ID.
    Consumers should select and validate IDs rather than treating this
    packet as permission to generate unsupported protocol claims.
    """

    normalized = _normalize_topic(topic)
    canonical = _TOPIC_ALIASES.get(normalized)

    if canonical is None:
        raise ProtocolTopicNotFound(
            f"Unsupported Hive protocol topic: {topic}"
        )

    packet = deepcopy(_PROTOCOL_TOPICS[canonical])
    packet["requested_topic"] = normalized

    return packet


def list_hive_protocol_topics() -> list:
    """Return canonical protocol topics currently supported."""
    return sorted(_PROTOCOL_TOPICS)


def valid_evidence_ids(topic: str) -> set[str]:
    """Return evidence IDs permitted for a protocol topic."""
    packet = get_hive_protocol_knowledge(topic)
    return set(packet["evidence"])


def validate_evidence_ids(
    topic: str,
    evidence_ids: list[str],
) -> list[str]:
    """
    Validate and deduplicate a model-selected evidence-ID list.

    Order is preserved. Unknown IDs, non-string IDs, and an empty
    selection are rejected.
    """

    if not isinstance(evidence_ids, list):
        raise InvalidEvidenceSelection(
            "Evidence selection must be a list."
        )

    allowed = valid_evidence_ids(topic)
    validated = []
    seen = set()

    for evidence_id in evidence_ids:
        if not isinstance(evidence_id, str):
            raise InvalidEvidenceSelection(
                "Every evidence ID must be a string."
            )

        if evidence_id not in allowed:
            raise InvalidEvidenceSelection(
                f"Unknown evidence ID: {evidence_id}"
            )

        if evidence_id not in seen:
            validated.append(evidence_id)
            seen.add(evidence_id)

    if not validated:
        raise InvalidEvidenceSelection(
            "At least one valid evidence ID is required."
        )

    return validated


def render_evidence_statements(
    topic: str,
    evidence_ids: list[str],
) -> list[dict]:
    """
    Resolve validated IDs to canonical statements.

    The returned statements come only from the reviewed evidence
    contract. Model-authored factual wording is not accepted here.
    """

    validated = validate_evidence_ids(topic, evidence_ids)
    packet = get_hive_protocol_knowledge(topic)

    return [
        {
            "evidence_id": evidence_id,
            "statement": packet["evidence"][evidence_id]["statement"],
            "source_ids": list(
                packet["evidence"][evidence_id]["source_ids"]
            ),
        }
        for evidence_id in validated
    ]
