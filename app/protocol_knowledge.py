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


_HIVE_POWER_SOURCES = {
    "HS1": {
        "title": "Hive Developer Glossary",
        "publisher": "Hive Developer Portal",
        "url": "https://developers.hive.io/glossary/",
    },
    "HS2": {
        "title": "Converting VESTS to HIVE",
        "publisher": "Hive Developer Portal",
        "url": (
            "https://developers.hive.io/tutorials-recipes/"
            "vest-to-hive.html"
        ),
    },
    "HS3": {
        "title": "Power Up Hive",
        "publisher": "Hive Developer Portal",
        "url": (
            "https://developers.hive.io/tutorials-python/"
            "power_up_hive.html"
        ),
    },
    "HS4": {
        "title": "Power Down",
        "publisher": "Hive Developer Portal",
        "url": (
            "https://developers.hive.io/tutorials-python/"
            "power_down.html"
        ),
    },
}


_HIVE_POWER_EVIDENCE = {
    "HP1": {
        "statement": (
            "VESTS are the fundamental accounting unit from which "
            "Hive Power is derived."
        ),
        "source_ids": ["HS1"],
        "tags": ["vests", "hive-power"],
    },
    "HP2": {
        "statement": (
            "Hive Power is the locked form of HIVE that gives an "
            "account influence on Hive."
        ),
        "source_ids": ["HS1"],
        "tags": ["hive-power", "influence"],
    },
    "HP3": {
        "statement": (
            "Powering up converts HIVE into Hive Power."
        ),
        "source_ids": ["HS3"],
        "tags": ["hive-power", "power-up"],
    },
    "HP4": {
        "statement": (
            "Converting VESTS to HIVE or Hive Power requires current "
            "dynamic global properties from the Hive blockchain."
        ),
        "source_ids": ["HS2"],
        "tags": ["vests", "conversion", "live-state"],
    },
    "HP5": {
        "statement": (
            "The documented VESTS conversion multiplies the VESTS "
            "amount by total_vesting_fund_hive and divides by "
            "total_vesting_shares."
        ),
        "source_ids": ["HS2"],
        "tags": ["vests", "conversion", "formula"],
    },
    "HP6": {
        "statement": (
            "A power down converts Hive Power in 13 equal weekly "
            "portions, with the first portion available one week "
            "after the power down begins."
        ),
        "source_ids": ["HS4"],
        "tags": ["hive-power", "power-down"],
    },
}


_HIVE_POWER_UNSUPPORTED = {
    "HU1": (
        "Raw VESTS are not numerically equal to Hive Power."
    ),
    "HU2": (
        "The evidence contract does not support a fixed permanent "
        "VESTS-to-Hive-Power conversion ratio."
    ),
    "HU3": (
        "An account's VESTS should not be converted without current "
        "dynamic global properties from the Hive blockchain."
    ),
    "HU4": (
        "The evidence contract does not establish that powering down "
        "makes the complete liquid HIVE amount available immediately."
    ),
}


_HIVE_HBD_SOURCES = {
    "HHS1": {
        "title": "Hive Blockchain",
        "publisher": "Hive",
        "url": "https://hive.io/",
    },
    "HHS2": {
        "title": "Hive Backed Dollar",
        "publisher": "Hive",
        "url": "https://hive.io/hbd/",
    },
    "HHS3": {
        "title": "Convert HIVE to HBD",
        "publisher": "Hive Developer Portal",
        "url": (
            "https://developers.hive.io/tutorials-python/"
            "convert_hive_to_hbd.html"
        ),
    },
}


_HIVE_HBD_EVIDENCE = {
    "HH1": {
        "statement": (
            "Hive describes HIVE as powering the network and "
            "participation in its dual-coin economy."
        ),
        "source_ids": ["HHS1"],
        "tags": ["hive", "currency", "network"],
    },
    "HH2": {
        "statement": (
            "HBD is Hive's native stablecoin and is designed to "
            "track one U.S. dollar."
        ),
        "source_ids": ["HHS2"],
        "tags": ["hbd", "stablecoin", "usd"],
    },
    "HH3": {
        "statement": (
            "Hive defines separate decentralized conversion "
            "operations for HBD to HIVE and HIVE to HBD."
        ),
        "source_ids": ["HHS2"],
        "tags": ["hive", "hbd", "conversion"],
    },
    "HH4": {
        "statement": (
            "An HBD-to-HIVE conversion takes 3.5 days to finalize, "
            "and its conversion price is based on the median price "
            "over that period."
        ),
        "source_ids": ["HHS2"],
        "tags": ["hbd-to-hive", "conversion", "timing"],
    },
    "HH5": {
        "statement": (
            "A HIVE-to-HBD conversion is collateral-based: HBD is "
            "received immediately while final collateral accounting "
            "takes 3.5 days."
        ),
        "source_ids": ["HHS2", "HHS3"],
        "tags": ["hive-to-hbd", "conversion", "collateral"],
    },
    "HH6": {
        "statement": (
            "HBD moved into savings remains in the user's Hive "
            "account, and a savings withdrawal takes three days."
        ),
        "source_ids": ["HHS2"],
        "tags": ["hbd", "savings", "withdrawal"],
    },
    "HH7": {
        "statement": (
            "The HBD savings interest rate is variable and is set "
            "by Hive witnesses."
        ),
        "source_ids": ["HHS2"],
        "tags": ["hbd", "savings", "interest"],
    },
}


_HIVE_HBD_UNSUPPORTED = {
    "HB1": (
        "HBD is designed to track one U.S. dollar; this static "
        "contract does not guarantee that its market price always "
        "equals exactly one U.S. dollar."
    ),
    "HB2": (
        "This static evidence contract does not establish a fixed "
        "current HBD savings interest rate."
    ),
    "HB3": (
        "The evidence contract does not support describing an "
        "HBD-to-HIVE conversion as instantaneous."
    ),
    "HB4": (
        "The evidence contract does not support describing final "
        "HIVE-to-HBD collateral settlement as instantaneous."
    ),
}


_RESOURCE_CREDIT_SOURCES = {
    "RCS1": {
        "title": "RC Bandwidth System",
        "publisher": "Hive Developer Portal",
        "url": (
            "https://developers.hive.io/tutorials-recipes/"
            "rc-bandwidth-system.html"
        ),
    },
    "RCS2": {
        "title": "Resource Credit System Developer Guide",
        "publisher": "Hive Developer Portal",
        "url": (
            "https://developers.hive.io/tutorials-python/"
            "rcdemo.html"
        ),
    },
}


_RESOURCE_CREDIT_EVIDENCE = {
    "RC1": {
        "statement": (
            "Each Hive account has a manabar called Resource Credits."
        ),
        "source_ids": ["RCS1"],
        "tags": ["resource-credits", "account", "manabar"],
    },
    "RC2": {
        "statement": (
            "Resource Credits are attached to a particular account "
            "and cannot be transferred."
        ),
        "source_ids": ["RCS1"],
        "tags": ["resource-credits", "account", "transfer"],
    },
    "RC3": {
        "statement": (
            "An account's maximum Resource Credits are proportional "
            "to its VESTS."
        ),
        "source_ids": ["RCS1"],
        "tags": ["resource-credits", "vests", "maximum"],
    },
    "RC4": {
        "statement": (
            "Transactions on Hive consume Resource Credits."
        ),
        "source_ids": ["RCS1"],
        "tags": ["resource-credits", "transactions"],
    },
    "RC5": {
        "statement": (
            "A transaction that would cause an account's Resource "
            "Credit balance to become negative is blocked."
        ),
        "source_ids": ["RCS1"],
        "tags": ["resource-credits", "transactions", "insufficient"],
    },
    "RC6": {
        "statement": (
            "Resource Credits regenerate over time."
        ),
        "source_ids": ["RCS1"],
        "tags": ["resource-credits", "regeneration"],
    },
    "RC7": {
        "statement": (
            "The Resource Credit system accounts for transaction "
            "resource usage including CPU cycles, state memory, and "
            "history size."
        ),
        "source_ids": ["RCS1"],
        "tags": ["resource-credits", "resources", "transactions"],
    },
}


_RESOURCE_CREDIT_UNSUPPORTED = {
    "RB1": (
        "Resource Credits are not a transferable token."
    ),
    "RB2": (
        "This static evidence contract does not establish a fixed "
        "Resource Credit cost that applies to every transaction."
    ),
    "RB3": (
        "This static evidence contract does not establish an "
        "account's current Resource Credit balance."
    ),
    "RB4": (
        "This static evidence contract does not establish the "
        "current Resource Credit cost of a specific transaction."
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
    "hive_power": {
        "topic": "hive_power",
        "retrieval_type": "protocol_evidence_contract",
        "contract_version": EVIDENCE_CONTRACT_VERSION,
        "evidence": _HIVE_POWER_EVIDENCE,
        "unsupported_details": _HIVE_POWER_UNSUPPORTED,
        "sources": _HIVE_POWER_SOURCES,
    },
    "hive_hbd": {
        "topic": "hive_hbd",
        "retrieval_type": "protocol_evidence_contract",
        "contract_version": EVIDENCE_CONTRACT_VERSION,
        "evidence": _HIVE_HBD_EVIDENCE,
        "unsupported_details": _HIVE_HBD_UNSUPPORTED,
        "sources": _HIVE_HBD_SOURCES,
    },
    "resource_credits": {
        "topic": "resource_credits",
        "retrieval_type": "protocol_evidence_contract",
        "contract_version": EVIDENCE_CONTRACT_VERSION,
        "evidence": _RESOURCE_CREDIT_EVIDENCE,
        "unsupported_details": _RESOURCE_CREDIT_UNSUPPORTED,
        "sources": _RESOURCE_CREDIT_SOURCES,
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
    "hive power": "hive_power",
    "hive_power": "hive_power",
    "vests": "hive_power",
    "vesting shares": "hive_power",
    "power up": "hive_power",
    "powering up": "hive_power",
    "power down": "hive_power",
    "powering down": "hive_power",
    "vests conversion": "hive_power",
    "hive and hbd": "hive_hbd",
    "hive hbd": "hive_hbd",
    "hive_hbd": "hive_hbd",
    "hbd": "hive_hbd",
    "hive backed dollar": "hive_hbd",
    "hbd savings": "hive_hbd",
    "hbd interest": "hive_hbd",
    "hbd to hive": "hive_hbd",
    "hive to hbd": "hive_hbd",
    "resource credit": "resource_credits",
    "resource credits": "resource_credits",
    "resource_credits": "resource_credits",
    "rc": "resource_credits",
    "rc mana": "resource_credits",
    "rc manabar": "resource_credits",
    "transaction rc": "resource_credits",
    "rc cost": "resource_credits",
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


_COVERAGE_RULES = {
    "witnesses": (
        {
            "aspect": "witnesses",
            "phrases": (
                "witness",
                "witnesses",
            ),
            "required_evidence_ids": (
                "P1",
                "P2",
            ),
        },
        {
            "aspect": "witness voting",
            "phrases": (
                "witness vote",
                "witness votes",
                "witness voting",
                "vote for witnesses",
                "voting for witnesses",
            ),
            "required_evidence_ids": (
                "P4",
                "P7",
            ),
        },
        {
            "aspect": "block production",
            "phrases": (
                "block production",
                "block producer",
                "block producers",
                "produce blocks",
                "producing blocks",
            ),
            "required_evidence_ids": (
                "P5",
            ),
        },
        {
            "aspect": "governance",
            "phrases": (
                "governance",
                "governed",
            ),
            "required_evidence_ids": (
                "P3",
                "P6",
            ),
        },
        {
            "aspect": "delegated proof of stake",
            "phrases": (
                "delegated proof of stake",
                "dpos",
            ),
            "required_evidence_ids": (
                "P3",
            ),
        },
    ),
    "hive_power": (
        {
            "aspect": "Hive Power and VESTS",
            "phrases": (
                "hive power",
                "vests",
                "vesting shares",
            ),
            "required_evidence_ids": (
                "HP1",
                "HP2",
            ),
        },
        {
            "aspect": "power up",
            "phrases": (
                "power up",
                "powering up",
            ),
            "required_evidence_ids": (
                "HP3",
            ),
        },
        {
            "aspect": "VESTS conversion",
            "phrases": (
                "convert vests",
                "vests conversion",
                "convert vesting shares",
                "how much hive power",
            ),
            "required_evidence_ids": (
                "HP4",
                "HP5",
            ),
        },
        {
            "aspect": "power down",
            "phrases": (
                "power down",
                "powering down",
            ),
            "required_evidence_ids": (
                "HP6",
            ),
        },
    ),
    "hive_hbd": (
        {
            "aspect": "HIVE and HBD",
            "phrases": (
                "hive and hbd",
                "hive hbd",
                "what is hive",
                "what are hive",
                "what is hbd",
                "hive backed dollar",
            ),
            "required_evidence_ids": (
                "HH1",
                "HH2",
            ),
        },
        {
            "aspect": "HBD to HIVE conversion",
            "phrases": (
                "hbd to hive",
                "convert hbd to hive",
                "hbd conversion to hive",
            ),
            "required_evidence_ids": (
                "HH2",
                "HH3",
                "HH4",
            ),
        },
        {
            "aspect": "HIVE to HBD conversion",
            "phrases": (
                "hive to hbd",
                "convert hive to hbd",
                "hive conversion to hbd",
            ),
            "required_evidence_ids": (
                "HH1",
                "HH2",
                "HH3",
                "HH5",
            ),
        },
        {
            "aspect": "HBD savings",
            "phrases": (
                "hbd savings",
                "hbd interest",
                "savings apr",
                "savings interest",
            ),
            "required_evidence_ids": (
                "HH2",
                "HH6",
                "HH7",
            ),
        },
    ),
    "resource_credits": (
        {
            "aspect": "Resource Credits",
            "phrases": (
                "resource credit",
                "resource credits",
                "rc mana",
                "rc manabar",
                "what is rc",
                "what are rc",
            ),
            "required_evidence_ids": (
                "RC1",
                "RC2",
                "RC3",
                "RC6",
            ),
        },
        {
            "aspect": "RC transfers",
            "phrases": (
                "transfer rc",
                "transfer resource credits",
                "send rc",
                "send resource credits",
            ),
            "required_evidence_ids": (
                "RC1",
                "RC2",
            ),
        },
        {
            "aspect": "maximum RC",
            "phrases": (
                "maximum rc",
                "max rc",
                "rc maximum",
                "maximum resource credits",
            ),
            "required_evidence_ids": (
                "RC1",
                "RC3",
            ),
        },
        {
            "aspect": "transactions and RC",
            "phrases": (
                "transaction rc",
                "rc transaction",
                "uses rc",
                "use rc",
                "insufficient rc",
                "not enough rc",
                "rc failure",
                "rc failed",
            ),
            "required_evidence_ids": (
                "RC4",
                "RC5",
                "RC7",
            ),
        },
        {
            "aspect": "RC regeneration",
            "phrases": (
                "rc regenerate",
                "rc regeneration",
                "regenerate rc",
                "resource credits regenerate",
            ),
            "required_evidence_ids": (
                "RC6",
            ),
        },
        {
            "aspect": "current RC state",
            "phrases": (
                "current rc",
                "rc balance",
                "how much rc do i have",
                "how much rc does my account have",
                "current resource credits",
            ),
            "required_evidence_ids": (
                "RC1",
            ),
        },
        {
            "aspect": "specific RC cost",
            "phrases": (
                "rc cost",
                "transaction cost in rc",
                "how much rc will",
                "how much rc does",
            ),
            "required_evidence_ids": (
                "RC4",
                "RC7",
            ),
        },
    ),
}


def required_evidence_coverage(
    topic: str,
    question: str,
) -> dict[str, list[str]]:
    """
    Return evidence IDs required by concepts explicitly requested.

    Coverage rules are deterministic. Qwen may select evidence IDs, but
    it may not omit reviewed evidence required for a concept that appears
    in the user's question.
    """

    packet = get_hive_protocol_knowledge(topic)
    canonical_topic = packet["topic"]

    if not isinstance(question, str):
        raise ValueError("Question must be a string.")

    normalized = " ".join(
        question.strip().lower().replace("-", " ").split()
    )

    if not normalized:
        raise ValueError("Question is empty.")

    rules = _COVERAGE_RULES.get(canonical_topic)

    if rules is None:
        raise InvalidEvidenceSelection(
            f"No coverage rules for topic: {canonical_topic}"
        )

    coverage = {}

    for rule in rules:
        if any(
            phrase in normalized
            for phrase in rule["phrases"]
        ):
            coverage[rule["aspect"]] = list(
                rule["required_evidence_ids"]
            )

    if not coverage:
        raise InvalidEvidenceSelection(
            "The question did not match a supported coverage aspect."
        )

    return coverage


def validate_evidence_coverage(
    topic: str,
    question: str,
    evidence_ids: list[str],
) -> dict[str, list[str]]:
    """
    Validate selected IDs and enforce requested-concept coverage.

    Returns the matched coverage map when complete. Missing evidence
    fails closed with an error naming the incomplete aspects and IDs.
    """

    validated = validate_evidence_ids(
        topic,
        evidence_ids,
    )

    coverage = required_evidence_coverage(
        topic,
        question,
    )

    selected = set(validated)
    missing_by_aspect = {}

    for aspect, required_ids in coverage.items():
        missing = [
            evidence_id
            for evidence_id in required_ids
            if evidence_id not in selected
        ]

        if missing:
            missing_by_aspect[aspect] = missing

    if missing_by_aspect:
        details = "; ".join(
            f"{aspect}: {', '.join(missing)}"
            for aspect, missing in missing_by_aspect.items()
        )

        raise InvalidEvidenceSelection(
            "Incomplete evidence coverage: "
            f"{details}"
        )

    return coverage
