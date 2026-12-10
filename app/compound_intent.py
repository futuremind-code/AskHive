"""Deterministic detection of high-confidence compound Ask Hive intents."""

from __future__ import annotations

from enum import Enum


class CompoundIntent(str, Enum):
    LIVE_WITNESS_AND_PROTOCOL = (
        "live_witness_and_protocol"
    )
    LIVE_ACCOUNT_RC_AND_PROTOCOL = (
        "live_account_rc_and_protocol"
    )
    HIVE_RC_AND_WEB_COMPARISON = (
        "hive_rc_and_web_comparison"
    )


def _normalize(message: str) -> str:
    return " ".join(
        message.strip().lower().replace("-", " ").split()
    )


def detect_compound_intent(
    message: str,
) -> CompoundIntent | None:
    """
    Detect requests that clearly require more than one authoritative
    evidence source.

    Single-purpose requests deliberately return None so existing
    specialized routes continue to own them.
    """

    if not isinstance(message, str):
        return None

    normalized = _normalize(message)

    if not normalized:
        return None

    live_terms = (
        "current",
        "currently",
        "right now",
        "active",
        "live",
    )

    has_live_intent = any(
        term in normalized
        for term in live_terms
    )

    # -------------------------------------------------------------
    # Current witness/block-producer state + witness explanation
    # -------------------------------------------------------------

    witness_subject = any(
        phrase in normalized
        for phrase in (
            "witness",
            "witnesses",
            "block producer",
            "block producers",
            "producing hive blocks",
            "producing the hive block",
            "producing the current hive block",
        )
    )

    witness_protocol_intent = any(
        phrase in normalized
        for phrase in (
            "what does a witness do",
            "what do witnesses do",
            "what is a witness",
            "explain witness",
            "explain witnesses",
            "role of a witness",
            "role of witnesses",
            "tell me about the witnesses",
            "tell me about the current hive witnesses",
            "tell me about current hive witnesses",
        )
    )

    if (
        has_live_intent
        and witness_subject
        and witness_protocol_intent
    ):
        return CompoundIntent.LIVE_WITNESS_AND_PROTOCOL

    # -------------------------------------------------------------
    # Hive RC protocol + external blockchain comparison
    # -------------------------------------------------------------

    hive_rc_subject = (
        "hive" in normalized
        and any(
            phrase in normalized
            for phrase in (
                "resource credit",
                "resource credits",
                "rc model",
            )
        )
    )

    comparison_intent = any(
        phrase in normalized
        for phrase in (
            "compare",
            "compared with",
            "compared to",
            "comparison",
        )
    )

    external_blockchain_subject = any(
        phrase in normalized
        for phrase in (
            "another current blockchain",
            "another blockchain",
            "other blockchain",
            "external research",
            "transaction access model",
            "handles transaction access",
        )
    )

    if (
        hive_rc_subject
        and comparison_intent
        and external_blockchain_subject
    ):
        return CompoundIntent.HIVE_RC_AND_WEB_COMPARISON

    # -------------------------------------------------------------
    # Current account RC state + RC protocol/recovery explanation
    # -------------------------------------------------------------

    has_account = "@" in normalized

    rc_subject = any(
        phrase in normalized
        for phrase in (
            "resource credit",
            "resource credits",
            "rc balance",
            "rc mana",
            "rc manabar",
        )
    )

    rc_protocol_intent = any(
        phrase in normalized
        for phrase in (
            "what causes resource credits to recover",
            "what causes resource credit to recover",
            "how resource credits recover",
            "how resource credit recovers",
            "how resource credits regenerate",
            "how resource credit regenerates",
            "rc regeneration",
            "rc regenerate",
        )
    )

    if (
        has_account
        and has_live_intent
        and rc_subject
        and rc_protocol_intent
    ):
        return CompoundIntent.LIVE_ACCOUNT_RC_AND_PROTOCOL

    return None
