"""Deterministic constructors for proven Ask Hive evidence plans."""

from __future__ import annotations

import re

from app.account_resolver import (
    detect_bare_account_candidate,
)
from app.evidence_planner import (
    EvidenceDepth,
    EvidenceKind,
    EvidenceNeed,
    QuestionPlan,
    SynthesisMode,
    SynthesisPlan,
)


_EXPLICIT_ACCOUNT_PATTERN = re.compile(
    r"(?<![a-z0-9.-])@"
    r"([a-z](?:[a-z0-9.-]{1,62}[a-z0-9])?)\b",
    re.IGNORECASE,
)


def _account_candidate(
    question: str,
) -> str | None:
    match = _EXPLICIT_ACCOUNT_PATTERN.search(
        question
    )

    if match:
        return match.group(1).lower()

    return detect_bare_account_candidate(
        question
    )


def _normalized(
    question: str,
) -> str:
    return " ".join(
        question.lower().replace("-", " ").split()
    )


def _plan_active_witnesses_and_protocol(
    question: str,
    normalized: str,
) -> QuestionPlan | None:
    """
    Plan a current Hive witness overview that requires both
    live active-witness state and reviewed witness protocol facts.
    """

    has_hive_context = (
        "hive" in normalized
    )

    has_witness_subject = (
        "witness" in normalized
        or "witnesses" in normalized
    )

    has_current_context = any(
        term in normalized
        for term in (
            "current",
            "currently",
            "active",
            "live",
        )
    )

    wants_overview = any(
        phrase in normalized
        for phrase in (
            "tell me about",
            "about the witnesses",
            "about hive witnesses",
        )
    )

    if not (
        has_hive_context
        and has_witness_subject
        and has_current_context
        and wants_overview
    ):
        return None

    return QuestionPlan(
        original_question=question,
        evidence_needs=(
            EvidenceNeed(
                need_id="active_witnesses",
                kind=EvidenceKind.HIVE_LIVE,
                subject=(
                    "current active Hive witnesses"
                ),
                depth=EvidenceDepth.DIRECT,
                requires_current_state=True,
            ),
            EvidenceNeed(
                need_id="witness_protocol",
                kind=EvidenceKind.HIVE_PROTOCOL,
                subject="Hive witness protocol",
                topic="witnesses",
            ),
        ),
        synthesis=SynthesisPlan(
            mode=SynthesisMode.SUMMARY,
            need_ids=(
                "active_witnesses",
                "witness_protocol",
            ),
            preserve_provenance=True,
        ),
    )


def _plan_witness_and_protocol(
    question: str,
    normalized: str,
) -> QuestionPlan | None:
    has_current_witness = (
        "who is producing hive blocks right now"
        in normalized
        or (
            "witness" in normalized
            and "right now" in normalized
        )
    )

    has_protocol_need = (
        "what does a witness do" in normalized
        or "witness protocol" in normalized
    )

    if not (
        has_current_witness
        and has_protocol_need
    ):
        return None

    return QuestionPlan(
        original_question=question,
        evidence_needs=(
            EvidenceNeed(
                need_id="current_witness",
                kind=EvidenceKind.HIVE_LIVE,
                subject="current Hive block producer",
                requires_current_state=True,
            ),
            EvidenceNeed(
                need_id="witness_protocol",
                kind=EvidenceKind.HIVE_PROTOCOL,
                subject="Hive witness protocol",
                topic="witnesses",
            ),
        ),
        synthesis=SynthesisPlan(
            mode=SynthesisMode.SUMMARY,
            need_ids=(
                "current_witness",
                "witness_protocol",
            ),
            preserve_provenance=True,
        ),
    )


def _plan_account_rc_and_protocol(
    question: str,
    normalized: str,
) -> QuestionPlan | None:
    account = _account_candidate(question)

    if not account:
        return None

    has_rc = (
        "resource credit" in normalized
        or "resource credits" in normalized
    )

    has_current_state = any(
        phrase in normalized
        for phrase in (
            "currently have enough",
            "current resource credit",
            "current resource credits",
            "rc balance",
        )
    )

    has_protocol_need = any(
        phrase in normalized
        for phrase in (
            "what causes resource credits to recover",
            "resource credits to recover",
            "resource credits recover",
            "resource credits regenerate",
            "rc recharge",
        )
    )

    if not (
        has_rc
        and has_current_state
        and has_protocol_need
    ):
        return None

    return QuestionPlan(
        original_question=question,
        evidence_needs=(
            EvidenceNeed(
                need_id="account_rc",
                kind=EvidenceKind.HIVE_LIVE,
                subject="Resource Credit state",
                account=account,
                requires_current_state=True,
            ),
            EvidenceNeed(
                need_id="rc_protocol",
                kind=EvidenceKind.HIVE_PROTOCOL,
                subject="Resource Credit regeneration",
                topic="resource_credits",
            ),
        ),
        synthesis=SynthesisPlan(
            mode=SynthesisMode.SUMMARY,
            need_ids=(
                "account_rc",
                "rc_protocol",
            ),
            preserve_provenance=True,
        ),
    )


def _plan_ollama_research(
    question: str,
    normalized: str,
) -> QuestionPlan | None:
    is_research = (
        "research" in normalized
        and "ollama" in normalized
        and "release" in normalized
    )

    wants_source_material = any(
        phrase in normalized
        for phrase in (
            "release information itself",
            "release notes",
            "rather than roundup",
        )
    )

    if not (
        is_research
        and wants_source_material
    ):
        return None

    return QuestionPlan(
        original_question=question,
        evidence_needs=(
            EvidenceNeed(
                need_id="ollama_release",
                kind=EvidenceKind.WEB_RESEARCH,
                subject="latest Ollama release",
                query=(
                    "site:github.com/ollama/ollama/releases "
                    "Ollama release notes"
                ),
                depth=EvidenceDepth.EXTRACT,
                preferred_domains=(
                    "github.com/ollama/ollama",
                ),
                requires_primary_sources=True,
            ),
        ),
        synthesis=SynthesisPlan(
            mode=SynthesisMode.SUMMARY,
            need_ids=("ollama_release",),
            preserve_provenance=True,
        ),
    )


def _plan_comment_themes(
    question: str,
    normalized: str,
) -> QuestionPlan | None:
    account = _account_candidate(question)

    if not account:
        return None

    has_hive_context = (
        "hive" in normalized
    )

    has_conversation_intent = any(
        phrase in normalized
        for phrase in (
            "talking to people about",
            "talking about in comments",
            "discussing with people",
            "discussing in comments",
            "conversations",
            "discussions in comments",
        )
    )

    if not (
        has_hive_context
        and has_conversation_intent
    ):
        return None

    return QuestionPlan(
        original_question=question,
        evidence_needs=(
            EvidenceNeed(
                need_id="recent_conversations",
                kind=EvidenceKind.HIVE_CONTENT,
                subject="recent authored comments",
                account=account,
                depth=EvidenceDepth.DIRECT,
            ),
        ),
        synthesis=SynthesisPlan(
            mode=SynthesisMode.THEMATIC,
            need_ids=("recent_conversations",),
            preserve_provenance=True,
            require_bounded_language=True,
            allow_model_synthesis=True,
            fallback_to_deterministic=True,
        ),
    )


def _plan_hive_rc_and_ethereum(
    question: str,
    normalized: str,
) -> QuestionPlan | None:
    has_hive_rc = (
        "hive" in normalized
        and "resource credit" in normalized
    )

    has_comparison = (
        "compare" in normalized
        or "comparison" in normalized
    )

    has_external_need = any(
        phrase in normalized
        for phrase in (
            "another current blockchain",
            "another blockchain",
            "external research",
            "transaction access",
        )
    )

    if not (
        has_hive_rc
        and has_comparison
        and has_external_need
    ):
        return None

    return QuestionPlan(
        original_question=question,
        evidence_needs=(
            EvidenceNeed(
                need_id="hive_rc_protocol",
                kind=EvidenceKind.HIVE_PROTOCOL,
                subject=(
                    "Hive Resource Credit "
                    "transaction access"
                ),
                topic="resource_credits",
            ),
            EvidenceNeed(
                need_id="ethereum_access",
                kind=EvidenceKind.WEB_RESEARCH,
                subject="Ethereum transaction access",
                query=(
                    "site:ethereum.org "
                    "transaction fees gas"
                ),
                depth=EvidenceDepth.EXTRACT,
                preferred_domains=(
                    "ethereum.org",
                ),
                requires_primary_sources=True,
            ),
        ),
        synthesis=SynthesisPlan(
            mode=SynthesisMode.COMPARISON,
            need_ids=(
                "hive_rc_protocol",
                "ethereum_access",
            ),
            preserve_provenance=True,
            require_visible_source_separation=True,
        ),
    )


_PLAN_CONSTRUCTORS = (
    _plan_active_witnesses_and_protocol,
    _plan_hive_rc_and_ethereum,
    _plan_account_rc_and_protocol,
    _plan_witness_and_protocol,
    _plan_ollama_research,
    _plan_comment_themes,
)


def plan_question(
    question: str,
    context=None,
) -> QuestionPlan | None:
    """
    Deterministically map a high-confidence proven question family
    into an evidence plan.

    This function performs no retrieval and does not validate that
    a detected Hive account actually exists.
    """

    if not isinstance(question, str):
        return None

    question = question.strip()

    if not question:
        return None

    normalized = _normalized(question)

    for constructor in _PLAN_CONSTRUCTORS:
        plan = constructor(
            question,
            normalized,
        )

        if plan is not None:
            return plan

    return None
