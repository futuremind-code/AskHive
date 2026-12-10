"""Typed planning contracts for Ask Hive evidence orchestration."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class EvidenceKind(str, Enum):
    """The authority/domain from which evidence should come."""

    HIVE_PROTOCOL = "hive_protocol"
    HIVE_LIVE = "hive_live"
    HIVE_ACCOUNT = "hive_account"
    HIVE_CONTENT = "hive_content"
    WEB_RESEARCH = "web_research"


class EvidenceDepth(str, Enum):
    """How deeply an evidence source should be inspected."""

    DIRECT = "direct"
    SEARCH = "search"
    EXTRACT = "extract"


class EvidenceScope(str, Enum):
    """Completeness boundary attached to retrieved evidence."""

    EXACT = "exact"
    BOUNDED_SAMPLE = "bounded_sample"
    SEARCH_RESULTS = "search_results"
    STATIC_CONTRACT = "static_contract"


class SynthesisMode(str, Enum):
    """How completed evidence bundles should be presented."""

    DIRECT = "direct"
    SUMMARY = "summary"
    COMPARISON = "comparison"
    THEMATIC = "thematic"


class EvidenceNeed(BaseModel):
    """
    One independently satisfiable information requirement.

    Describes what evidence is needed without naming the executor
    or tool that must obtain it.
    """

    need_id: str = Field(min_length=1)

    kind: EvidenceKind

    subject: str = Field(min_length=1)

    account: str | None = None

    topic: str | None = None

    query: str | None = None

    depth: EvidenceDepth = EvidenceDepth.DIRECT

    preferred_domains: tuple[str, ...] = ()

    requires_current_state: bool = False

    requires_primary_sources: bool = False


class EvidenceBundle(BaseModel):
    """
    Evidence produced by satisfying one EvidenceNeed.

    Provenance and evidence boundaries remain attached to the
    retrieved material through synthesis.
    """

    need_id: str = Field(min_length=1)

    kind: EvidenceKind

    source: str = Field(min_length=1)

    retrieval_type: str = Field(min_length=1)

    grounded: bool = True

    scope: EvidenceScope

    account: str | None = None

    topic: str | None = None

    tools_used: tuple[str, ...] = ()

    evidence: dict[str, Any]

    limitations: tuple[str, ...] = ()


class SynthesisPlan(BaseModel):
    """
    Rules for turning independently retrieved EvidenceBundles into
    a user-facing answer.
    """

    mode: SynthesisMode = SynthesisMode.DIRECT

    need_ids: tuple[str, ...] = ()

    preserve_provenance: bool = True

    require_visible_source_separation: bool = False

    require_bounded_language: bool = False

    allow_model_synthesis: bool = True

    fallback_to_deterministic: bool = True


class QuestionPlan(BaseModel):
    """
    Complete evidence plan derived from one user question.

    Planning and execution intentionally remain separate.
    """

    original_question: str = Field(min_length=1)

    evidence_needs: tuple[EvidenceNeed, ...] = ()

    synthesis: SynthesisPlan

    deterministic: bool = True

    @model_validator(mode="after")
    def validate_plan_coherence(self):
        need_ids = tuple(
            need.need_id
            for need in self.evidence_needs
        )

        if len(set(need_ids)) != len(need_ids):
            raise ValueError(
                "Evidence need IDs must be unique."
            )

        synthesis_ids = self.synthesis.need_ids

        if (
            len(set(synthesis_ids))
            != len(synthesis_ids)
        ):
            raise ValueError(
                "Synthesis evidence need IDs "
                "must be unique."
            )

        need_id_set = set(need_ids)
        synthesis_id_set = set(synthesis_ids)

        unknown_ids = (
            synthesis_id_set - need_id_set
        )

        if unknown_ids:
            raise ValueError(
                "Synthesis references an unknown "
                "evidence need."
            )

        unused_ids = (
            need_id_set - synthesis_id_set
        )

        if unused_ids:
            raise ValueError(
                "Every evidence need must participate "
                "in synthesis."
            )

        if (
            self.synthesis.require_visible_source_separation
            and len(need_ids) < 2
        ):
            raise ValueError(
                "Visible source separation requires "
                "multiple evidence needs."
            )

        if (
            not need_ids
            and self.synthesis.mode
            != SynthesisMode.DIRECT
        ):
            raise ValueError(
                "An evidence-free plan must use "
                "direct synthesis."
            )

        return self
