"""Strict experimental dispatch for typed Ask Hive evidence needs."""

from __future__ import annotations

from collections.abc import Callable

from app.evidence_planner import (
    EvidenceBundle,
    EvidenceKind,
    EvidenceNeed,
    QuestionPlan,
)


class EvidenceExecutionError(RuntimeError):
    """Raised when an evidence need cannot be safely executed."""


EvidenceExecutor = Callable[
    [EvidenceNeed],
    EvidenceBundle,
]


def _validate_bundle(
    need: EvidenceNeed,
    bundle: object,
) -> EvidenceBundle:
    if not isinstance(bundle, EvidenceBundle):
        raise EvidenceExecutionError(
            "Evidence executor returned an invalid result."
        )

    if bundle.need_id != need.need_id:
        raise EvidenceExecutionError(
            "Evidence bundle need ID does not match "
            "the executed need."
        )

    if bundle.kind != need.kind:
        raise EvidenceExecutionError(
            "Evidence bundle kind does not match "
            "the executed need."
        )

    if not bundle.grounded:
        raise EvidenceExecutionError(
            "Evidence executor returned an "
            "ungrounded bundle."
        )

    return bundle


def execute_evidence_need(
    need: EvidenceNeed,
    *,
    current_witness_executor: EvidenceExecutor,
    witness_protocol_executor: EvidenceExecutor,
    active_witnesses_executor: EvidenceExecutor | None = None,
) -> EvidenceBundle:
    """
    Execute one explicitly supported witness evidence need.

    Dispatch is intentionally strict. EvidenceKind alone never
    selects an executor because each kind can represent multiple
    independent retrieval capabilities.
    """

    if not isinstance(need, EvidenceNeed):
        raise EvidenceExecutionError(
            "Executor requires an EvidenceNeed."
        )

    if (
        need.need_id == "active_witnesses"
        and need.kind == EvidenceKind.HIVE_LIVE
    ):
        if active_witnesses_executor is None:
            raise EvidenceExecutionError(
                "No active-witnesses executor "
                "is registered."
            )

        bundle = active_witnesses_executor(
            need
        )

        return _validate_bundle(
            need,
            bundle,
        )

    if (
        need.need_id == "current_witness"
        and need.kind == EvidenceKind.HIVE_LIVE
    ):
        bundle = current_witness_executor(
            need
        )

        return _validate_bundle(
            need,
            bundle,
        )

    if (
        need.need_id == "witness_protocol"
        and need.kind == EvidenceKind.HIVE_PROTOCOL
    ):
        bundle = witness_protocol_executor(
            need
        )

        return _validate_bundle(
            need,
            bundle,
        )

    raise EvidenceExecutionError(
        "No strict executor is registered for "
        f"evidence need {need.need_id!r} "
        f"with kind {need.kind.value!r}."
    )

def execute_question_plan(
    plan: QuestionPlan,
    *,
    current_witness_executor: EvidenceExecutor,
    witness_protocol_executor: EvidenceExecutor,
    active_witnesses_executor: EvidenceExecutor | None = None,
) -> tuple[EvidenceBundle, ...]:
    """
    Execute every evidence need in validated plan order.

    Execution is fail-closed: one unsupported or invalid need
    aborts the complete plan. This function performs no synthesis.
    """

    if not isinstance(plan, QuestionPlan):
        raise EvidenceExecutionError(
            "Plan executor requires a QuestionPlan."
        )

    bundles = []

    for need in plan.evidence_needs:
        bundle = execute_evidence_need(
            need,
            current_witness_executor=(
                current_witness_executor
            ),
            witness_protocol_executor=(
                witness_protocol_executor
            ),
            active_witnesses_executor=(
                active_witnesses_executor
            ),
        )

        bundles.append(bundle)

    if len(bundles) != len(
        plan.evidence_needs
    ):
        raise EvidenceExecutionError(
            "Plan execution did not produce one "
            "bundle per evidence need."
        )

    expected_ids = tuple(
        need.need_id
        for need in plan.evidence_needs
    )

    result_ids = tuple(
        bundle.need_id
        for bundle in bundles
    )

    if result_ids != expected_ids:
        raise EvidenceExecutionError(
            "Evidence bundle order does not match "
            "the question plan."
        )

    return tuple(bundles)

