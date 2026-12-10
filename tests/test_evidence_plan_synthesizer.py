import unittest

from app.evidence_plan_synthesizer import (
    EvidenceSynthesisError,
    synthesize_witness_plan,
)
from app.evidence_planner import (
    EvidenceBundle,
    EvidenceKind,
    EvidenceScope,
    QuestionPlan,
    SynthesisMode,
    SynthesisPlan,
    EvidenceNeed,
)


def witness_plan():
    return QuestionPlan(
        original_question=(
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        ),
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


def live_bundle(
    witness="example-witness",
    grounded=True,
):
    return EvidenceBundle(
        need_id="current_witness",
        kind=EvidenceKind.HIVE_LIVE,
        source="Hive blockchain public API",
        retrieval_type="witness_state",
        grounded=grounded,
        scope=EvidenceScope.EXACT,
        tools_used=(
            "get_current_hive_witness_state",
        ),
        evidence={
            "dynamic_global_properties": {
                "head_block_number": 123456,
                "current_witness": witness,
            },
            "active_witnesses": [
                witness,
                "alice",
            ],
        },
    )


def protocol_bundle(
    grounded=True,
):
    packet = {
        "contract_version": 1,
        "retrieval_type": (
            "protocol_evidence_contract"
        ),
        "requested_topic": "witnesses",
        "topic": "witnesses",
        "evidence": {
            "P1": {
                "statement": (
                    "Hive witnesses are also referred "
                    "to as block producers."
                ),
                "source_ids": ["S1"],
                "tags": [
                    "witnesses",
                    "block-production",
                ],
            },
            "P2": {
                "statement": (
                    "Witnesses contribute to Hive's "
                    "decentralization and participate "
                    "in blockchain consensus."
                ),
                "source_ids": ["S1"],
                "tags": [
                    "witnesses",
                    "consensus",
                    "decentralization",
                ],
            },
            "P3": {
                "statement": (
                    "Hive describes its blockchain as "
                    "secured through Delegated Proof "
                    "of Stake."
                ),
                "source_ids": ["S2"],
                "tags": [
                    "governance",
                    "dpos",
                ],
            },
            "P4": {
                "statement": (
                    "Hive describes witnesses as "
                    "stakeholder-elected."
                ),
                "source_ids": ["S2"],
                "tags": [
                    "witnesses",
                    "witness-voting",
                    "governance",
                ],
            },
            "P5": {
                "statement": (
                    "Hive states that witnesses produce "
                    "blocks every three seconds."
                ),
                "source_ids": ["S2"],
                "tags": [
                    "witnesses",
                    "block-production",
                ],
            },
            "P6": {
                "statement": (
                    "Hive states that staked HIVE is "
                    "used to vote on governance."
                ),
                "source_ids": ["S2"],
                "tags": [
                    "governance",
                    "staking",
                ],
            },
            "P7": {
                "statement": (
                    "The Hive protocol defines an "
                    "account_witness_vote operation for "
                    "account witness voting."
                ),
                "source_ids": ["S3"],
                "tags": [
                    "witness-voting",
                    "operations",
                ],
            },
        },
        "sources": {
            "S1": {
                "publisher": (
                    "Hive Developer Portal"
                ),
                "title": "Witness node",
                "url": (
                    "https://developers.hive.io/"
                    "nodeop/witness-node.html"
                ),
            },
            "S2": {
                "publisher": "Hive",
                "title": "Hive Blockchain",
                "url": "https://hive.io/",
            },
            "S3": {
                "publisher": (
                    "Hive Developer Portal"
                ),
                "title": "Broadcast Operations",
                "url": (
                    "https://developers.hive.io/"
                    "apidefinitions/broadcast-ops.html"
                ),
            },
        },
        "unsupported_details": {
            "U1": (
                "The evidence contract does not "
                "establish that witnesses are "
                "selected randomly."
            ),
            "U7": (
                "Current active witnesses and the "
                "current schedule require live "
                "blockchain state rather than "
                "protocol evidence."
            ),
        },
    }

    return EvidenceBundle(
        need_id="witness_protocol",
        kind=EvidenceKind.HIVE_PROTOCOL,
        source="Reviewed Hive protocol evidence",
        retrieval_type=(
            "protocol_evidence_contract"
        ),
        grounded=grounded,
        scope=EvidenceScope.STATIC_CONTRACT,
        topic="witnesses",
        tools_used=(
            "get_hive_protocol_facts",
        ),
        evidence=packet,
        limitations=tuple(
            packet["unsupported_details"].values()
        ),
    )


class DeterministicWitnessSynthesisTests(unittest.TestCase):
    def test_synthesizes_live_and_protocol_evidence(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol_bundle(),
            ),
        )

        self.assertTrue(result.grounded)

        self.assertEqual(
            result.retrieval_type,
            "planned_witness_evidence",
        )

        self.assertEqual(
            result.tools_used,
            (
                "get_current_hive_witness_state",
                "get_hive_protocol_facts",
            ),
        )

        self.assertIn(
            "@example-witness",
            result.answer,
        )
        self.assertIn(
            "## Current Hive state",
            result.answer,
        )
        self.assertIn(
            "## Witness protocol",
            result.answer,
        )
        self.assertIn(
            "## Evidence boundaries",
            result.answer,
        )

    def test_current_witness_comes_only_from_live_bundle(self):
        protocol = protocol_bundle()

        protocol.evidence["evidence"]["P1"][
            "statement"
        ] = (
            "The current witness is @wrong-protocol-value."
        )

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle("real-live-witness"),
                    protocol,
                ),
            )

    def test_internal_protocol_ids_are_hidden(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol_bundle(),
            ),
        )

        for evidence_id in (
            "P1",
            "P2",
            "P3",
            "P4",
            "P5",
            "P6",
            "P7",
        ):
            self.assertNotIn(
                f"[{evidence_id}]",
                result.answer,
            )

        self.assertIn(
            "[S1]",
            result.answer,
        )
        self.assertIn(
            "[S2]",
            result.answer,
        )


    def test_protocol_claims_come_from_contract_statements(self):
        protocol = protocol_bundle()

        expected = tuple(
            protocol.evidence["evidence"][
                evidence_id
            ]["statement"]
            for evidence_id in (
                "P1",
                "P2",
                "P4",
                "P5",
            )
        )

        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol,
            ),
        )

        for statement in expected:
            self.assertIn(
                statement,
                result.answer,
            )

    def test_unsupported_details_are_boundaries_not_claims(self):
        protocol = protocol_bundle()

        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol,
            ),
        )

        self.assertIn(
            "## Evidence boundaries",
            result.answer,
        )

        self.assertIn(
            (
                "The evidence contract does not "
                "establish that witnesses are "
                "selected randomly."
            ),
            result.answer,
        )

        self.assertNotIn(
            "Witnesses are selected randomly.",
            result.answer,
        )

    def test_finds_bundles_by_identity_not_position(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                protocol_bundle(),
                live_bundle(),
            ),
        )

        self.assertTrue(result.grounded)
        self.assertIn(
            "@example-witness",
            result.answer,
        )

    def test_synthesis_is_deterministic(self):
        plan = witness_plan()
        bundles = (
            live_bundle(),
            protocol_bundle(),
        )

        first = synthesize_witness_plan(
            plan,
            bundles,
        )
        second = synthesize_witness_plan(
            plan,
            bundles,
        )

        self.assertEqual(
            first,
            second,
        )


class DeterministicWitnessSynthesisSafetyTests(
    unittest.TestCase
):
    def test_rejects_missing_live_bundle(self):
        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    protocol_bundle(),
                ),
            )

    def test_rejects_missing_protocol_bundle(self):
        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                ),
            )

    def test_rejects_duplicate_bundle_identity(self):
        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                    live_bundle(),
                    protocol_bundle(),
                ),
            )

    def test_rejects_wrong_live_kind(self):
        bad = live_bundle()

        bad = bad.model_copy(
            update={
                "kind": EvidenceKind.HIVE_PROTOCOL,
            }
        )

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    bad,
                    protocol_bundle(),
                ),
            )

    def test_rejects_wrong_protocol_kind(self):
        bad = protocol_bundle()

        bad = bad.model_copy(
            update={
                "kind": EvidenceKind.HIVE_LIVE,
            }
        )

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                    bad,
                ),
            )

    def test_rejects_ungrounded_live_bundle(self):
        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(
                        grounded=False
                    ),
                    protocol_bundle(),
                ),
            )

    def test_rejects_ungrounded_protocol_bundle(self):
        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                    protocol_bundle(
                        grounded=False
                    ),
                ),
            )

    def test_rejects_missing_current_witness_value(self):
        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(witness=""),
                    protocol_bundle(),
                ),
            )

    def test_rejects_missing_required_protocol_evidence(self):
        protocol = protocol_bundle()

        protocol.evidence["evidence"].pop(
            "P4"
        )

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                    protocol,
                ),
            )

    def test_rejects_wrong_synthesis_mode(self):
        plan = witness_plan().model_copy(
            update={
                "synthesis": SynthesisPlan(
                    mode=SynthesisMode.COMPARISON,
                    need_ids=(
                        "current_witness",
                        "witness_protocol",
                    ),
                ),
            }
        )

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                plan,
                (
                    live_bundle(),
                    protocol_bundle(),
                ),
            )

    def test_rejects_non_question_plan(self):
        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                {"not": "a plan"},
                (
                    live_bundle(),
                    protocol_bundle(),
                ),
            )


if __name__ == "__main__":
    unittest.main()


class DeterministicWitnessSourceCitationTests(
    unittest.TestCase
):
    def test_protocol_statements_use_source_citations(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol_bundle(),
            ),
        )

        self.assertIn(
            (
                "Hive witnesses are also referred "
                "to as block producers. [S1]"
            ),
            result.answer,
        )
        self.assertIn(
            (
                "Witnesses contribute to Hive's "
                "decentralization and participate "
                "in blockchain consensus. [S1]"
            ),
            result.answer,
        )
        self.assertIn(
            (
                "Hive describes witnesses as "
                "stakeholder-elected. [S2]"
            ),
            result.answer,
        )
        self.assertIn(
            (
                "Hive states that witnesses produce "
                "blocks every three seconds. [S2]"
            ),
            result.answer,
        )

    def test_renders_only_used_official_sources(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol_bundle(),
            ),
        )

        self.assertIn(
            "## Official sources",
            result.answer,
        )
        self.assertIn(
            "[S1] Witness node",
            result.answer,
        )
        self.assertIn(
            "Hive Developer Portal",
            result.answer,
        )
        self.assertIn(
            "[S2] Hive Blockchain",
            result.answer,
        )

        # P7 is not selected, so its S3 source
        # should not be rendered.
        self.assertNotIn(
            "[S3] Broadcast Operations",
            result.answer,
        )

    def test_renders_source_links(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol_bundle(),
            ),
        )

        self.assertIn(
            "https://developers.hive.io/",
            result.answer,
        )
        self.assertIn(
            "https://hive.io/",
            result.answer,
        )

    def test_deduplicates_shared_source_ids(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol_bundle(),
            ),
        )

        source_section = result.answer.split(
            "## Official sources",
            1,
        )[1]

        self.assertEqual(
            source_section.count("[S1]"),
            1,
        )
        self.assertEqual(
            source_section.count("[S2]"),
            1,
        )

    def test_internal_protocol_ids_are_not_user_visible(self):
        result = synthesize_witness_plan(
            witness_plan(),
            (
                live_bundle(),
                protocol_bundle(),
            ),
        )

        for evidence_id in (
            "P1",
            "P2",
            "P4",
            "P5",
        ):
            self.assertNotIn(
                f"[{evidence_id}]",
                result.answer,
            )

    def test_rejects_missing_referenced_source(self):
        protocol = protocol_bundle()

        protocol.evidence["sources"].pop(
            "S1"
        )

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                    protocol,
                ),
            )

    def test_rejects_protocol_item_without_source_ids(self):
        protocol = protocol_bundle()

        protocol.evidence["evidence"]["P1"][
            "source_ids"
        ] = []

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                    protocol,
                ),
            )

    def test_rejects_invalid_source_record(self):
        protocol = protocol_bundle()

        protocol.evidence["sources"]["S1"] = {
            "publisher": "",
            "title": "",
            "url": "",
        }

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_witness_plan(
                witness_plan(),
                (
                    live_bundle(),
                    protocol,
                ),
            )


class ActiveWitnessOverviewSynthesisTests(unittest.TestCase):
    def active_bundle(self):
        return EvidenceBundle(
            need_id="active_witnesses",
            kind=EvidenceKind.HIVE_LIVE,
            source="Hive blockchain public API",
            retrieval_type="witness_state",
            grounded=True,
            scope=EvidenceScope.EXACT,
            tools_used=(
                "get_current_hive_witness_state",
            ),
            evidence={
                "dynamic_global_properties": {
                    "current_witness": "alice",
                    "head_block_number": 123456,
                },
                "active_witnesses": [
                    "alice",
                    "bob",
                    "carol",
                ],
            },
        )

    def mixed_plan(self):
        return QuestionPlan(
            original_question=(
                "tell me about the witnesses "
                "on hive currently"
            ),
            evidence_needs=(
                EvidenceNeed(
                    need_id="active_witnesses",
                    kind=EvidenceKind.HIVE_LIVE,
                    subject=(
                        "current active Hive witnesses"
                    ),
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

    def test_renders_active_list_and_protocol(self):
        from app.evidence_plan_synthesizer import (
            synthesize_active_witness_overview,
        )

        result = (
            synthesize_active_witness_overview(
                self.mixed_plan(),
                (
                    self.active_bundle(),
                    protocol_bundle(),
                ),
            )
        )

        self.assertTrue(result.grounded)

        self.assertEqual(
            result.retrieval_type,
            "planned_witness_overview",
        )

        self.assertEqual(
            result.tools_used,
            (
                "get_current_hive_witness_state",
                "get_hive_protocol_facts",
            ),
        )

        for witness in (
            "alice",
            "bob",
            "carol",
        ):
            self.assertIn(
                f"- @{witness}",
                result.answer,
            )

        self.assertIn(
            "Current block producer: **@alice**",
            result.answer,
        )

        self.assertIn(
            "## About Hive witnesses",
            result.answer,
        )

        self.assertIn(
            (
                "Hive witnesses are also referred "
                "to as block producers. [S1]"
            ),
            result.answer,
        )

        self.assertIn(
            "## Evidence boundaries",
            result.answer,
        )

        self.assertIn(
            "## Official sources",
            result.answer,
        )

    def test_uses_live_packet_for_active_list(self):
        from app.evidence_plan_synthesizer import (
            synthesize_active_witness_overview,
        )

        protocol = protocol_bundle()

        protocol.evidence["evidence"]["P1"][
            "statement"
        ] = (
            "Hive witnesses are also referred "
            "to as block producers."
        )

        result = (
            synthesize_active_witness_overview(
                self.mixed_plan(),
                (
                    self.active_bundle(),
                    protocol,
                ),
            )
        )

        self.assertIn(
            "- @alice",
            result.answer,
        )
        self.assertIn(
            "- @bob",
            result.answer,
        )
        self.assertIn(
            "- @carol",
            result.answer,
        )

    def test_rejects_empty_active_list(self):
        from app.evidence_plan_synthesizer import (
            synthesize_active_witness_overview,
            EvidenceSynthesisError,
        )

        live = self.active_bundle()

        live.evidence[
            "active_witnesses"
        ] = []

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_active_witness_overview(
                self.mixed_plan(),
                (
                    live,
                    protocol_bundle(),
                ),
            )

    def test_rejects_wrong_bundle_identity(self):
        from app.evidence_plan_synthesizer import (
            synthesize_active_witness_overview,
            EvidenceSynthesisError,
        )

        with self.assertRaises(
            EvidenceSynthesisError
        ):
            synthesize_active_witness_overview(
                self.mixed_plan(),
                (
                    live_bundle(),
                    protocol_bundle(),
                ),
            )

    def test_finds_mixed_bundles_by_identity(self):
        from app.evidence_plan_synthesizer import (
            synthesize_active_witness_overview,
        )

        result = (
            synthesize_active_witness_overview(
                self.mixed_plan(),
                (
                    protocol_bundle(),
                    self.active_bundle(),
                ),
            )
        )

        self.assertIn(
            "- @bob",
            result.answer,
        )
        self.assertIn(
            "[S1]",
            result.answer,
        )
        self.assertIn(
            "[S2]",
            result.answer,
        )
