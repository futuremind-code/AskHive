import re
import unittest
from unittest.mock import patch

from app.evidence_plan_constructors import (
    plan_question,
)
from app.evidence_plan_synthesizer import (
    synthesize_witness_plan,
)
from app.evidence_planner import (
    EvidenceBundle,
    EvidenceKind,
    EvidenceScope,
)
from app.protocol_presenter import (
    render_protocol_answer,
)


QUESTION = (
    "Who is producing Hive blocks right now, "
    "and what does a witness do?"
)

SELECTED_EVIDENCE_IDS = (
    "P1",
    "P2",
    "P4",
    "P5",
)

SELECTED_LIMITATION_IDS = (
    "U1",
    "U2",
    "U3",
    "U4",
    "U5",
    "U6",
    "U7",
)


def witness_state_packet():
    return {
        "source": "Hive blockchain public API",
        "retrieval_type": "witness_state",
        "dynamic_global_properties": {
            "head_block_number": 123456789,
            "current_witness": "captured-witness",
        },
        "active_witnesses": [
            "captured-witness",
            "alice",
        ],
    }


def protocol_packet():
    return {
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
                "The evidence contract does not establish "
                "that witnesses are selected randomly."
            ),
            "U2": (
                "The evidence contract does not establish "
                "that a witness must produce six "
                "consecutive blocks."
            ),
            "U3": (
                "The evidence contract does not establish "
                "fixed positive or negative Hive Power "
                "amounts for witness votes."
            ),
            "U4": (
                "The evidence contract does not establish "
                "a negative witness-vote mechanism."
            ),
            "U5": (
                "The evidence contract does not establish "
                "exact witness vote-weight calculations."
            ),
            "U6": (
                "The evidence contract does not establish "
                "that governance proposal votes directly "
                "enact protocol upgrades."
            ),
            "U7": (
                "Current active witnesses and the current "
                "schedule require live blockchain state "
                "rather than protocol evidence."
            ),
        },
    }


def legacy_answer(
    witness_packet,
    protocol,
):
    dynamic = witness_packet.get(
        "dynamic_global_properties",
        {},
    )

    current_witness = str(
        dynamic.get("current_witness") or ""
    ).strip()

    if current_witness:
        live_answer = (
            "The current Hive block producer is "
            f"@{current_witness}."
        )
    else:
        live_answer = (
            "The live Hive state did not identify "
            "the current block producer."
        )

    with patch(
        "app.protocol_presenter."
        "get_hive_protocol_knowledge",
        return_value=protocol,
    ):
        protocol_answer = render_protocol_answer(
            "witnesses",
            list(SELECTED_EVIDENCE_IDS),
            list(SELECTED_LIMITATION_IDS),
        )

    return (
        f"{live_answer}\n\n"
        f"{protocol_answer}"
    )


def challenger_answer(
    witness_packet,
    protocol,
):
    plan = plan_question(QUESTION)

    if plan is None:
        raise AssertionError(
            "Planner produced no witness plan."
        )

    live = EvidenceBundle(
        need_id="current_witness",
        kind=EvidenceKind.HIVE_LIVE,
        source="Hive blockchain public API",
        retrieval_type="witness_state",
        grounded=True,
        scope=EvidenceScope.EXACT,
        tools_used=(
            "get_current_hive_witness_state",
        ),
        evidence=witness_packet,
    )

    reviewed = EvidenceBundle(
        need_id="witness_protocol",
        kind=EvidenceKind.HIVE_PROTOCOL,
        source="Reviewed Hive protocol evidence",
        retrieval_type=(
            "protocol_evidence_contract"
        ),
        grounded=True,
        scope=EvidenceScope.STATIC_CONTRACT,
        topic="witnesses",
        tools_used=(
            "get_hive_protocol_facts",
        ),
        evidence=protocol,
        limitations=tuple(
            protocol[
                "unsupported_details"
            ].values()
        ),
    )

    return synthesize_witness_plan(
        plan,
        (
            live,
            reviewed,
        ),
    )


def semantic_signature(
    answer,
    witness_packet,
    protocol,
):
    current_witness = (
        witness_packet[
            "dynamic_global_properties"
        ]["current_witness"]
    )

    selected_statements = tuple(
        protocol["evidence"][
            evidence_id
        ]["statement"]
        for evidence_id in SELECTED_EVIDENCE_IDS
    )

    boundaries = tuple(
        protocol["unsupported_details"][
            limitation_id
        ]
        for limitation_id
        in SELECTED_LIMITATION_IDS
    )

    used_source_ids = []

    for evidence_id in SELECTED_EVIDENCE_IDS:
        for source_id in (
            protocol["evidence"][
                evidence_id
            ]["source_ids"]
        ):
            if source_id not in used_source_ids:
                used_source_ids.append(
                    source_id
                )

    visible_source_ids = tuple(
        source_id
        for source_id in used_source_ids
        if re.search(
            rf"\[{re.escape(source_id)}\]",
            answer,
        )
    )

    visible_source_links = tuple(
        protocol["sources"][
            source_id
        ]["url"]
        for source_id in used_source_ids
        if (
            protocol["sources"][
                source_id
            ]["url"]
            in answer
        )
    )

    return {
        "current_witness": (
            current_witness
            if f"@{current_witness}" in answer
            else None
        ),
        "claims": tuple(
            statement
            for statement in selected_statements
            if statement in answer
        ),
        "boundaries": tuple(
            boundary
            for boundary in boundaries
            if boundary in answer
        ),
        "source_ids": visible_source_ids,
        "source_links": visible_source_links,
    }


class WitnessSamePacketEquivalenceTests(
    unittest.TestCase
):
    def setUp(self):
        self.witness_packet = (
            witness_state_packet()
        )
        self.protocol = protocol_packet()

        self.control = legacy_answer(
            self.witness_packet,
            self.protocol,
        )

        self.challenger_result = (
            challenger_answer(
                self.witness_packet,
                self.protocol,
            )
        )

        self.challenger = (
            self.challenger_result.answer
        )

    def test_control_and_challenger_have_same_signature(
        self,
    ):
        control_signature = semantic_signature(
            self.control,
            self.witness_packet,
            self.protocol,
        )

        challenger_signature = semantic_signature(
            self.challenger,
            self.witness_packet,
            self.protocol,
        )

        self.assertEqual(
            challenger_signature,
            control_signature,
        )

    def test_both_report_same_captured_witness(
        self,
    ):
        self.assertIn(
            "@captured-witness",
            self.control,
        )
        self.assertIn(
            "@captured-witness",
            self.challenger,
        )

    def test_both_render_all_selected_claims(
        self,
    ):
        for evidence_id in (
            SELECTED_EVIDENCE_IDS
        ):
            statement = self.protocol[
                "evidence"
            ][evidence_id]["statement"]

            self.assertIn(
                statement,
                self.control,
            )
            self.assertIn(
                statement,
                self.challenger,
            )

    def test_both_render_all_selected_boundaries(
        self,
    ):
        for limitation_id in (
            SELECTED_LIMITATION_IDS
        ):
            boundary = self.protocol[
                "unsupported_details"
            ][limitation_id]

            self.assertIn(
                boundary,
                self.control,
            )
            self.assertIn(
                boundary,
                self.challenger,
            )

    def test_both_render_only_used_sources(
        self,
    ):
        for source_id in ("S1", "S2"):
            source = self.protocol[
                "sources"
            ][source_id]

            self.assertIn(
                f"[{source_id}]",
                self.control,
            )
            self.assertIn(
                f"[{source_id}]",
                self.challenger,
            )
            self.assertIn(
                source["url"],
                self.control,
            )
            self.assertIn(
                source["url"],
                self.challenger,
            )

        self.assertNotIn(
            "[S3]",
            self.control,
        )
        self.assertNotIn(
            "[S3]",
            self.challenger,
        )

    def test_challenger_keeps_internal_ids_hidden(
        self,
    ):
        for evidence_id in (
            SELECTED_EVIDENCE_IDS
        ):
            self.assertNotIn(
                f"[{evidence_id}]",
                self.challenger,
            )

    def test_challenger_reports_expected_trajectory(
        self,
    ):
        self.assertTrue(
            self.challenger_result.grounded
        )
        self.assertEqual(
            self.challenger_result.tools_used,
            (
                "get_current_hive_witness_state",
                "get_hive_protocol_facts",
            ),
        )


if __name__ == "__main__":
    unittest.main()
