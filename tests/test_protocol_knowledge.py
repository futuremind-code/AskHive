import unittest

from app.protocol_presenter import render_protocol_answer

from app.protocol_knowledge import (
    EVIDENCE_CONTRACT_VERSION,
    InvalidEvidenceSelection,
    ProtocolTopicNotFound,
    get_hive_protocol_knowledge,
    list_hive_protocol_topics,
    render_evidence_statements,
    required_evidence_coverage,
    validate_evidence_coverage,
    validate_evidence_ids,
    valid_evidence_ids,
)


class ProtocolKnowledgeTests(unittest.TestCase):
    def test_returns_versioned_contract(self):
        result = get_hive_protocol_knowledge("witnesses")

        self.assertEqual(
            result["retrieval_type"],
            "protocol_evidence_contract",
        )
        self.assertEqual(
            result["contract_version"],
            EVIDENCE_CONTRACT_VERSION,
        )
        self.assertEqual(result["topic"], "witnesses")

    def test_contract_uses_expected_evidence_ids(self):
        self.assertEqual(
            valid_evidence_ids("witnesses"),
            {"P1", "P2", "P3", "P4", "P5", "P6", "P7"},
        )

    def test_routes_supported_aliases(self):
        aliases = [
            "witness",
            "witness voting",
            "block production",
            "governance",
            "delegated proof of stake",
            "dpos",
        ]

        for alias in aliases:
            with self.subTest(alias=alias):
                result = get_hive_protocol_knowledge(alias)
                self.assertEqual(result["topic"], "witnesses")

    def test_rejects_unknown_topic(self):
        with self.assertRaises(ProtocolTopicNotFound):
            get_hive_protocol_knowledge("market prices")

    def test_rejects_empty_topic(self):
        with self.assertRaises(ValueError):
            get_hive_protocol_knowledge(" ")

    def test_returns_defensive_copy(self):
        first = get_hive_protocol_knowledge("witnesses")
        first["evidence"]["P1"]["statement"] = "modified"

        second = get_hive_protocol_knowledge("witnesses")

        self.assertNotEqual(
            second["evidence"]["P1"]["statement"],
            "modified",
        )

    def test_every_evidence_item_has_valid_sources(self):
        packet = get_hive_protocol_knowledge("witnesses")
        source_ids = set(packet["sources"])

        for evidence_id, evidence in packet["evidence"].items():
            self.assertRegex(evidence_id, r"^P[0-9]+$")
            self.assertTrue(evidence["statement"])
            self.assertTrue(evidence["source_ids"])
            self.assertTrue(
                set(evidence["source_ids"]).issubset(source_ids)
            )

    def test_validates_and_deduplicates_ids(self):
        self.assertEqual(
            validate_evidence_ids(
                "witnesses",
                ["P1", "P3", "P1", "P5"],
            ),
            ["P1", "P3", "P5"],
        )

    def test_rejects_unknown_evidence_id(self):
        with self.assertRaises(InvalidEvidenceSelection):
            validate_evidence_ids(
                "witnesses",
                ["P1", "P999"],
            )

    def test_rejects_empty_evidence_selection(self):
        with self.assertRaises(InvalidEvidenceSelection):
            validate_evidence_ids("witnesses", [])

    def test_rejects_non_list_selection(self):
        with self.assertRaises(InvalidEvidenceSelection):
            validate_evidence_ids("witnesses", "P1")

    def test_renders_only_canonical_statements(self):
        result = render_evidence_statements(
            "witnesses",
            ["P1", "P5"],
        )

        self.assertEqual(
            [item["evidence_id"] for item in result],
            ["P1", "P5"],
        )
        self.assertEqual(
            result[0]["statement"],
            (
                "Hive witnesses are also referred to as "
                "block producers."
            ),
        )
        self.assertEqual(
            result[1]["statement"],
            (
                "Hive states that witnesses produce blocks every "
                "three seconds."
            ),
        )

        answer = render_protocol_answer(
            "witnesses",
            ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
            ["U1", "U2", "U3", "U4"],
        )

        self.assertIn(
            "### Witnesses and consensus",
            answer,
        )
        self.assertIn(
            "### Block production",
            answer,
        )
        self.assertIn(
            "### Voting and governance",
            answer,
        )
        self.assertIn(
            "### Evidence boundaries",
            answer,
        )
        self.assertIn(
            "### Official sources",
            answer,
        )
        self.assertIn(
            "Hive witnesses are also referred to as block producers.",
            answer,
        )
        self.assertIn(
            "https://developers.hive.io/"
            "nodeop/witness-node.html",
            answer,
        )
        self.assertNotIn(
            "100 HP per vote",
            answer,
        )

    def test_unsupported_details_are_id_addressable(self):
        packet = get_hive_protocol_knowledge("witnesses")

        self.assertEqual(
            set(packet["unsupported_details"]),
            {"U1", "U2", "U3", "U4", "U5", "U6", "U7"},
        )

    def test_lists_supported_topics(self):
        self.assertEqual(
            list_hive_protocol_topics(),
            [
                "hive_hbd",
                "hive_power",
                "resource_credits",
                "witnesses",
            ],
        )


    def test_broad_witness_question_requires_all_aspects(self):
        coverage = required_evidence_coverage(
            "witnesses",
            (
                "Explain Hive witnesses, witness voting, "
                "block production, and governance."
            ),
        )

        self.assertEqual(
            coverage,
            {
                "witnesses": ["P1", "P2"],
                "witness voting": ["P4", "P7"],
                "block production": ["P5"],
                "governance": ["P3", "P6"],
            },
        )

    def test_narrow_block_question_requires_only_block_evidence(self):
        coverage = required_evidence_coverage(
            "witnesses",
            "How does Hive block production work?",
        )

        self.assertEqual(
            coverage,
            {
                "block production": ["P5"],
            },
        )

    def test_complete_selection_passes_coverage_validation(self):
        coverage = validate_evidence_coverage(
            "witnesses",
            (
                "Explain Hive witnesses, witness voting, "
                "block production, and governance."
            ),
            ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
        )

        self.assertIn("governance", coverage)
        self.assertIn("witness voting", coverage)

    def test_incomplete_selection_fails_coverage_validation(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"governance: P3, P6",
        ):
            validate_evidence_coverage(
                "witnesses",
                (
                    "Explain Hive witnesses, witness voting, "
                    "block production, and governance."
                ),
                ["P1", "P2", "P4", "P5", "P7"],
            )


if __name__ == "__main__":
    unittest.main()
