import unittest

from app.protocol_knowledge import (
    InvalidEvidenceSelection,
    get_hive_protocol_knowledge,
    list_hive_protocol_topics,
    required_evidence_coverage,
    validate_evidence_coverage,
    valid_evidence_ids,
)
from app.protocol_presenter import render_protocol_answer


class HiveHbdProtocolTests(unittest.TestCase):
    def test_hive_hbd_topic_is_registered(self):
        self.assertIn(
            "hive_hbd",
            list_hive_protocol_topics(),
        )

    def test_hive_hbd_aliases_resolve(self):
        aliases = [
            "hive and hbd",
            "hive hbd",
            "hive_hbd",
            "hbd",
            "hive backed dollar",
            "hbd savings",
            "hbd interest",
            "hbd to hive",
            "hive to hbd",
        ]

        for alias in aliases:
            with self.subTest(alias=alias):
                packet = get_hive_protocol_knowledge(alias)

                self.assertEqual(
                    packet["topic"],
                    "hive_hbd",
                )

    def test_hive_hbd_evidence_ids_are_exact(self):
        self.assertEqual(
            valid_evidence_ids("hive_hbd"),
            {
                "HH1",
                "HH2",
                "HH3",
                "HH4",
                "HH5",
                "HH6",
                "HH7",
            },
        )

    def test_hive_hbd_boundaries_are_exact(self):
        packet = get_hive_protocol_knowledge("hive_hbd")

        self.assertEqual(
            set(packet["unsupported_details"]),
            {
                "HB1",
                "HB2",
                "HB3",
                "HB4",
            },
        )

    def test_every_hive_hbd_fact_has_valid_source(self):
        packet = get_hive_protocol_knowledge("hive_hbd")
        source_ids = set(packet["sources"])

        self.assertEqual(
            source_ids,
            {
                "HHS1",
                "HHS2",
                "HHS3",
            },
        )

        for evidence_id, evidence in packet["evidence"].items():
            with self.subTest(evidence_id=evidence_id):
                self.assertTrue(evidence["statement"])
                self.assertTrue(evidence["source_ids"])
                self.assertTrue(
                    set(evidence["source_ids"]).issubset(
                        source_ids
                    )
                )

    def test_hive_and_hbd_require_definition_evidence(self):
        coverage = required_evidence_coverage(
            "hive_hbd",
            "What are HIVE and HBD?",
        )

        self.assertEqual(
            coverage,
            {
                "HIVE and HBD": [
                    "HH1",
                    "HH2",
                ],
            },
        )

    def test_hbd_to_hive_requires_conversion_evidence(self):
        coverage = required_evidence_coverage(
            "hive_hbd",
            "How do I convert HBD to HIVE?",
        )

        self.assertEqual(
            coverage,
            {
                "HBD to HIVE conversion": [
                    "HH2",
                    "HH3",
                    "HH4",
                ],
            },
        )

    def test_hive_to_hbd_requires_collateral_evidence(self):
        coverage = required_evidence_coverage(
            "hive_hbd",
            "How do I convert HIVE to HBD?",
        )

        self.assertEqual(
            coverage,
            {
                "HIVE to HBD conversion": [
                    "HH1",
                    "HH2",
                    "HH3",
                    "HH5",
                ],
            },
        )

    def test_hbd_savings_requires_savings_evidence(self):
        coverage = required_evidence_coverage(
            "hive_hbd",
            "How do HBD savings work?",
        )

        self.assertEqual(
            coverage,
            {
                "HBD savings": [
                    "HH2",
                    "HH6",
                    "HH7",
                ],
            },
        )

    def test_hbd_interest_question_requires_savings_evidence(self):
        coverage = required_evidence_coverage(
            "hive_hbd",
            "How does HBD interest work?",
        )

        self.assertEqual(
            coverage,
            {
                "HBD savings": [
                    "HH2",
                    "HH6",
                    "HH7",
                ],
            },
        )

    def test_complete_hive_hbd_selection_passes(self):
        coverage = validate_evidence_coverage(
            "hive_hbd",
            (
                "Explain HIVE and HBD, HBD to HIVE conversion, "
                "HIVE to HBD conversion, and HBD savings."
            ),
            [
                "HH1",
                "HH2",
                "HH3",
                "HH4",
                "HH5",
                "HH6",
                "HH7",
            ],
        )

        self.assertIn("HIVE and HBD", coverage)
        self.assertIn("HBD to HIVE conversion", coverage)
        self.assertIn("HIVE to HBD conversion", coverage)
        self.assertIn("HBD savings", coverage)

    def test_incomplete_hbd_to_hive_fails_closed(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"HBD to HIVE conversion: HH4",
        ):
            validate_evidence_coverage(
                "hive_hbd",
                "How do I convert HBD to HIVE?",
                [
                    "HH2",
                    "HH3",
                ],
            )

    def test_incomplete_hive_to_hbd_fails_closed(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"HIVE to HBD conversion: HH5",
        ):
            validate_evidence_coverage(
                "hive_hbd",
                "How do I convert HIVE to HBD?",
                [
                    "HH1",
                    "HH2",
                    "HH3",
                ],
            )

    def test_incomplete_hbd_savings_fails_closed(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"HBD savings: HH6, HH7",
        ):
            validate_evidence_coverage(
                "hive_hbd",
                "How do HBD savings work?",
                [
                    "HH2",
                ],
            )

    def test_unknown_hive_hbd_evidence_id_is_rejected(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            "Unknown evidence ID: HH999",
        ):
            validate_evidence_coverage(
                "hive_hbd",
                "What are HIVE and HBD?",
                [
                    "HH1",
                    "HH2",
                    "HH999",
                ],
            )

    def test_presenter_maps_all_hive_hbd_evidence(self):
        answer = render_protocol_answer(
            "hive_hbd",
            [
                "HH1",
                "HH2",
                "HH3",
                "HH4",
                "HH5",
                "HH6",
                "HH7",
            ],
            [
                "HB1",
                "HB2",
                "HB3",
                "HB4",
            ],
        )

        required_sections = [
            "### HIVE and HBD",
            "### Converting HBD to HIVE",
            "### Converting HIVE to HBD",
            "### HBD savings",
            "### Evidence boundaries",
            "### Official sources",
        ]

        for section in required_sections:
            with self.subTest(section=section):
                self.assertIn(section, answer)

        required_facts = [
            "HBD is Hive's native stablecoin",
            "track one U.S. dollar",
            "separate decentralized conversion operations",
            "takes 3.5 days to finalize",
            "collateral-based",
            "savings withdrawal takes three days",
            "interest rate is variable",
            "set by Hive witnesses",
        ]

        for fact in required_facts:
            with self.subTest(fact=fact):
                self.assertIn(fact, answer)

    def test_presenter_includes_all_hive_hbd_sources(self):
        answer = render_protocol_answer(
            "hive_hbd",
            [
                "HH1",
                "HH2",
                "HH3",
                "HH4",
                "HH5",
                "HH6",
                "HH7",
            ],
        )

        for source_id in (
            "HHS1",
            "HHS2",
            "HHS3",
        ):
            with self.subTest(source_id=source_id):
                self.assertIn(
                    f"[{source_id}]",
                    answer,
                )

    def test_presenter_does_not_freeze_current_apr(self):
        answer = render_protocol_answer(
            "hive_hbd",
            [
                "HH2",
                "HH6",
                "HH7",
            ],
            [
                "HB2",
            ],
        )

        self.assertIn(
            "interest rate is variable",
            answer,
        )
        self.assertIn(
            "set by Hive witnesses",
            answer,
        )
        self.assertIn(
            (
                "does not establish a fixed current HBD savings "
                "interest rate"
            ),
            answer,
        )

        self.assertNotIn("8% APR", answer)
        self.assertNotIn("15% APR", answer)

    def test_presenter_preserves_hbd_peg_boundary(self):
        answer = render_protocol_answer(
            "hive_hbd",
            [
                "HH2",
            ],
            [
                "HB1",
            ],
        )

        self.assertIn(
            "designed to track one U.S. dollar",
            answer,
        )
        self.assertIn(
            (
                "does not guarantee that its market price always "
                "equals exactly one U.S. dollar"
            ),
            answer,
        )

    def test_presenter_preserves_conversion_timing_boundaries(self):
        answer = render_protocol_answer(
            "hive_hbd",
            [
                "HH2",
                "HH3",
                "HH4",
                "HH5",
            ],
            [
                "HB3",
                "HB4",
            ],
        )

        self.assertIn(
            "HBD-to-HIVE conversion as instantaneous",
            answer,
        )
        self.assertIn(
            "HIVE-to-HBD collateral settlement as instantaneous",
            answer,
        )


if __name__ == "__main__":
    unittest.main()
