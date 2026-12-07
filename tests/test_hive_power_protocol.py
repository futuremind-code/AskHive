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


class HivePowerProtocolTests(unittest.TestCase):
    def test_hive_power_topic_is_registered(self):
        self.assertIn(
            "hive_power",
            list_hive_protocol_topics(),
        )

    def test_hive_power_aliases_resolve(self):
        aliases = [
            "hive power",
            "hive_power",
            "vests",
            "vesting shares",
            "power up",
            "powering up",
            "power down",
            "powering down",
            "vests conversion",
        ]

        for alias in aliases:
            with self.subTest(alias=alias):
                packet = get_hive_protocol_knowledge(alias)

                self.assertEqual(
                    packet["topic"],
                    "hive_power",
                )

    def test_hive_power_evidence_ids_are_exact(self):
        self.assertEqual(
            valid_evidence_ids("hive_power"),
            {
                "HP1",
                "HP2",
                "HP3",
                "HP4",
                "HP5",
                "HP6",
            },
        )

    def test_hive_power_boundaries_are_exact(self):
        packet = get_hive_protocol_knowledge("hive_power")

        self.assertEqual(
            set(packet["unsupported_details"]),
            {
                "HU1",
                "HU2",
                "HU3",
                "HU4",
            },
        )

    def test_every_hive_power_fact_has_valid_source(self):
        packet = get_hive_protocol_knowledge("hive_power")
        source_ids = set(packet["sources"])

        self.assertEqual(
            source_ids,
            {
                "HS1",
                "HS2",
                "HS3",
                "HS4",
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

    def test_hive_power_and_vests_require_definition_evidence(self):
        coverage = required_evidence_coverage(
            "hive_power",
            "What are Hive Power and VESTS?",
        )

        self.assertEqual(
            coverage,
            {
                "Hive Power and VESTS": [
                    "HP1",
                    "HP2",
                ],
            },
        )

    def test_power_up_requires_power_up_evidence(self):
        coverage = required_evidence_coverage(
            "hive_power",
            "What happens when I power up HIVE?",
        )

        self.assertEqual(
            coverage,
            {
                "power up": [
                    "HP3",
                ],
            },
        )

    def test_vests_conversion_requires_live_conversion_evidence(self):
        coverage = required_evidence_coverage(
            "hive_power",
            "How do I convert VESTS to Hive Power?",
        )

        self.assertEqual(
            coverage,
            {
                "Hive Power and VESTS": [
                    "HP1",
                    "HP2",
                ],
                "VESTS conversion": [
                    "HP4",
                    "HP5",
                ],
            },
        )

    def test_power_down_requires_schedule_evidence(self):
        coverage = required_evidence_coverage(
            "hive_power",
            "How does a Hive Power power down work?",
        )

        self.assertEqual(
            coverage,
            {
                "Hive Power and VESTS": [
                    "HP1",
                    "HP2",
                ],
                "power down": [
                    "HP6",
                ],
            },
        )

    def test_complete_hive_power_selection_passes(self):
        coverage = validate_evidence_coverage(
            "hive_power",
            (
                "Explain Hive Power, VESTS, how to convert VESTS "
                "to Hive Power, power up, and power down."
            ),
            [
                "HP1",
                "HP2",
                "HP3",
                "HP4",
                "HP5",
                "HP6",
            ],
        )

        self.assertIn(
            "Hive Power and VESTS",
            coverage,
        )
        self.assertIn(
            "VESTS conversion",
            coverage,
        )
        self.assertIn(
            "power up",
            coverage,
        )
        self.assertIn(
            "power down",
            coverage,
        )

    def test_incomplete_conversion_fails_closed(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"VESTS conversion: HP4, HP5",
        ):
            validate_evidence_coverage(
                "hive_power",
                "How do I convert VESTS to Hive Power?",
                [
                    "HP1",
                    "HP2",
                ],
            )

    def test_incomplete_hive_power_definition_fails_closed(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"Hive Power and VESTS: HP2",
        ):
            validate_evidence_coverage(
                "hive_power",
                "What are Hive Power and VESTS?",
                [
                    "HP1",
                ],
            )

    def test_unknown_hive_power_evidence_id_is_rejected(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            "Unknown evidence ID: HP999",
        ):
            validate_evidence_coverage(
                "hive_power",
                "What is Hive Power?",
                [
                    "HP1",
                    "HP2",
                    "HP999",
                ],
            )

    def test_presenter_maps_all_hive_power_evidence(self):
        answer = render_protocol_answer(
            "hive_power",
            [
                "HP1",
                "HP2",
                "HP3",
                "HP4",
                "HP5",
                "HP6",
            ],
            [
                "HU1",
                "HU2",
                "HU3",
                "HU4",
            ],
        )

        required_sections = [
            "### Hive Power and VESTS",
            "### Powering up",
            "### Converting VESTS",
            "### Powering down",
            "### Evidence boundaries",
            "### Official sources",
        ]

        for section in required_sections:
            with self.subTest(section=section):
                self.assertIn(section, answer)

        required_facts = [
            (
                "VESTS are the fundamental accounting unit from "
                "which Hive Power is derived."
            ),
            "Powering up converts HIVE into Hive Power.",
            "total_vesting_fund_hive",
            "total_vesting_shares",
            "13 equal weekly portions",
        ]

        for fact in required_facts:
            with self.subTest(fact=fact):
                self.assertIn(fact, answer)

    def test_presenter_includes_all_hive_power_sources(self):
        answer = render_protocol_answer(
            "hive_power",
            [
                "HP1",
                "HP2",
                "HP3",
                "HP4",
                "HP5",
                "HP6",
            ],
        )

        for source_id in (
            "HS1",
            "HS2",
            "HS3",
            "HS4",
        ):
            with self.subTest(source_id=source_id):
                self.assertIn(
                    f"[{source_id}]",
                    answer,
                )

    def test_presenter_does_not_invent_fixed_conversion(self):
        answer = render_protocol_answer(
            "hive_power",
            [
                "HP1",
                "HP2",
                "HP4",
                "HP5",
            ],
            [
                "HU1",
                "HU2",
                "HU3",
            ],
        )

        self.assertNotIn(
            "1 VESTS =",
            answer,
        )
        self.assertNotIn(
            "1 VEST =",
            answer,
        )
        self.assertIn(
            (
                "does not support a fixed permanent "
                "VESTS-to-Hive-Power conversion ratio"
            ),
            answer,
        )


if __name__ == "__main__":
    unittest.main()
