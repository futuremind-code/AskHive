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


class ResourceCreditsProtocolTests(unittest.TestCase):
    def test_resource_credits_topic_is_registered(self):
        self.assertIn(
            "resource_credits",
            list_hive_protocol_topics(),
        )

    def test_resource_credit_aliases_resolve(self):
        aliases = [
            "resource credit",
            "resource credits",
            "resource_credits",
            "rc",
            "rc mana",
            "rc manabar",
            "transaction rc",
            "rc cost",
        ]

        for alias in aliases:
            with self.subTest(alias=alias):
                packet = get_hive_protocol_knowledge(alias)

                self.assertEqual(
                    packet["topic"],
                    "resource_credits",
                )

    def test_resource_credit_evidence_ids_are_exact(self):
        self.assertEqual(
            valid_evidence_ids("resource_credits"),
            {
                "RC1",
                "RC2",
                "RC3",
                "RC4",
                "RC5",
                "RC6",
                "RC7",
            },
        )

    def test_resource_credit_boundaries_are_exact(self):
        packet = get_hive_protocol_knowledge(
            "resource_credits"
        )

        self.assertEqual(
            set(packet["unsupported_details"]),
            {
                "RB1",
                "RB2",
                "RB3",
                "RB4",
            },
        )

    def test_every_rc_fact_has_valid_source(self):
        packet = get_hive_protocol_knowledge(
            "resource_credits"
        )
        source_ids = set(packet["sources"])

        self.assertEqual(
            source_ids,
            {
                "RCS1",
                "RCS2",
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

    def test_general_rc_question_requires_core_evidence(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "What are Resource Credits?",
        )

        self.assertEqual(
            coverage,
            {
                "Resource Credits": [
                    "RC1",
                    "RC2",
                    "RC3",
                    "RC6",
                ],
            },
        )

    def test_rc_transfer_question_requires_account_bound_evidence(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "Can I transfer Resource Credits?",
        )

        self.assertIn(
            "RC transfers",
            coverage,
        )
        self.assertEqual(
            coverage["RC transfers"],
            [
                "RC1",
                "RC2",
            ],
        )

    def test_maximum_rc_requires_vests_evidence(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "What determines my maximum RC?",
        )

        self.assertEqual(
            coverage,
            {
                "maximum RC": [
                    "RC1",
                    "RC3",
                ],
            },
        )

    def test_transaction_rc_requires_transaction_evidence(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "Why does a transaction use RC?",
        )

        self.assertEqual(
            coverage,
            {
                "transactions and RC": [
                    "RC4",
                    "RC5",
                    "RC7",
                ],
            },
        )

    def test_insufficient_rc_requires_blocking_evidence(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "Why did my transaction fail from insufficient RC?",
        )

        self.assertEqual(
            coverage,
            {
                "transactions and RC": [
                    "RC4",
                    "RC5",
                    "RC7",
                ],
            },
        )

    def test_rc_regeneration_requires_regeneration_evidence(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "How does RC regeneration work?",
        )

        self.assertEqual(
            coverage,
            {
                "RC regeneration": [
                    "RC6",
                ],
            },
        )

    def test_current_rc_balance_has_static_boundary(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "How much RC do I have right now?",
        )

        self.assertEqual(
            coverage,
            {
                "current RC state": [
                    "RC1",
                ],
            },
        )

    def test_specific_rc_cost_has_static_boundary(self):
        coverage = required_evidence_coverage(
            "resource_credits",
            "How much RC will this transaction cost?",
        )

        self.assertEqual(
            coverage,
            {
                "specific RC cost": [
                    "RC4",
                    "RC7",
                ],
            },
        )

    def test_complete_rc_selection_passes(self):
        coverage = validate_evidence_coverage(
            "resource_credits",
            (
                "Explain Resource Credits, maximum RC, transaction RC, "
                "and RC regeneration."
            ),
            [
                "RC1",
                "RC2",
                "RC3",
                "RC4",
                "RC5",
                "RC6",
                "RC7",
            ],
        )

        self.assertIn("Resource Credits", coverage)
        self.assertIn("maximum RC", coverage)
        self.assertIn("transactions and RC", coverage)
        self.assertIn("RC regeneration", coverage)

    def test_incomplete_core_rc_selection_fails_closed(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"Resource Credits: RC2, RC3, RC6",
        ):
            validate_evidence_coverage(
                "resource_credits",
                "What are Resource Credits?",
                [
                    "RC1",
                ],
            )

    def test_incomplete_transaction_rc_selection_fails_closed(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            r"transactions and RC: RC5, RC7",
        ):
            validate_evidence_coverage(
                "resource_credits",
                "Why does a transaction use RC?",
                [
                    "RC4",
                ],
            )

    def test_unknown_rc_evidence_id_is_rejected(self):
        with self.assertRaisesRegex(
            InvalidEvidenceSelection,
            "Unknown evidence ID: RC999",
        ):
            validate_evidence_coverage(
                "resource_credits",
                "What are Resource Credits?",
                [
                    "RC1",
                    "RC2",
                    "RC3",
                    "RC6",
                    "RC999",
                ],
            )

    def test_presenter_maps_all_rc_evidence(self):
        answer = render_protocol_answer(
            "resource_credits",
            [
                "RC1",
                "RC2",
                "RC3",
                "RC4",
                "RC5",
                "RC6",
                "RC7",
            ],
            [
                "RB1",
                "RB2",
                "RB3",
                "RB4",
            ],
        )

        required_sections = [
            "### Resource Credits",
            "### Transactions and RC",
            "### RC regeneration",
            "### Resource usage",
            "### Evidence boundaries",
            "### Official sources",
        ]

        for section in required_sections:
            with self.subTest(section=section):
                self.assertIn(section, answer)

        required_facts = [
            "manabar called Resource Credits",
            "cannot be transferred",
            "maximum Resource Credits are proportional to its VESTS",
            "Transactions on Hive consume Resource Credits",
            "become negative is blocked",
            "regenerate over time",
            "CPU cycles, state memory, and history size",
        ]

        for fact in required_facts:
            with self.subTest(fact=fact):
                self.assertIn(fact, answer)

    def test_presenter_includes_rc_source(self):
        answer = render_protocol_answer(
            "resource_credits",
            [
                "RC1",
                "RC2",
                "RC3",
                "RC4",
                "RC5",
                "RC6",
                "RC7",
            ],
        )

        self.assertIn("[RCS1]", answer)

    def test_presenter_does_not_invent_fixed_rc_cost(self):
        answer = render_protocol_answer(
            "resource_credits",
            [
                "RC4",
                "RC7",
            ],
            [
                "RB2",
                "RB4",
            ],
        )

        self.assertIn(
            (
                "does not establish a fixed Resource Credit cost "
                "that applies to every transaction"
            ),
            answer,
        )
        self.assertIn(
            (
                "does not establish the current Resource Credit "
                "cost of a specific transaction"
            ),
            answer,
        )

        self.assertNotIn("1010 RC", answer)
        self.assertNotIn("280572468", answer)

    def test_presenter_does_not_invent_current_rc_balance(self):
        answer = render_protocol_answer(
            "resource_credits",
            [
                "RC1",
            ],
            [
                "RB3",
            ],
        )

        self.assertIn(
            "manabar called Resource Credits",
            answer,
        )
        self.assertIn(
            (
                "does not establish an account's current "
                "Resource Credit balance"
            ),
            answer,
        )

    def test_presenter_preserves_nontransferable_boundary(self):
        answer = render_protocol_answer(
            "resource_credits",
            [
                "RC1",
                "RC2",
            ],
            [
                "RB1",
            ],
        )

        self.assertIn(
            "cannot be transferred",
            answer,
        )
        self.assertIn(
            "not a transferable token",
            answer,
        )


if __name__ == "__main__":
    unittest.main()
