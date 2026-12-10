import unittest
from unittest.mock import patch

from app.evidence_planner import (
    EvidenceKind,
    EvidenceNeed,
    EvidenceScope,
)
from app.evidence_retrieval_adapters import (
    EvidenceAdapterError,
    retrieve_current_witness,
    retrieve_witness_protocol,
)


class CurrentWitnessAdapterTests(unittest.TestCase):
    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_witness_state"
    )
    def test_retrieves_current_witness_packet(
        self,
        get_witness_state,
    ):
        packet = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "head_block_number": 123456,
                "current_witness": "blocktrades",
            },
            "witness_schedule": {
                "current_shuffled_witnesses": [
                    "blocktrades",
                    "alice",
                ],
            },
            "active_witnesses": [
                "blocktrades",
                "alice",
            ],
        }
        get_witness_state.return_value = packet

        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current Hive block producer",
            requires_current_state=True,
        )

        bundle = retrieve_current_witness(need)

        get_witness_state.assert_called_once_with()

        self.assertEqual(
            bundle.need_id,
            "current_witness",
        )
        self.assertEqual(
            bundle.kind,
            EvidenceKind.HIVE_LIVE,
        )
        self.assertEqual(
            bundle.source,
            "Hive blockchain public API",
        )
        self.assertEqual(
            bundle.retrieval_type,
            "witness_state",
        )
        self.assertTrue(bundle.grounded)
        self.assertEqual(
            bundle.scope,
            EvidenceScope.EXACT,
        )
        self.assertEqual(
            bundle.tools_used,
            ("get_current_hive_witness_state",),
        )
        self.assertEqual(
            bundle.evidence,
            packet,
        )

    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_witness_state"
    )
    def test_preserves_complete_witness_packet(
        self,
        get_witness_state,
    ):
        packet = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "alice",
            },
            "witness_schedule": {
                "num_scheduled_witnesses": 21,
            },
            "active_witnesses": [
                "alice",
                "bob",
            ],
        }
        get_witness_state.return_value = packet

        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current Hive block producer",
            requires_current_state=True,
        )

        bundle = retrieve_current_witness(need)

        self.assertEqual(
            bundle.evidence,
            packet,
        )
        self.assertEqual(
            bundle.evidence["active_witnesses"],
            ["alice", "bob"],
        )

    def test_rejects_wrong_live_need_id(self):
        need = EvidenceNeed(
            need_id="account_rc",
            kind=EvidenceKind.HIVE_LIVE,
            subject="Resource Credit state",
            account="futuremind",
            requires_current_state=True,
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_current_witness(need)

    def test_rejects_wrong_live_kind(self):
        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Incorrectly typed witness need",
            topic="witnesses",
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_current_witness(need)

    def test_requires_current_state_contract(self):
        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current Hive block producer",
            requires_current_state=False,
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_current_witness(need)

    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_witness_state"
    )
    def test_rejects_non_dictionary_witness_packet(
        self,
        get_witness_state,
    ):
        get_witness_state.return_value = [
            "invalid",
        ]

        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current Hive block producer",
            requires_current_state=True,
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_current_witness(need)


class WitnessProtocolAdapterTests(unittest.TestCase):
    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_protocol_knowledge"
    )
    def test_retrieves_reviewed_witness_contract(
        self,
        get_protocol_knowledge,
    ):
        packet = {
            "source": "Reviewed Hive protocol evidence",
            "retrieval_type": (
                "protocol_evidence_contract"
            ),
            "topic": "witnesses",
            "facts": [
                {
                    "evidence_id": "WIT1",
                    "claim": (
                        "Hive witnesses are block producers."
                    ),
                }
            ],
            "limitations": [
                (
                    "Current witness state requires "
                    "live retrieval."
                )
            ],
        }
        get_protocol_knowledge.return_value = packet

        need = EvidenceNeed(
            need_id="witness_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Hive witness protocol",
            topic="witnesses",
        )

        bundle = retrieve_witness_protocol(
            need
        )

        get_protocol_knowledge.assert_called_once_with(
            "witnesses"
        )

        self.assertEqual(
            bundle.need_id,
            "witness_protocol",
        )
        self.assertEqual(
            bundle.kind,
            EvidenceKind.HIVE_PROTOCOL,
        )
        self.assertEqual(
            bundle.source,
            "Reviewed Hive protocol evidence",
        )
        self.assertEqual(
            bundle.retrieval_type,
            "protocol_evidence_contract",
        )
        self.assertTrue(bundle.grounded)
        self.assertEqual(
            bundle.scope,
            EvidenceScope.STATIC_CONTRACT,
        )
        self.assertEqual(
            bundle.topic,
            "witnesses",
        )
        self.assertEqual(
            bundle.tools_used,
            ("get_hive_protocol_facts",),
        )
        self.assertEqual(
            bundle.evidence,
            packet,
        )
        self.assertEqual(
            bundle.limitations,
            (
                "Current witness state requires "
                "live retrieval.",
            ),
        )

    def test_rejects_wrong_protocol_need_id(self):
        need = EvidenceNeed(
            need_id="rc_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Resource Credit regeneration",
            topic="resource_credits",
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_witness_protocol(need)

    def test_rejects_wrong_protocol_kind(self):
        need = EvidenceNeed(
            need_id="witness_protocol",
            kind=EvidenceKind.HIVE_LIVE,
            subject="Incorrectly typed protocol need",
            requires_current_state=True,
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_witness_protocol(need)

    def test_requires_witnesses_topic(self):
        need = EvidenceNeed(
            need_id="witness_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Hive witness protocol",
            topic="resource_credits",
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_witness_protocol(need)

    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_protocol_knowledge"
    )
    def test_rejects_non_dictionary_protocol_packet(
        self,
        get_protocol_knowledge,
    ):
        get_protocol_knowledge.return_value = None

        need = EvidenceNeed(
            need_id="witness_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Hive witness protocol",
            topic="witnesses",
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_witness_protocol(need)


if __name__ == "__main__":
    unittest.main()


class WitnessProtocolBoundaryTests(unittest.TestCase):
    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_protocol_knowledge"
    )
    def test_preserves_unsupported_details_as_limitations(
        self,
        get_protocol_knowledge,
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
                        "Hive witnesses are also "
                        "referred to as block producers."
                    ),
                    "source_ids": ["S1"],
                    "tags": [
                        "witnesses",
                        "block-production",
                    ],
                },
            },
            "sources": {
                "S1": {
                    "publisher": (
                        "Hive Developer Portal"
                    ),
                    "title": "Witness node",
                    "url": "https://example.test/witness",
                },
            },
            "unsupported_details": {
                "U1": (
                    "Current active witnesses require "
                    "live blockchain state."
                ),
                "U2": (
                    "The contract does not establish "
                    "random witness selection."
                ),
            },
        }

        get_protocol_knowledge.return_value = packet

        need = EvidenceNeed(
            need_id="witness_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Hive witness protocol",
            topic="witnesses",
        )

        bundle = retrieve_witness_protocol(
            need
        )

        self.assertEqual(
            bundle.limitations,
            (
                (
                    "Current active witnesses require "
                    "live blockchain state."
                ),
                (
                    "The contract does not establish "
                    "random witness selection."
                ),
            ),
        )

        self.assertEqual(
            bundle.evidence,
            packet,
        )


class ActiveWitnessesAdapterTests(unittest.TestCase):
    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_witness_state"
    )
    def test_retrieves_active_witnesses_packet(
        self,
        get_witness_state,
    ):
        packet = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "alice",
                "head_block_number": 123456,
            },
            "witness_schedule": {
                "current_shuffled_witnesses": [
                    "alice",
                    "bob",
                    "carol",
                ],
                "num_scheduled_witnesses": 3,
            },
            "active_witnesses": [
                "alice",
                "bob",
                "carol",
            ],
        }

        get_witness_state.return_value = packet

        need = EvidenceNeed(
            need_id="active_witnesses",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current active Hive witnesses",
            requires_current_state=True,
        )

        bundle = retrieve_current_witness(
            need
        )

        get_witness_state.assert_called_once_with()

        self.assertEqual(
            bundle.need_id,
            "active_witnesses",
        )
        self.assertEqual(
            bundle.kind,
            EvidenceKind.HIVE_LIVE,
        )
        self.assertEqual(
            bundle.scope,
            EvidenceScope.EXACT,
        )
        self.assertEqual(
            bundle.retrieval_type,
            "witness_state",
        )
        self.assertEqual(
            bundle.tools_used,
            (
                "get_current_hive_witness_state",
            ),
        )
        self.assertEqual(
            bundle.evidence,
            packet,
        )

    @patch(
        "app.evidence_retrieval_adapters."
        "get_hive_witness_state"
    )
    def test_requires_nonempty_active_witness_list(
        self,
        get_witness_state,
    ):
        get_witness_state.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "witness_state",
            "dynamic_global_properties": {
                "current_witness": "alice",
            },
            "witness_schedule": {},
            "active_witnesses": [],
        }

        need = EvidenceNeed(
            need_id="active_witnesses",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current active Hive witnesses",
            requires_current_state=True,
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_current_witness(need)

    def test_active_witnesses_still_requires_live_kind(self):
        need = EvidenceNeed(
            need_id="active_witnesses",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="current active Hive witnesses",
            topic="witnesses",
        )

        with self.assertRaises(
            EvidenceAdapterError
        ):
            retrieve_current_witness(need)
