import unittest
from unittest.mock import call, patch

from app.hive import HiveError, get_hive_witness_state


class HiveWitnessStateTests(unittest.TestCase):
    def sample_dynamic(self):
        return {
            "head_block_number": 112303985,
            "head_block_id": "06b19f7189fa38c9eeb75c00ec987cfcc5e2388d",
            "time": "2026-12-07T02:44:33",
            "current_witness": "blocktrades",
            "last_irreversible_block_num": 112303985,
            "participation_count": 128,
            "recent_slots_filled": "340282366920938463463374607431768211455",
            "current_supply": "999999999.000 HIVE",
        }

    def sample_schedule(self):
        return {
            "current_virtual_time": "1093216102905968864912003476",
            "next_shuffle_block_num": 112303989,
            "current_shuffled_witnesses": [
                "witness-a",
                "witness-b",
                "witness-c",
            ],
            "num_scheduled_witnesses": 21,
            "max_voted_witnesses": 20,
            "max_miner_witnesses": 0,
            "max_runner_witnesses": 1,
            "unwanted_extra_field": "must not leak",
        }

    def sample_active(self):
        return [
            "witness-a",
            "witness-b",
            "witness-c",
        ]

    @patch("app.hive.rpc_call")
    def test_calls_expected_rpc_methods(self, mock_rpc):
        mock_rpc.side_effect = [
            self.sample_dynamic(),
            self.sample_schedule(),
            self.sample_active(),
        ]

        get_hive_witness_state()

        self.assertEqual(
            mock_rpc.call_args_list,
            [
                call(
                    "condenser_api.get_dynamic_global_properties",
                    [],
                ),
                call(
                    "condenser_api.get_witness_schedule",
                    [],
                ),
                call(
                    "condenser_api.get_active_witnesses",
                    [],
                ),
            ],
        )

    @patch("app.hive.rpc_call")
    def test_returns_compact_expected_packet(self, mock_rpc):
        mock_rpc.side_effect = [
            self.sample_dynamic(),
            self.sample_schedule(),
            self.sample_active(),
        ]

        result = get_hive_witness_state()

        self.assertEqual(
            result["source"],
            "Hive blockchain public API",
        )
        self.assertEqual(
            result["retrieval_type"],
            "witness_state",
        )
        self.assertEqual(
            result["dynamic_global_properties"]["current_witness"],
            "blocktrades",
        )
        self.assertEqual(
            result["witness_schedule"]["num_scheduled_witnesses"],
            21,
        )
        self.assertEqual(
            result["active_witnesses"],
            self.sample_active(),
        )

    @patch("app.hive.rpc_call")
    def test_omits_unrequested_dynamic_fields(self, mock_rpc):
        mock_rpc.side_effect = [
            self.sample_dynamic(),
            self.sample_schedule(),
            self.sample_active(),
        ]

        result = get_hive_witness_state()

        self.assertNotIn(
            "current_supply",
            result["dynamic_global_properties"],
        )

    @patch("app.hive.rpc_call")
    def test_omits_unrequested_schedule_fields(self, mock_rpc):
        mock_rpc.side_effect = [
            self.sample_dynamic(),
            self.sample_schedule(),
            self.sample_active(),
        ]

        result = get_hive_witness_state()

        self.assertNotIn(
            "unwanted_extra_field",
            result["witness_schedule"],
        )

    @patch("app.hive.rpc_call")
    def test_rejects_malformed_dynamic_properties(self, mock_rpc):
        mock_rpc.side_effect = [
            ["not", "a", "dict"],
            self.sample_schedule(),
            self.sample_active(),
        ]

        with self.assertRaises(HiveError):
            get_hive_witness_state()

    @patch("app.hive.rpc_call")
    def test_rejects_malformed_witness_schedule(self, mock_rpc):
        mock_rpc.side_effect = [
            self.sample_dynamic(),
            ["not", "a", "dict"],
            self.sample_active(),
        ]

        with self.assertRaises(HiveError):
            get_hive_witness_state()

    @patch("app.hive.rpc_call")
    def test_rejects_malformed_active_witnesses(self, mock_rpc):
        mock_rpc.side_effect = [
            self.sample_dynamic(),
            self.sample_schedule(),
            {"not": "a list"},
        ]

        with self.assertRaises(HiveError):
            get_hive_witness_state()


if __name__ == "__main__":
    unittest.main()
