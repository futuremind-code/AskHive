import unittest
from unittest.mock import patch

from app.hive import (
    HiveAccountNotFound,
    HiveError,
)
from app.rc_state import (
    get_resource_credit_state,
)


def valid_rc_account():
    return {
        "account": "futuremind",
        "rc_manabar": {
            "current_mana": 2051947807884,
            "last_update_time": 1796849898,
        },
        "max_rc_creation_adjustment": {
            "amount": "2020748973",
            "precision": 6,
            "nai": "@@000000037",
        },
        "max_rc": 2052630900121,
        "delegated_rc": 0,
        "received_delegated_rc": 0,
    }


class ResourceCreditStateTests(unittest.TestCase):
    @patch("app.rc_state.rpc_call")
    def test_fetches_rc_account_with_wallet_bridge_shape(
        self,
        rpc,
    ):
        rpc.return_value = [
            valid_rc_account(),
        ]

        state = get_resource_credit_state(
            "futuremind"
        )

        rpc.assert_called_once_with(
            "wallet_bridge_api.find_rc_accounts",
            [[["futuremind"]]],
        )

        self.assertEqual(
            state["account"],
            "futuremind",
        )

    @patch("app.rc_state.rpc_call")
    def test_at_username_is_canonicalized(
        self,
        rpc,
    ):
        rpc.return_value = [
            valid_rc_account(),
        ]

        state = get_resource_credit_state(
            "@FutureMind"
        )

        rpc.assert_called_once_with(
            "wallet_bridge_api.find_rc_accounts",
            [[["futuremind"]]],
        )

        self.assertEqual(
            state["account"],
            "futuremind",
        )

    @patch("app.rc_state.rpc_call")
    def test_exposes_current_manabar_state(
        self,
        rpc,
    ):
        rpc.return_value = [
            valid_rc_account(),
        ]

        state = get_resource_credit_state(
            "futuremind"
        )

        self.assertEqual(
            state["current_mana"],
            2051947807884,
        )
        self.assertEqual(
            state["max_rc"],
            2052630900121,
        )
        self.assertEqual(
            state["last_update_time"],
            1796849898,
        )

    @patch("app.rc_state.rpc_call")
    def test_preserves_delegation_state(
        self,
        rpc,
    ):
        value = valid_rc_account()
        value["delegated_rc"] = 123
        value["received_delegated_rc"] = 456

        rpc.return_value = [value]

        state = get_resource_credit_state(
            "futuremind"
        )

        self.assertEqual(
            state["delegated_rc"],
            123,
        )
        self.assertEqual(
            state["received_delegated_rc"],
            456,
        )

    @patch("app.rc_state.rpc_call")
    def test_state_identifies_live_hive_source(
        self,
        rpc,
    ):
        rpc.return_value = [
            valid_rc_account(),
        ]

        state = get_resource_credit_state(
            "futuremind"
        )

        self.assertEqual(
            state["source"],
            "Hive blockchain RC API",
        )
        self.assertEqual(
            state["retrieval_type"],
            "resource_credit_state",
        )

    @patch("app.rc_state.rpc_call")
    def test_empty_result_is_account_not_found(
        self,
        rpc,
    ):
        rpc.return_value = []

        with self.assertRaises(
            HiveAccountNotFound
        ):
            get_resource_credit_state(
                "missing-account"
            )

    @patch("app.rc_state.rpc_call")
    def test_rejects_non_list_response(
        self,
        rpc,
    ):
        rpc.return_value = {
            "account": "futuremind",
        }

        with self.assertRaisesRegex(
            HiveError,
            "unexpected RC response",
        ):
            get_resource_credit_state(
                "futuremind"
            )

    @patch("app.rc_state.rpc_call")
    def test_rejects_missing_manabar(
        self,
        rpc,
    ):
        value = valid_rc_account()
        value.pop("rc_manabar")

        rpc.return_value = [value]

        with self.assertRaisesRegex(
            HiveError,
            "missing RC manabar",
        ):
            get_resource_credit_state(
                "futuremind"
            )

    @patch("app.rc_state.rpc_call")
    def test_rejects_invalid_numeric_state(
        self,
        rpc,
    ):
        value = valid_rc_account()
        value["rc_manabar"]["current_mana"] = (
            "not-a-number"
        )

        rpc.return_value = [value]

        with self.assertRaisesRegex(
            HiveError,
            r"(?i)invalid RC numeric state",
        ):
            get_resource_credit_state(
                "futuremind"
            )

    @patch("app.rc_state.rpc_call")
    def test_does_not_mutate_rpc_payload(
        self,
        rpc,
    ):
        value = valid_rc_account()
        original = {
            **value,
            "rc_manabar": dict(
                value["rc_manabar"]
            ),
            "max_rc_creation_adjustment": dict(
                value[
                    "max_rc_creation_adjustment"
                ]
            ),
        }

        rpc.return_value = [value]

        get_resource_credit_state(
            "futuremind"
        )

        self.assertEqual(
            value,
            original,
        )


if __name__ == "__main__":
    unittest.main()


class ResourceCreditStateHardeningTests(unittest.TestCase):
    @patch("app.rc_state.rpc_call")
    def test_rejects_response_for_wrong_account(
        self,
        rpc,
    ):
        value = valid_rc_account()
        value["account"] = "someone-else"
        rpc.return_value = [value]

        with self.assertRaisesRegex(
            HiveError,
            "unexpected account",
        ):
            get_resource_credit_state(
                "futuremind"
            )

    @patch("app.rc_state.rpc_call")
    def test_rejects_negative_max_rc(
        self,
        rpc,
    ):
        value = valid_rc_account()
        value["max_rc"] = -1
        rpc.return_value = [value]

        with self.assertRaisesRegex(
            HiveError,
            "max_rc",
        ):
            get_resource_credit_state(
                "futuremind"
            )


if __name__ == "__main__":
    unittest.main()


from app.rc_state import calculate_resource_credit_manabar


class ResourceCreditManabarCalculationTests(unittest.TestCase):
    def test_no_elapsed_time_preserves_stored_mana(self):
        result = calculate_resource_credit_manabar(
            current_mana=500,
            max_rc=1000,
            last_update_time=1000,
            now=1000,
        )

        self.assertEqual(
            result["current_mana"],
            500,
        )
        self.assertEqual(
            result["max_mana"],
            1000,
        )
        self.assertEqual(
            result["percentage"],
            5000,
        )

    def test_half_regeneration_window_adds_half_max_rc(self):
        result = calculate_resource_credit_manabar(
            current_mana=0,
            max_rc=1000,
            last_update_time=1000,
            now=217000,
        )

        self.assertEqual(
            result["current_mana"],
            500,
        )
        self.assertEqual(
            result["percentage"],
            5000,
        )

    def test_full_regeneration_window_restores_max_rc(self):
        result = calculate_resource_credit_manabar(
            current_mana=0,
            max_rc=1000,
            last_update_time=1000,
            now=433000,
        )

        self.assertEqual(
            result["current_mana"],
            1000,
        )
        self.assertEqual(
            result["percentage"],
            10000,
        )

    def test_percentage_caps_at_one_hundred_percent(self):
        result = calculate_resource_credit_manabar(
            current_mana=1000,
            max_rc=1000,
            last_update_time=1000,
            now=433000,
        )

        self.assertEqual(
            result["percentage"],
            10000,
        )

    def test_negative_percentage_clamps_to_zero(self):
        result = calculate_resource_credit_manabar(
            current_mana=-2000,
            max_rc=1000,
            last_update_time=1000,
            now=1000,
        )

        self.assertEqual(
            result["percentage"],
            0,
        )

    def test_percentage_uses_basis_points(self):
        result = calculate_resource_credit_manabar(
            current_mana=333,
            max_rc=1000,
            last_update_time=1000,
            now=1000,
        )

        self.assertEqual(
            result["percentage"],
            3330,
        )

    def test_seconds_until_full_from_half_charge(self):
        result = calculate_resource_credit_manabar(
            current_mana=500,
            max_rc=1000,
            last_update_time=1000,
            now=1000,
        )

        self.assertEqual(
            result["seconds_until_full"],
            216000,
        )

    def test_full_account_has_zero_seconds_until_full(self):
        result = calculate_resource_credit_manabar(
            current_mana=1000,
            max_rc=1000,
            last_update_time=1000,
            now=1000,
        )

        self.assertEqual(
            result["seconds_until_full"],
            0,
        )

    def test_elapsed_regeneration_reduces_time_until_full(self):
        result = calculate_resource_credit_manabar(
            current_mana=500,
            max_rc=1000,
            last_update_time=1000,
            now=109000,
        )

        self.assertEqual(
            result["current_mana"],
            750,
        )
        self.assertEqual(
            result["seconds_until_full"],
            108000,
        )

    def test_future_last_update_time_does_not_regenerate_backwards(self):
        result = calculate_resource_credit_manabar(
            current_mana=500,
            max_rc=1000,
            last_update_time=2000,
            now=1000,
        )

        self.assertEqual(
            result["current_mana"],
            500,
        )

    def test_zero_max_rc_is_handled_safely(self):
        result = calculate_resource_credit_manabar(
            current_mana=0,
            max_rc=0,
            last_update_time=1000,
            now=1000,
        )

        self.assertEqual(
            result["percentage"],
            0,
        )
        self.assertEqual(
            result["seconds_until_full"],
            0,
        )


from unittest.mock import patch

from app.rc_state import build_current_resource_credit_state


class CurrentResourceCreditStateTests(unittest.TestCase):
    @patch("app.rc_state.time.time")
    @patch("app.rc_state.get_resource_credit_state")
    def test_builds_current_state_from_live_rc_state(
        self,
        get_state,
        clock,
    ):
        get_state.return_value = {
            "source": "Hive blockchain RC API",
            "retrieval_type": "resource_credit_state",
            "account": "futuremind",
            "current_mana": 500,
            "max_rc": 1000,
            "last_update_time": 1000,
            "delegated_rc": 0,
            "received_delegated_rc": 0,
        }
        clock.return_value = 109000

        state = build_current_resource_credit_state(
            "futuremind"
        )

        self.assertEqual(
            state["stored_current_mana"],
            500,
        )
        self.assertEqual(
            state["calculated_mana"],
            750,
        )
        self.assertEqual(
            state["available_rc"],
            750,
        )
        self.assertEqual(
            state["max_rc"],
            1000,
        )
        self.assertEqual(
            state["percentage"],
            7500,
        )
        self.assertEqual(
            state["seconds_until_full"],
            108000,
        )

    @patch("app.rc_state.time.time")
    @patch("app.rc_state.get_resource_credit_state")
    def test_available_rc_is_capped_at_maximum(
        self,
        get_state,
        clock,
    ):
        get_state.return_value = {
            "source": "Hive blockchain RC API",
            "retrieval_type": "resource_credit_state",
            "account": "futuremind",
            "current_mana": 1000,
            "max_rc": 1000,
            "last_update_time": 1000,
            "delegated_rc": 0,
            "received_delegated_rc": 0,
        }
        clock.return_value = 433000

        state = build_current_resource_credit_state(
            "futuremind"
        )

        self.assertGreater(
            state["calculated_mana"],
            state["max_rc"],
        )
        self.assertEqual(
            state["available_rc"],
            1000,
        )
        self.assertEqual(
            state["percentage"],
            10000,
        )
        self.assertEqual(
            state["seconds_until_full"],
            0,
        )

    @patch("app.rc_state.time.time")
    @patch("app.rc_state.get_resource_credit_state")
    def test_available_rc_never_presents_negative_value(
        self,
        get_state,
        clock,
    ):
        get_state.return_value = {
            "source": "Hive blockchain RC API",
            "retrieval_type": "resource_credit_state",
            "account": "futuremind",
            "current_mana": -500,
            "max_rc": 1000,
            "last_update_time": 1000,
            "delegated_rc": 0,
            "received_delegated_rc": 0,
        }
        clock.return_value = 1000

        state = build_current_resource_credit_state(
            "futuremind"
        )

        self.assertEqual(
            state["available_rc"],
            0,
        )
        self.assertEqual(
            state["percentage"],
            0,
        )

    @patch("app.rc_state.time.time")
    @patch("app.rc_state.get_resource_credit_state")
    def test_current_state_preserves_provenance(
        self,
        get_state,
        clock,
    ):
        get_state.return_value = {
            "source": "Hive blockchain RC API",
            "retrieval_type": "resource_credit_state",
            "account": "futuremind",
            "current_mana": 500,
            "max_rc": 1000,
            "last_update_time": 1000,
            "delegated_rc": 123,
            "received_delegated_rc": 456,
        }
        clock.return_value = 1000

        state = build_current_resource_credit_state(
            "@futuremind"
        )

        self.assertEqual(
            state["source"],
            "Hive blockchain RC API",
        )
        self.assertEqual(
            state["retrieval_type"],
            "resource_credit_state",
        )
        self.assertEqual(
            state["account"],
            "futuremind",
        )
        self.assertEqual(
            state["delegated_rc"],
            123,
        )
        self.assertEqual(
            state["received_delegated_rc"],
            456,
        )
        self.assertEqual(
            state["calculated_at"],
            1000,
        )

    @patch("app.rc_state.time.time")
    @patch("app.rc_state.get_resource_credit_state")
    def test_full_recharge_timestamp_is_derived(
        self,
        get_state,
        clock,
    ):
        get_state.return_value = {
            "source": "Hive blockchain RC API",
            "retrieval_type": "resource_credit_state",
            "account": "futuremind",
            "current_mana": 500,
            "max_rc": 1000,
            "last_update_time": 1000,
            "delegated_rc": 0,
            "received_delegated_rc": 0,
        }
        clock.return_value = 1000

        state = build_current_resource_credit_state(
            "futuremind"
        )

        self.assertEqual(
            state["full_recharge_at"],
            217000,
        )
