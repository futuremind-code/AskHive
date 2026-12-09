import unittest
from unittest.mock import patch

from app.main import answer_question


def live_rc_state():
    return {
        "source": "Hive blockchain RC API",
        "retrieval_type": "resource_credit_state",
        "account": "futuremind",
        "stored_current_mana": 1000,
        "last_update_time": 1234567890,
        "calculated_at": 1234567890,
        "calculated_mana": 1000,
        "available_rc": 1000,
        "max_rc": 2000,
        "percentage": 5000,
        "seconds_until_full": 216000,
        "full_recharge_at": 1234783890,
        "delegated_rc": 0,
        "received_delegated_rc": 0,
    }


class ResourceCreditStateRouteTests(unittest.TestCase):
    @patch(
        "app.main.build_current_resource_credit_state",
        create=True,
    )
    @patch(
        "app.main.resolve_bare_hive_account",
        create=True,
    )
    def test_bare_account_rc_request_uses_live_rc_state(
        self,
        resolve_account,
        get_rc_state,
    ):
        resolve_account.return_value = "futuremind"
        get_rc_state.return_value = live_rc_state()

        result = answer_question(
            "How much RC does futuremind have?"
        )

        resolve_account.assert_called_once_with(
            "How much RC does futuremind have?"
        )
        get_rc_state.assert_called_once_with(
            "futuremind"
        )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["account"],
            "futuremind",
        )
        self.assertEqual(
            result["retrieval_type"],
            "resource_credit_state",
        )

    @patch(
        "app.main.build_current_resource_credit_state",
        create=True,
    )
    @patch(
        "app.main.resolve_bare_hive_account",
        create=True,
    )
    def test_explicit_account_rc_request_uses_same_live_rc_state(
        self,
        resolve_account,
        get_rc_state,
    ):
        get_rc_state.return_value = live_rc_state()

        result = answer_question(
            "How much RC does @futuremind have?"
        )

        resolve_account.assert_not_called()
        get_rc_state.assert_called_once_with(
            "futuremind"
        )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["account"],
            "futuremind",
        )
        self.assertEqual(
            result["retrieval_type"],
            "resource_credit_state",
        )

    @patch(
        "app.main.build_current_resource_credit_state",
        create=True,
    )
    def test_static_rc_protocol_question_does_not_use_live_state(
        self,
        get_rc_state,
    ):
        result = answer_question(
            "How do Resource Credits work?"
        )

        get_rc_state.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "protocol_evidence_contract",
        )

    @patch(
        "app.main.build_current_resource_credit_state",
        create=True,
    )
    @patch(
        "app.main.resolve_bare_hive_account",
        create=True,
    )
    def test_bare_and_explicit_forms_have_same_response_contract(
        self,
        resolve_account,
        get_rc_state,
    ):
        resolve_account.return_value = "futuremind"
        get_rc_state.return_value = live_rc_state()

        bare = answer_question(
            "How much RC does futuremind have?"
        )

        explicit = answer_question(
            "How much RC does @futuremind have?"
        )

        for field in (
            "status",
            "grounded",
            "account",
            "retrieval_type",
        ):
            with self.subTest(field=field):
                self.assertEqual(
                    bare[field],
                    explicit[field],
                )


if __name__ == "__main__":
    unittest.main()


from app.main import is_account_rc_state_request


class ResourceCreditStateIntentTests(unittest.TestCase):
    def test_rc_amount_is_live_state_intent(self):
        self.assertTrue(
            is_account_rc_state_request(
                "How much RC does futuremind have?",
                "futuremind",
            )
        )

    def test_explicit_account_rc_amount_is_live_state_intent(self):
        self.assertTrue(
            is_account_rc_state_request(
                "How much RC does @futuremind have?",
                "futuremind",
            )
        )

    def test_current_resource_credits_are_live_state_intent(self):
        self.assertTrue(
            is_account_rc_state_request(
                "What are futuremind's current Resource Credits?",
                "futuremind",
            )
        )

    def test_rc_balance_is_live_state_intent(self):
        self.assertTrue(
            is_account_rc_state_request(
                "Show me futuremind's RC balance.",
                "futuremind",
            )
        )

    def test_rc_recharge_for_account_is_live_state_intent(self):
        self.assertTrue(
            is_account_rc_state_request(
                "When will futuremind's RC recharge?",
                "futuremind",
            )
        )

    def test_generic_rc_protocol_is_not_account_state(self):
        self.assertFalse(
            is_account_rc_state_request(
                "How do Resource Credits work?",
                None,
            )
        )

    def test_generic_rc_regeneration_is_not_account_state(self):
        self.assertFalse(
            is_account_rc_state_request(
                "How does RC regeneration work?",
                None,
            )
        )

    def test_account_without_rc_is_not_rc_state(self):
        self.assertFalse(
            is_account_rc_state_request(
                "What has @futuremind posted recently?",
                "futuremind",
            )
        )


from app.main import present_resource_credit_state


class ResourceCreditStatePresenterTests(unittest.TestCase):
    def current_state(
        self,
        *,
        percentage=7500,
        seconds_until_full=108000,
    ):
        return {
            "source": "Hive blockchain RC API",
            "retrieval_type": "resource_credit_state",
            "account": "futuremind",
            "stored_current_mana": 500,
            "last_update_time": 1000,
            "calculated_at": 109000,
            "calculated_mana": 750,
            "available_rc": 750,
            "max_rc": 1000,
            "percentage": percentage,
            "seconds_until_full": seconds_until_full,
            "full_recharge_at": (
                109000 + seconds_until_full
            ),
            "delegated_rc": 0,
            "received_delegated_rc": 0,
        }

    def test_presenter_shows_available_percentage(self):
        answer = present_resource_credit_state(
            self.current_state()
        )

        self.assertIn(
            "75.00%",
            answer,
        )

    def test_presenter_shows_bounded_available_rc(self):
        state = self.current_state(
            percentage=10000,
            seconds_until_full=0,
        )
        state["calculated_mana"] = 1200
        state["available_rc"] = 1000
        state["max_rc"] = 1000

        answer = present_resource_credit_state(
            state
        )

        self.assertIn(
            "Available RC: 1,000",
            answer,
        )
        self.assertNotIn(
            "1,200",
            answer,
        )

    def test_presenter_says_fully_recharged_when_full(self):
        answer = present_resource_credit_state(
            self.current_state(
                percentage=10000,
                seconds_until_full=0,
            )
        )

        self.assertIn(
            "Fully recharged: Yes",
            answer,
        )

    def test_presenter_shows_time_until_full_when_not_full(self):
        answer = present_resource_credit_state(
            self.current_state(
                percentage=7500,
                seconds_until_full=108000,
            )
        )

        self.assertIn(
            "Time until full:",
            answer,
        )
        self.assertNotIn(
            "Fully recharged: Yes",
            answer,
        )

    def test_presenter_does_not_expose_raw_calculated_mana(self):
        state = self.current_state(
            percentage=10000,
            seconds_until_full=0,
        )
        state["calculated_mana"] = 987654321
        state["available_rc"] = 1000
        state["max_rc"] = 1000

        answer = present_resource_credit_state(
            state
        )

        self.assertNotIn(
            "987,654,321",
            answer,
        )
