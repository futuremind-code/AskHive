import unittest

from app.compound_intent import (
    CompoundIntent,
    detect_compound_intent,
)


class CompoundIntentDetectionTests(unittest.TestCase):
    def test_detects_live_witness_plus_protocol(self):
        self.assertEqual(
            detect_compound_intent(
                "Who is producing Hive blocks right now, "
                "and what does a witness do?"
            ),
            CompoundIntent.LIVE_WITNESS_AND_PROTOCOL,
        )

    def test_detects_live_account_rc_plus_protocol(self):
        self.assertEqual(
            detect_compound_intent(
                "Does @futuremind currently have enough Resource "
                "Credits to keep using Hive, and what causes "
                "Resource Credits to recover?"
            ),
            CompoundIntent.LIVE_ACCOUNT_RC_AND_PROTOCOL,
        )

    def test_live_witness_only_is_not_compound(self):
        self.assertIsNone(
            detect_compound_intent(
                "Who is producing the current Hive block?"
            )
        )

    def test_witness_protocol_only_is_not_compound(self):
        self.assertIsNone(
            detect_compound_intent(
                "What does a Hive witness do?"
            )
        )

    def test_live_account_rc_only_is_not_compound(self):
        self.assertIsNone(
            detect_compound_intent(
                "How much Resource Credit does @futuremind "
                "currently have?"
            )
        )

    def test_rc_protocol_only_is_not_compound(self):
        self.assertIsNone(
            detect_compound_intent(
                "What causes Resource Credits to recover?"
            )
        )

    def test_unrelated_and_question_is_not_compound(self):
        self.assertIsNone(
            detect_compound_intent(
                "How are you doing, and what is your favorite color?"
            )
        )

    def test_non_string_is_not_compound(self):
        self.assertIsNone(
            detect_compound_intent(None)
        )

    def test_empty_message_is_not_compound(self):
        self.assertIsNone(
            detect_compound_intent("   ")
        )


if __name__ == "__main__":
    unittest.main()


class MixedHiveWebIntentDetectionTests(unittest.TestCase):
    def test_detects_rc_comparison_with_current_blockchain(self):
        self.assertEqual(
            detect_compound_intent(
                "Compare Hive's Resource Credit model with how "
                "another current blockchain handles transaction "
                "access. Clearly separate Hive protocol facts "
                "from external research."
            ),
            CompoundIntent.HIVE_RC_AND_WEB_COMPARISON,
        )

    def test_detects_rc_comparison_with_other_blockchain(self):
        self.assertEqual(
            detect_compound_intent(
                "Compare Hive Resource Credits with another "
                "blockchain's transaction access model."
            ),
            CompoundIntent.HIVE_RC_AND_WEB_COMPARISON,
        )

    def test_plain_rc_protocol_question_is_not_mixed(self):
        self.assertIsNone(
            detect_compound_intent(
                "How do Hive Resource Credits work?"
            )
        )

    def test_plain_blockchain_comparison_without_hive_rc_is_not_mixed(
        self,
    ):
        self.assertIsNone(
            detect_compound_intent(
                "Compare how Ethereum and Solana handle "
                "transaction fees."
            )
        )

    def test_hive_rc_and_unrelated_and_question_is_not_mixed(self):
        self.assertIsNone(
            detect_compound_intent(
                "How do Hive Resource Credits work, and "
                "what is your favorite color?"
            )
        )
