import unittest

from app.account_resolver import (
    detect_bare_account_candidate,
)


class BareAccountCandidateTests(unittest.TestCase):
    def assert_candidate(
        self,
        message,
        expected,
    ):
        self.assertEqual(
            detect_bare_account_candidate(message),
            expected,
        )

    def test_detects_rc_does_account_have_form(self):
        self.assert_candidate(
            (
                "How many Resource Credits does "
                "futuremind have?"
            ),
            "futuremind",
        )

    def test_detects_short_rc_does_account_have_form(self):
        self.assert_candidate(
            "How much RC does futuremind have?",
            "futuremind",
        )

    def test_detects_possessive_rc_form(self):
        self.assert_candidate(
            "How much of futuremind's RC is available?",
            "futuremind",
        )

    def test_detects_possessive_recharge_form(self):
        self.assert_candidate(
            "When will futuremind's RC recharge?",
            "futuremind",
        )

    def test_detects_bare_recent_posts_account(self):
        self.assert_candidate(
            "What has futuremind posted recently?",
            "futuremind",
        )

    def test_detects_bare_comments_account(self):
        self.assert_candidate(
            "What comments has futuremind made?",
            "futuremind",
        )

    def test_detects_possessive_posts_account(self):
        self.assert_candidate(
            "Show me futuremind's recent posts.",
            "futuremind",
        )

    def test_detects_explicit_hive_account_possessive(self):
        self.assert_candidate(
            "Tell me about futuremind's Hive account.",
            "futuremind",
        )

    def test_normalizes_candidate_case(self):
        self.assert_candidate(
            "How much RC does FutureMind have?",
            "futuremind",
        )

    def test_allows_valid_internal_hive_punctuation(self):
        self.assert_candidate(
            "How much RC does some-account have?",
            "some-account",
        )

    def test_at_username_is_left_to_existing_explicit_resolver(self):
        self.assertIsNone(
            detect_bare_account_candidate(
                "How much RC does @futuremind have?"
            )
        )

    def test_protocol_question_has_no_account_candidate(self):
        self.assertIsNone(
            detect_bare_account_candidate(
                "How do Resource Credits work?"
            )
        )

    def test_current_rc_system_has_no_account_candidate(self):
        self.assertIsNone(
            detect_bare_account_candidate(
                "What is the current RC system?"
            )
        )

    def test_future_is_not_mistaken_for_account(self):
        self.assertIsNone(
            detect_bare_account_candidate(
                "Tell me about future technology."
            )
        )

    def test_creative_post_request_has_no_account_candidate(self):
        self.assertIsNone(
            detect_bare_account_candidate(
                "Write a post about gardening."
            )
        )

    def test_generic_comments_request_has_no_account_candidate(self):
        self.assertIsNone(
            detect_bare_account_candidate(
                "Explain how comments work."
            )
        )

    def test_generic_have_question_has_no_account_candidate(self):
        self.assertIsNone(
            detect_bare_account_candidate(
                "How much time does this process have?"
            )
        )

    def test_empty_message_has_no_candidate(self):
        self.assertIsNone(
            detect_bare_account_candidate("   ")
        )

    def test_non_string_message_has_no_candidate(self):
        self.assertIsNone(
            detect_bare_account_candidate(None)
        )


if __name__ == "__main__":
    unittest.main()


from unittest.mock import patch

from app.account_resolver import (
    resolve_bare_hive_account,
)
from app.hive import (
    HiveAccountNotFound,
    HiveUnavailable,
)


class BareAccountVerificationTests(unittest.TestCase):
    @patch("app.account_resolver.get_account")
    def test_verified_candidate_returns_canonical_account(
        self,
        get_account,
    ):
        get_account.return_value = {
            "name": "futuremind",
        }

        result = resolve_bare_hive_account(
            "How much RC does futuremind have?"
        )

        get_account.assert_called_once_with(
            "futuremind"
        )
        self.assertEqual(
            result,
            "futuremind",
        )

    @patch("app.account_resolver.get_account")
    def test_verified_candidate_uses_returned_account_identity(
        self,
        get_account,
    ):
        get_account.return_value = {
            "name": "FutureMind",
        }

        result = resolve_bare_hive_account(
            "How much RC does futuremind have?"
        )

        self.assertEqual(
            result,
            "futuremind",
        )

    @patch("app.account_resolver.get_account")
    def test_missing_candidate_returns_none(
        self,
        get_account,
    ):
        get_account.side_effect = (
            HiveAccountNotFound(
                "not found"
            )
        )

        result = resolve_bare_hive_account(
            "How much RC does not-real have?"
        )

        self.assertIsNone(result)

    @patch("app.account_resolver.get_account")
    def test_non_account_question_never_calls_hive(
        self,
        get_account,
    ):
        result = resolve_bare_hive_account(
            "How do Resource Credits work?"
        )

        self.assertIsNone(result)
        get_account.assert_not_called()

    @patch("app.account_resolver.get_account")
    def test_explicit_at_account_is_not_reverified_here(
        self,
        get_account,
    ):
        result = resolve_bare_hive_account(
            "How much RC does @futuremind have?"
        )

        self.assertIsNone(result)
        get_account.assert_not_called()

    @patch("app.account_resolver.get_account")
    def test_hive_unavailable_is_not_hidden(
        self,
        get_account,
    ):
        get_account.side_effect = (
            HiveUnavailable(
                "Hive unavailable"
            )
        )

        with self.assertRaises(
            HiveUnavailable
        ):
            resolve_bare_hive_account(
                "How much RC does futuremind have?"
            )

    @patch("app.account_resolver.get_account")
    def test_malformed_account_response_fails_closed(
        self,
        get_account,
    ):
        get_account.return_value = {
            "created": "example",
        }

        self.assertIsNone(
            resolve_bare_hive_account(
                "How much RC does futuremind have?"
            )
        )

    @patch("app.account_resolver.get_account")
    def test_unexpected_returned_identity_fails_closed(
        self,
        get_account,
    ):
        get_account.return_value = {
            "name": "someone-else",
        }

        self.assertIsNone(
            resolve_bare_hive_account(
                "How much RC does futuremind have?"
            )
        )


class ConversationAccountCandidateTests(unittest.TestCase):
    def test_detects_account_talking_to_people(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertEqual(
            detect_bare_account_candidate(
                "What are some things futuremind has been "
                "talking to people about on Hive?"
            ),
            "futuremind",
        )

    def test_detects_account_discussing_with_people(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertEqual(
            detect_bare_account_candidate(
                "What has futuremind been discussing "
                "with people on Hive?"
            ),
            "futuremind",
        )

    def test_detects_account_conversations(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertEqual(
            detect_bare_account_candidate(
                "What conversations has futuremind "
                "been having on Hive?"
            ),
            "futuremind",
        )

    def test_does_not_extract_hive_as_account(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertIsNone(
            detect_bare_account_candidate(
                "Why are people talking about Hive?"
            )
        )


class RecentConversationAccountCandidateTests(unittest.TestCase):
    def test_detects_account_talking_in_comments_with_hive_users(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertEqual(
            detect_bare_account_candidate(
                "tell me some different things futuremind "
                "is talking about in comments with other "
                "hive users lately"
            ),
            "futuremind",
        )

    def test_detects_account_discussing_in_comments(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertEqual(
            detect_bare_account_candidate(
                "What topics is futuremind discussing in "
                "comments with other Hive users lately?"
            ),
            "futuremind",
        )

    def test_detects_account_recent_comment_conversations(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertEqual(
            detect_bare_account_candidate(
                "Summarize futuremind's recent conversations "
                "in comments on Hive."
            ),
            "futuremind",
        )

    def test_does_not_extract_comments_as_account(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )

        self.assertIsNone(
            detect_bare_account_candidate(
                "What are people discussing in comments "
                "with other Hive users lately?"
            )
        )
