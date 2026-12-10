import unittest

from app.comment_theme_summary import (
    CommentThemeSummaryError,
    build_comment_theme_evidence,
    is_comment_theme_summary_request,
    validate_comment_theme_summary,
)


def comment_evidence():
    return {
        "source": "Hive blockchain public API",
        "retrieval_type": "account_comments",
        "account": "futuremind",
        "requested_comments": 20,
        "retrieved_comments": 3,
        "scope": "bounded_recent_sample",
        "result_scope": (
            "A bounded set of recent comments authored by the "
            "requested account."
        ),
        "comments": [
            {
                "author": "futuremind",
                "created": "2026-12-09T12:00:00",
                "title": "RE: Health update",
                "body_excerpt": (
                    "I'm sorry you experienced this serious "
                    "health problem. I'm glad you are recovering."
                ),
                "immediate_parent_author": "alice",
                "relationship": "nested_reply_to_comment",
                "url": "/health-comment",
            },
            {
                "author": "futuremind",
                "created": "2026-12-09T13:00:00",
                "title": "RE: Art project",
                "body_excerpt": (
                    "I like the symmetry technique. Nice work!"
                ),
                "immediate_parent_author": "bob",
                "relationship": "direct_reply_to_root_content",
                "url": "/art-comment",
            },
            {
                "author": "futuremind",
                "created": "2026-12-09T14:00:00",
                "title": "RE: Ask Hive",
                "body_excerpt": (
                    "Thank you for supporting the Ask Hive project."
                ),
                "immediate_parent_author": "carol",
                "relationship": "nested_reply_to_comment",
                "url": "/askhive-comment",
            },
        ],
    }


class CommentThemeSummaryIntentTests(unittest.TestCase):
    def test_talking_about_requests_theme_summary(self):
        self.assertTrue(
            is_comment_theme_summary_request(
                "What has futuremind been talking "
                "to people about on Hive?"
            )
        )

    def test_discussing_requests_theme_summary(self):
        self.assertTrue(
            is_comment_theme_summary_request(
                "What has futuremind been discussing "
                "with people on Hive?"
            )
        )

    def test_conversations_requests_theme_summary(self):
        self.assertTrue(
            is_comment_theme_summary_request(
                "What conversations has futuremind "
                "been having on Hive?"
            )
        )

    def test_plain_comment_listing_does_not_request_summary(self):
        self.assertFalse(
            is_comment_theme_summary_request(
                "Show me futuremind's recent comments."
            )
        )

    def test_non_string_is_not_summary_intent(self):
        self.assertFalse(
            is_comment_theme_summary_request(None)
        )


class CommentThemeEvidenceTests(unittest.TestCase):
    def test_builds_bounded_theme_evidence(self):
        evidence = build_comment_theme_evidence(
            comment_evidence()
        )

        self.assertEqual(
            evidence["retrieval_type"],
            "account_comment_themes",
        )
        self.assertEqual(
            evidence["source_retrieval_type"],
            "account_comments",
        )
        self.assertEqual(
            evidence["scope"],
            "bounded_recent_sample",
        )
        self.assertEqual(
            evidence["account"],
            "futuremind",
        )
        self.assertEqual(
            len(evidence["comments"]),
            3,
        )

    def test_preserves_only_supported_comment_fields(self):
        evidence = build_comment_theme_evidence(
            comment_evidence()
        )

        self.assertEqual(
            set(evidence["comments"][0]),
            {
                "created",
                "title",
                "body_excerpt",
                "immediate_parent_author",
                "relationship",
                "url",
            },
        )

    def test_rejects_non_comment_evidence(self):
        with self.assertRaises(
            CommentThemeSummaryError
        ):
            build_comment_theme_evidence({
                "retrieval_type": "web_search",
                "results": [],
            })


class CommentThemeSummaryValidationTests(unittest.TestCase):
    def test_accepts_bounded_supported_summary(self):
        answer = (
            "Based on a bounded sample of 3 recent comments "
            "retrieved from Hive's public API, @futuremind "
            "has recently discussed health and recovery, "
            "creative work, and the Ask Hive project."
        )

        self.assertEqual(
            validate_comment_theme_summary(
                answer,
                comment_evidence(),
            ),
            answer,
        )

    def test_rejects_summary_without_bounded_language(self):
        with self.assertRaises(
            CommentThemeSummaryError
        ):
            validate_comment_theme_summary(
                (
                    "@futuremind talks about health, art, "
                    "and Ask Hive."
                ),
                comment_evidence(),
            )

    def test_rejects_exhaustive_claims(self):
        with self.assertRaises(
            CommentThemeSummaryError
        ):
            validate_comment_theme_summary(
                (
                    "Based on a bounded sample of 3 recent "
                    "comments retrieved from Hive's public API, "
                    "these are all the topics @futuremind "
                    "talks about."
                ),
                comment_evidence(),
            )


if __name__ == "__main__":
    unittest.main()


class CommentThemeGenerationInstructionTests(unittest.TestCase):
    def test_evidence_requires_explicit_bounded_opening(self):
        evidence = build_comment_theme_evidence(
            comment_evidence()
        )

        self.assertIn(
            "Based on a bounded sample of 3 recent comments",
            evidence["required_opening"],
        )
        self.assertIn(
            "Hive's public API",
            evidence["required_opening"],
        )

    def test_evidence_forbids_account_level_profile(self):
        evidence = build_comment_theme_evidence(
            comment_evidence()
        )

        rules = " ".join(
            evidence["summary_rules"]
        ).lower()

        self.assertIn(
            "personality or engagement conclusion",
            rules,
        )
        self.assertIn(
            "main, usual, permanent, or complete interests",
            rules,
        )
