import unittest

from app.main import answer_question
from unittest.mock import patch

from app.main import (
    ChatRequest,
    chat,
    is_account_comment_request,
)


class CommentRouteTests(unittest.TestCase):
    def test_routes_explicit_comment_question(self):
        self.assertTrue(
            is_account_comment_request(
                "What comments has @futuremind made?",
                "futuremind",
            )
        )

    def test_routes_comments_by_account(self):
        self.assertTrue(
            is_account_comment_request(
                "Show comments by @futuremind",
                "futuremind",
            )
        )

    def test_routes_commented_wording(self):
        self.assertTrue(
            is_account_comment_request(
                "What has @futuremind commented?",
                "futuremind",
            )
        )

    def test_routes_written_replies(self):
        self.assertTrue(
            is_account_comment_request(
                "Show replies written by @futuremind",
                "futuremind",
            )
        )

    def test_does_not_steal_post_question(self):
        self.assertFalse(
            is_account_comment_request(
                "What posts has @futuremind written?",
                "futuremind",
            )
        )

    def test_does_not_steal_account_summary(self):
        self.assertFalse(
            is_account_comment_request(
                "Tell me about @futuremind",
                "futuremind",
            )
        )

    def test_requires_account(self):
        self.assertFalse(
            is_account_comment_request(
                "Show me recent comments",
                None,
            )
        )

    @patch("app.main.generate")
    @patch("app.main.present_recent_comments")
    @patch("app.main.fetch_account_comments")
    def test_simple_comment_list_bypasses_generate(
        self,
        fetch_comments,
        presenter,
        generate,
    ):
        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 1,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "author": "futuremind",
                    "created": "2026-12-08T05:39:48",
                    "body_excerpt": "Newest comment.",
                    "immediate_parent_author": "bob",
                    "relationship": (
                        "direct_reply_to_root_content"
                    ),
                    "url": "/test/comment",
                }
            ],
        }

        fetch_comments.return_value = evidence
        presenter.return_value = (
            "Deterministic comment answer."
        )

        response = chat(
            ChatRequest(
                message=(
                    "What comments has @futuremind made recently?"
                )
            )
        )

        fetch_comments.assert_called_once_with(
            "futuremind",
            limit=20,
        )
        presenter.assert_called_once_with(
            evidence,
            limit=5,
        )
        generate.assert_not_called()

        self.assertEqual(response["status"], "ok")
        self.assertTrue(response["grounded"])
        self.assertEqual(
            response["retrieval_type"],
            "account_comments",
        )
        self.assertEqual(
            response["answer"],
            "Deterministic comment answer.",
        )

    @patch("app.main.generate")
    @patch("app.main.present_recent_comments")
    @patch("app.main.build_account_evidence")
    @patch("app.main.fetch_account_comments")
    def test_explicit_comment_route_precedes_account_summary(
        self,
        fetch_comments,
        account_summary,
        presenter,
        generate,
    ):
        fetch_comments.return_value = {
            "source": "Hive blockchain public API",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 1,
            "comments": [
                {
                    "author": "futuremind",
                    "permlink": "re-bob-example",
                    "title": "RE: Example",
                    "created": "2026-12-08T05:39:48",
                    "community": None,
                    "body_excerpt": "Example comment.",
                    "parent_author": "bob",
                    "parent_permlink": "example",
                    "depth": 1,
                    "children": 0,
                    "url": (
                        "/test/@bob/example"
                        "#@futuremind/re-bob-example"
                    ),
                }
            ],
        }
        presenter.return_value = "Comment answer."

        response = chat(
            ChatRequest(
                message=(
                    "What comments has @futuremind made?"
                )
            )
        )

        fetch_comments.assert_called_once_with(
            "futuremind",
            limit=20,
        )
        account_summary.assert_not_called()
        presenter.assert_called_once()
        generate.assert_not_called()

        self.assertEqual(response["status"], "ok")
        self.assertTrue(response["grounded"])
        self.assertEqual(
            response["retrieval_type"],
            "account_comments",
        )
        self.assertEqual(
            response["answer"],
            "Comment answer.",
        )


if __name__ == "__main__":
    unittest.main()


class NaturalConversationCommentIntentTests(unittest.TestCase):
    def test_talking_to_people_is_comment_intent(self):
        from app.main import is_account_comment_request

        self.assertTrue(
            is_account_comment_request(
                "What are some things futuremind has been "
                "talking to people about on Hive?",
                "futuremind",
            )
        )

    def test_discussing_with_people_is_comment_intent(self):
        from app.main import is_account_comment_request

        self.assertTrue(
            is_account_comment_request(
                "What has futuremind been discussing "
                "with people on Hive?",
                "futuremind",
            )
        )

    def test_conversations_is_comment_intent(self):
        from app.main import is_account_comment_request

        self.assertTrue(
            is_account_comment_request(
                "What conversations has futuremind "
                "been having on Hive?",
                "futuremind",
            )
        )

    def test_unrelated_talking_phrase_is_not_comment_intent(self):
        from app.main import is_account_comment_request

        self.assertFalse(
            is_account_comment_request(
                "Why are people talking about Hive?",
                None,
            )
        )


class NaturalConversationEndToEndRouteTests(unittest.TestCase):
    @patch("app.main.run_web_graph_sync")
    @patch("app.main.generate")
    @patch("app.main.present_recent_comments")
    @patch("app.main.fetch_account_comments")
    @patch("app.main.resolve_bare_hive_account")
    def test_talking_about_account_uses_hive_comments_not_web(
        self,
        resolve_account,
        fetch_comments,
        present_comments,
        generate,
        web_graph,
    ):
        question = (
            "what are some things futuremind has been "
            "talking to people about on hive"
        )

        resolve_account.return_value = "futuremind"

        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 2,
            "comments": [
                {
                    "author": "futuremind",
                    "body_excerpt": "Example discussion one.",
                },
                {
                    "author": "futuremind",
                    "body_excerpt": "Example discussion two.",
                },
            ],
        }

        fetch_comments.return_value = evidence
        present_comments.return_value = (
            "Recent Hive conversations for @futuremind."
        )
        generate.return_value = (
            "Based on a bounded sample of 2 recent comments "
            "retrieved from Hive's public API, @futuremind "
            "has recently discussed the topics represented "
            "in those supplied comments."
        )

        result = answer_question(question)

        resolve_account.assert_called_once_with(
            question
        )
        fetch_comments.assert_called_once_with(
            "futuremind",
            limit=20,
        )
        present_comments.assert_not_called()
        generate.assert_called_once()
        web_graph.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["account"],
            "futuremind",
        )
        self.assertEqual(
            result["retrieval_type"],
            "account_comment_themes",
        )
        self.assertIn(
            "bounded sample of 2 recent comments",
            result["answer"],
        )


class CommentThemeSummaryRouteTests(unittest.TestCase):
    @patch("app.main.generate")
    @patch("app.main.fetch_account_comments")
    @patch("app.main.resolve_bare_hive_account")
    def test_conversation_theme_request_summarizes_comment_evidence(
        self,
        resolve_account,
        fetch_comments,
        generate,
    ):
        question = (
            "what are some things futuremind has been "
            "talking to people about on hive"
        )

        resolve_account.return_value = "futuremind"

        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 2,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "created": "2026-12-09T12:00:00",
                    "title": "RE: Health update",
                    "body_excerpt": "Discussion about recovery.",
                    "immediate_parent_author": "alice",
                    "relationship": "nested_reply_to_comment",
                    "url": "/health",
                },
                {
                    "created": "2026-12-09T13:00:00",
                    "title": "RE: Ask Hive",
                    "body_excerpt": "Thanks for supporting Ask Hive.",
                    "immediate_parent_author": "bob",
                    "relationship": "nested_reply_to_comment",
                    "url": "/askhive",
                },
            ],
        }

        fetch_comments.return_value = evidence

        generate.return_value = (
            "Based on a bounded sample of 2 recent comments "
            "retrieved from Hive's public API, @futuremind "
            "has recently discussed recovery and the Ask Hive "
            "project."
        )

        result = answer_question(question)

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["retrieval_type"],
            "account_comment_themes",
        )

        generate.assert_called_once()

        generated_evidence = (
            generate.call_args.kwargs["evidence"]
        )

        self.assertEqual(
            generated_evidence["retrieval_type"],
            "account_comment_themes",
        )
        self.assertEqual(
            generated_evidence["scope"],
            "bounded_recent_sample",
        )

    @patch("app.main.generate")
    @patch("app.main.present_recent_comments")
    @patch("app.main.fetch_account_comments")
    @patch("app.main.resolve_bare_hive_account")
    def test_invalid_theme_summary_falls_back_to_comment_list(
        self,
        resolve_account,
        fetch_comments,
        presenter,
        generate,
    ):
        question = (
            "What has futuremind been talking "
            "to people about on Hive?"
        )

        resolve_account.return_value = "futuremind"

        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 1,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "body_excerpt": "Example discussion.",
                }
            ],
        }

        fetch_comments.return_value = evidence
        generate.return_value = (
            "@futuremind always talks about technology."
        )
        presenter.return_value = (
            "Here is the bounded recent comment evidence."
        )

        result = answer_question(question)

        presenter.assert_called_once_with(
            evidence,
            limit=5,
        )

        self.assertEqual(
            result["retrieval_type"],
            "account_comments",
        )
        self.assertEqual(
            result["answer"],
            "Here is the bounded recent comment evidence.",
        )

    @patch("app.main.generate")
    @patch("app.main.present_recent_comments")
    @patch("app.main.fetch_account_comments")
    def test_plain_comment_listing_stays_deterministic(
        self,
        fetch_comments,
        presenter,
        generate,
    ):
        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 1,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "body_excerpt": "Example comment.",
                }
            ],
        }

        fetch_comments.return_value = evidence
        presenter.return_value = "Deterministic comment list."

        result = answer_question(
            "Show comments by @futuremind"
        )

        generate.assert_not_called()
        presenter.assert_called_once_with(
            evidence,
            limit=5,
        )

        self.assertEqual(
            result["retrieval_type"],
            "account_comments",
        )


class CommentThemeSummaryCorrectionTests(unittest.TestCase):
    @patch("app.main.generate")
    @patch("app.main.fetch_account_comments")
    @patch("app.main.resolve_bare_hive_account")
    def test_invalid_first_summary_gets_one_corrective_retry(
        self,
        resolve_account,
        fetch_comments,
        generate,
    ):
        question = (
            "what are some things futuremind has been "
            "talking to people about on hive"
        )

        resolve_account.return_value = "futuremind"

        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 2,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "title": "RE: Health update",
                    "body_excerpt": "Discussion about recovery.",
                    "immediate_parent_author": "alice",
                    "relationship": "nested_reply_to_comment",
                    "url": "/health",
                },
                {
                    "title": "RE: Ask Hive",
                    "body_excerpt": "Thanks for supporting Ask Hive.",
                    "immediate_parent_author": "bob",
                    "relationship": "nested_reply_to_comment",
                    "url": "/askhive",
                },
            ],
        }

        fetch_comments.return_value = evidence

        generate.side_effect = [
            (
                "Based on recent interactions, @futuremind "
                "talks about health and Ask Hive."
            ),
            (
                "Based on a bounded sample of 2 recent comments "
                "retrieved from Hive's public API, @futuremind "
                "has recently discussed recovery and the Ask Hive "
                "project."
            ),
        ]

        result = answer_question(question)

        self.assertEqual(generate.call_count, 2)
        self.assertEqual(
            result["retrieval_type"],
            "account_comment_themes",
        )
        self.assertIn(
            "bounded sample of 2 recent comments",
            result["answer"],
        )

        retry_message = generate.call_args_list[1].args[0]

        self.assertIn(
            "CORRECTION REQUIRED",
            retry_message,
        )
        self.assertIn(
            "Based on a bounded sample of 2 recent comments",
            retry_message,
        )

    @patch("app.main.generate")
    @patch("app.main.present_recent_comments")
    @patch("app.main.fetch_account_comments")
    @patch("app.main.resolve_bare_hive_account")
    def test_two_invalid_summaries_fall_back_deterministically(
        self,
        resolve_account,
        fetch_comments,
        presenter,
        generate,
    ):
        question = (
            "What has futuremind been talking "
            "to people about on Hive?"
        )

        resolve_account.return_value = "futuremind"

        evidence = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 1,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "body_excerpt": "Example discussion.",
                }
            ],
        }

        fetch_comments.return_value = evidence
        generate.side_effect = [
            "@futuremind always talks about technology.",
            "@futuremind's main interests are technology.",
        ]
        presenter.return_value = (
            "Deterministic bounded comment list."
        )

        result = answer_question(question)

        self.assertEqual(generate.call_count, 2)
        presenter.assert_called_once_with(
            evidence,
            limit=5,
        )
        self.assertEqual(
            result["retrieval_type"],
            "account_comments",
        )
        self.assertEqual(
            result["answer"],
            "Deterministic bounded comment list.",
        )


class RecentConversationThemeIntentTests(unittest.TestCase):
    def test_exact_real_question_requests_comment_themes(self):
        from app.comment_theme_summary import (
            is_comment_theme_summary_request,
        )

        self.assertTrue(
            is_comment_theme_summary_request(
                "tell me some different things futuremind "
                "is talking about in comments with other "
                "hive users lately"
            )
        )

    def test_discussing_in_comments_requests_themes(self):
        from app.comment_theme_summary import (
            is_comment_theme_summary_request,
        )

        self.assertTrue(
            is_comment_theme_summary_request(
                "What topics is futuremind discussing in "
                "comments with other Hive users lately?"
            )
        )

    @patch("app.main.run_web_graph_sync")
    @patch("app.main.generate")
    @patch("app.main.fetch_account_comments")
    @patch("app.main.resolve_bare_hive_account")
    def test_exact_real_question_never_uses_web(
        self,
        resolve_account,
        fetch_comments,
        generate,
        web_graph,
    ):
        question = (
            "tell me some different things futuremind "
            "is talking about in comments with other "
            "hive users lately"
        )

        resolve_account.return_value = "futuremind"
        fetch_comments.return_value = {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "futuremind",
            "requested_comments": 20,
            "retrieved_comments": 1,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "body_excerpt": (
                        "Discussing the Ask Hive project."
                    ),
                    "title": "RE: Ask Hive",
                    "immediate_parent_author": "alice",
                    "relationship": "nested_reply_to_comment",
                    "url": "/askhive",
                }
            ],
        }
        generate.return_value = (
            "Based on a bounded sample of 1 recent comment "
            "retrieved from Hive's public API, @futuremind "
            "recently discussed the Ask Hive project."
        )

        result = answer_question(question)

        resolve_account.assert_called_once_with(question)
        fetch_comments.assert_called_once_with(
            "futuremind",
            limit=20,
        )
        web_graph.assert_not_called()

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["account"],
            "futuremind",
        )
        self.assertEqual(
            result["retrieval_type"],
            "account_comment_themes",
        )
