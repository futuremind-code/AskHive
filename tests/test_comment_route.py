import unittest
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
