import unittest
from unittest.mock import patch

from app.comment_search import (
    clean_comment,
    fetch_account_comments,
)


class CommentRetrievalTests(unittest.TestCase):
    def sample_comment(self):
        return {
            "author": "alice",
            "permlink": "re-bob-example",
            "title": "RE: Example Post",
            "body": "This is Alice's comment.",
            "created": "2026-12-08T05:39:48",
            "parent_author": "bob",
            "parent_permlink": "example-post",
            "depth": 1,
            "children": 2,
            "community": "hive-123456",
            "community_title": "Example Community",
            "url": (
                "/hive-123456/@bob/example-post"
                "#@alice/re-bob-example"
            ),
        }

    def test_clean_comment_preserves_relationship_fields(self):
        result = clean_comment(self.sample_comment())

        self.assertEqual(result["author"], "alice")
        self.assertEqual(result["permlink"], "re-bob-example")
        self.assertEqual(result["parent_author"], "bob")
        self.assertEqual(result["parent_permlink"], "example-post")
        self.assertEqual(result["depth"], 1)

    def test_clean_comment_preserves_comment_content(self):
        result = clean_comment(self.sample_comment())

        self.assertEqual(result["title"], "RE: Example Post")
        self.assertEqual(
            result["body_excerpt"],
            "This is Alice's comment.",
        )
        self.assertEqual(
            result["created"],
            "2026-12-08T05:39:48",
        )
        self.assertEqual(
            result["community"],
            "Example Community",
        )
        self.assertEqual(result["children"], 2)

    def test_clean_comment_preserves_thread_url(self):
        result = clean_comment(self.sample_comment())

        self.assertEqual(
            result["url"],
            (
                "/hive-123456/@bob/example-post"
                "#@alice/re-bob-example"
            ),
        )

    @patch("app.comment_search.rpc_call")
    def test_fetch_account_comments_uses_comments_sort(self, rpc):
        rpc.return_value = [self.sample_comment()]

        result = fetch_account_comments("Alice", limit=5)

        rpc.assert_called_once_with(
            "bridge.get_account_posts",
            {
                "sort": "comments",
                "account": "alice",
                "limit": 5,
            },
        )

        self.assertEqual(result["account"], "alice")
        self.assertEqual(result["retrieved_comments"], 1)
        self.assertEqual(len(result["comments"]), 1)

    @patch("app.comment_search.rpc_call")
    def test_fetch_account_comments_returns_clean_comments(self, rpc):
        rpc.return_value = [self.sample_comment()]

        result = fetch_account_comments("alice", limit=5)
        comment = result["comments"][0]

        self.assertEqual(comment["author"], "alice")
        self.assertEqual(comment["parent_author"], "bob")
        self.assertEqual(
            comment["parent_permlink"],
            "example-post",
        )

    @patch("app.comment_search.rpc_call")
    def test_comment_retrieval_does_not_request_posts(self, rpc):
        rpc.return_value = []

        fetch_account_comments("alice", limit=5)

        params = rpc.call_args.args[1]

        self.assertEqual(params["sort"], "comments")
        self.assertNotEqual(params["sort"], "posts")

    def test_depth_one_is_direct_reply_to_root_content(self):
        comment = self.sample_comment()
        comment["depth"] = 1

        result = clean_comment(comment)

        self.assertEqual(
            result["relationship"],
            "direct_reply_to_root_content",
        )
        self.assertEqual(
            result["immediate_parent_author"],
            "bob",
        )
        self.assertEqual(
            result["immediate_parent_permlink"],
            "example-post",
        )

    def test_nested_depth_is_reply_to_comment(self):
        comment = self.sample_comment()
        comment["depth"] = 4

        result = clean_comment(comment)

        self.assertEqual(
            result["relationship"],
            "nested_reply_to_comment",
        )
        self.assertEqual(
            result["immediate_parent_author"],
            "bob",
        )

    def test_unknown_depth_does_not_guess_relationship(self):
        comment = self.sample_comment()
        comment["depth"] = None

        result = clean_comment(comment)

        self.assertEqual(
            result["relationship"],
            "unknown",
        )

    @patch("app.comment_search.rpc_call")
    def test_comment_evidence_declares_bounded_scope(self, rpc):
        rpc.return_value = [self.sample_comment()]

        result = fetch_account_comments("alice", limit=5)

        self.assertEqual(
            result["retrieval_type"],
            "account_comments",
        )
        self.assertEqual(
            result["scope"],
            "bounded_recent_sample",
        )
        self.assertIn(
            "bounded set",
            result["result_scope"],
        )
        self.assertIn(
            "not evidence",
            result["result_scope"],
        )

    @patch("app.comment_search.rpc_call")
    def test_comment_evidence_defines_parent_relationships(
        self,
        rpc,
    ):
        rpc.return_value = [self.sample_comment()]

        result = fetch_account_comments("alice", limit=5)
        semantics = result["relationship_semantics"]

        self.assertIn(
            "immediate parent",
            semantics["parent_author"],
        )
        self.assertIn(
            "not necessarily",
            semantics["parent_author"],
        )
        self.assertIn(
            "immediate parent",
            semantics["parent_permlink"],
        )

    @patch("app.comment_search.rpc_call")
    def test_comment_evidence_defines_depth_semantics(self, rpc):
        rpc.return_value = [self.sample_comment()]

        result = fetch_account_comments("alice", limit=5)
        depth_rule = result[
            "relationship_semantics"
        ]["depth"]

        self.assertIn("Depth 1", depth_rule)
        self.assertIn("root content", depth_rule)
        self.assertIn("greater than 1", depth_rule)
        self.assertIn("nested reply", depth_rule)


if __name__ == "__main__":
    unittest.main()
