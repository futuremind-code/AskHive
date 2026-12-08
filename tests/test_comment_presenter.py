import unittest

from app.comment_presenter import present_recent_comments


class CommentPresenterTests(unittest.TestCase):
    def evidence(self):
        return {
            "source": "Hive blockchain public API",
            "retrieval_type": "account_comments",
            "account": "alice",
            "requested_comments": 20,
            "retrieved_comments": 3,
            "scope": "bounded_recent_sample",
            "comments": [
                {
                    "author": "alice",
                    "title": "RE: Root",
                    "created": "2026-12-08T05:39:48",
                    "body_excerpt": "Newest direct reply.",
                    "immediate_parent_author": "bob",
                    "relationship": (
                        "direct_reply_to_root_content"
                    ),
                    "url": "/test/direct",
                },
                {
                    "author": "alice",
                    "title": "RE: Thread",
                    "created": "2026-12-08T05:27:39",
                    "body_excerpt": "Nested discussion reply.",
                    "immediate_parent_author": "carol",
                    "relationship": (
                        "nested_reply_to_comment"
                    ),
                    "url": "/test/nested",
                },
                {
                    "author": "alice",
                    "title": "RE: Older",
                    "created": "2026-09-14T15:36:48",
                    "body_excerpt": "Older comment.",
                    "immediate_parent_author": "dave",
                    "relationship": (
                        "nested_reply_to_comment"
                    ),
                    "url": "/test/older",
                },
            ],
        }

    def test_uses_bounded_opening_wording(self):
        answer = present_recent_comments(self.evidence())

        self.assertIn(
            "some of the recent comments retrieved for @alice",
            answer,
        )
        self.assertIn("Hive's public API", answer)
        self.assertNotIn(
            "here are the recent comments made by",
            answer.lower(),
        )

    def test_preserves_existing_comment_order(self):
        answer = present_recent_comments(self.evidence())

        newest = answer.index("Newest direct reply.")
        nested = answer.index("Nested discussion reply.")
        older = answer.index("Older comment.")

        self.assertLess(newest, nested)
        self.assertLess(nested, older)

    def test_direct_reply_does_not_claim_parent_post(self):
        answer = present_recent_comments(self.evidence())

        self.assertIn(
            "Direct reply to root content "
            "(immediate parent: @bob)",
            answer,
        )
        self.assertNotIn("bob's post", answer.lower())

    def test_nested_reply_names_immediate_parent(self):
        answer = present_recent_comments(self.evidence())

        self.assertIn(
            "Reply to @carol within a discussion thread",
            answer,
        )
        self.assertNotIn("carol's post", answer.lower())

    def test_presenter_limits_output_to_first_five(self):
        evidence = self.evidence()
        evidence["comments"] = [
            {
                "author": "alice",
                "created": f"2026-12-0{i}T00:00:00",
                "body_excerpt": f"Comment number {i}",
                "immediate_parent_author": "bob",
                "relationship": (
                    "direct_reply_to_root_content"
                ),
                "url": f"/test/{i}",
            }
            for i in range(1, 8)
        ]

        answer = present_recent_comments(
            evidence,
            limit=5,
        )

        for i in range(1, 6):
            self.assertIn(
                f"Comment number {i}",
                answer,
            )

        self.assertNotIn("Comment number 6", answer)
        self.assertNotIn("Comment number 7", answer)

    def test_empty_comment_packet_is_bounded_and_safe(self):
        evidence = self.evidence()
        evidence["comments"] = []
        evidence["retrieved_comments"] = 0

        answer = present_recent_comments(evidence)

        self.assertIn(
            "some of the recent comments retrieved for @alice",
            answer,
        )
        self.assertIn(
            "No comments were included in the bounded evidence",
            answer,
        )


if __name__ == "__main__":
    unittest.main()
