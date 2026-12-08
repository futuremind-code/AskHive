from app.hive import (
    HiveError,
    _clean_post_body,
    _normalize_username,
    rpc_call,
)


DEFAULT_COMMENT_LIMIT = 20
MAX_COMMENT_LIMIT = 100


def _comment_relationship(comment):
    """Classify a Hive comment from deterministic depth evidence."""

    depth = comment.get("depth")

    if depth == 1:
        return "direct_reply_to_root_content"

    if isinstance(depth, int) and depth > 1:
        return "nested_reply_to_comment"

    return "unknown"


def clean_comment(comment):
    """Normalize a Hive comment while preserving its relationships."""

    return {
        "author": comment.get("author"),
        "permlink": comment.get("permlink"),
        "title": comment.get("title"),
        "created": comment.get("created"),
        "community": comment.get("community_title"),
        "body_excerpt": _clean_post_body(
            comment.get("body") or ""
        ),
        "parent_author": comment.get("parent_author"),
        "parent_permlink": comment.get("parent_permlink"),
        "immediate_parent_author": comment.get("parent_author"),
        "immediate_parent_permlink": comment.get("parent_permlink"),
        "depth": comment.get("depth"),
        "relationship": _comment_relationship(comment),
        "children": comment.get("children"),
        "url": comment.get("url"),
    }


def fetch_account_comments(
    username,
    limit=DEFAULT_COMMENT_LIMIT,
):
    """Retrieve comments authored by a Hive account."""

    username = _normalize_username(username)
    limit = max(1, min(int(limit), MAX_COMMENT_LIMIT))

    result = rpc_call(
        "bridge.get_account_posts",
        {
            "sort": "comments",
            "account": username,
            "limit": limit,
        },
    )

    if not isinstance(result, list):
        raise HiveError(
            "Hive returned an unexpected comments response."
        )

    comments = [
        clean_comment(comment)
        for comment in result[:limit]
    ]

    return {
        "source": "Hive blockchain public API",
        "retrieval_type": "account_comments",
        "account": username,
        "requested_comments": limit,
        "retrieved_comments": len(comments),
        "scope": "bounded_recent_sample",
        "result_scope": (
            "A bounded set of recent comments authored by the "
            "requested account. This is not evidence of the "
            "account's complete comment history."
        ),
        "relationship_semantics": {
            "parent_author": (
                "The author of the immediate parent content. "
                "For nested replies, this is not necessarily "
                "the author of the root post."
            ),
            "parent_permlink": (
                "The permlink of the immediate parent content."
            ),
            "depth": (
                "Depth 1 is a direct reply to root content. "
                "Depth greater than 1 is a nested reply within "
                "the discussion thread."
            ),
        },
        "comments": comments,
    }
