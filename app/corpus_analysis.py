from app.hive import HiveError, _clean_post, _normalize_username, rpc_call


DEFAULT_POST_LIMIT = 200
DEFAULT_PAGE_SIZE = 20
DEFAULT_BATCH_SIZE = 20
MAX_POST_LIMIT = 200
MAX_EXCERPT_CHARS = 420


class CorpusAnalysisError(HiveError):
    pass


def _get_post_page(
    username,
    limit,
    start_author=None,
    start_permlink=None,
):
    params = {
        "sort": "posts",
        "account": username,
        "limit": limit,
    }

    if start_author and start_permlink:
        params["start_author"] = start_author
        params["start_permlink"] = start_permlink

    result = rpc_call(
        "bridge.get_account_posts",
        params,
    )

    if not isinstance(result, list):
        raise CorpusAnalysisError(
            "Hive returned an unexpected corpus response."
        )

    return result


def fetch_account_post_corpus(
    username,
    limit=DEFAULT_POST_LIMIT,
    page_size=DEFAULT_PAGE_SIZE,
):
    username = _normalize_username(username)
    limit = max(1, min(int(limit), MAX_POST_LIMIT))
    page_size = max(1, min(int(page_size), 100))

    posts = []
    seen = set()
    start_author = None
    start_permlink = None

    while len(posts) < limit:
        request_limit = min(
            page_size,
            limit - len(posts),
        )

        page = _get_post_page(
            username,
            request_limit,
            start_author=start_author,
            start_permlink=start_permlink,
        )

        if not page:
            break

        added = 0

        for post in page:
            key = (
                post.get("author"),
                post.get("permlink"),
            )

            if key in seen:
                continue

            seen.add(key)
            posts.append(_clean_post(post))
            added += 1

            if len(posts) >= limit:
                break

        if added == 0:
            break

        last_post = page[-1]
        next_author = last_post.get("author")
        next_permlink = last_post.get("permlink")

        if not next_author or not next_permlink:
            break

        if (
            next_author == start_author
            and next_permlink == start_permlink
        ):
            break

        start_author = next_author
        start_permlink = next_permlink

        if len(page) < request_limit:
            break

    return {
        "source": "Hive blockchain public API",
        "account": username,
        "requested_posts": limit,
        "retrieved_posts": len(posts),
        "posts": posts,
    }


def _compact_post(post):
    excerpt = (post.get("body_excerpt") or "").strip()

    if len(excerpt) > MAX_EXCERPT_CHARS:
        excerpt = excerpt[:MAX_EXCERPT_CHARS].rstrip() + "..."

    return {
        "title": post.get("title"),
        "created": post.get("created"),
        "community": post.get("community"),
        "excerpt": excerpt,
        "url": post.get("url"),
    }


def build_corpus_batches(
    corpus,
    batch_size=DEFAULT_BATCH_SIZE,
):
    batch_size = max(1, min(int(batch_size), 25))
    posts = corpus.get("posts", [])
    batches = []

    for start in range(0, len(posts), batch_size):
        chunk = posts[start:start + batch_size]

        batches.append({
            "batch_number": len(batches) + 1,
            "post_start": start + 1,
            "post_end": start + len(chunk),
            "posts": [
                _compact_post(post)
                for post in chunk
            ],
        })

    return {
        "source": corpus.get("source"),
        "account": corpus.get("account"),
        "retrieved_posts": corpus.get("retrieved_posts", 0),
        "batch_size": batch_size,
        "batch_count": len(batches),
        "batches": batches,
    }
