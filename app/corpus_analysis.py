import logging
import time

from app.hive import HiveError, _clean_post, _normalize_username, rpc_call


logger = logging.getLogger("uvicorn.error")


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
    limit = max(1, min(int(limit), 20))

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
    page_size = max(1, min(int(page_size), 20))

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


def _normalize_time_boundary(value, field_name):
    from datetime import datetime, timezone

    if value is None:
        return None

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()

        if not text:
            raise ValueError(f"{field_name} cannot be empty.")

        if text.endswith("Z"):
            text = text[:-1] + "+00:00"

        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be an ISO-8601 timestamp."
            ) from exc
    else:
        raise TypeError(
            f"{field_name} must be a datetime, ISO-8601 string, or None."
        )

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)

    return parsed


def _post_created_time(post):
    created = post.get("created")

    if not isinstance(created, str) or not created.strip():
        raise CorpusAnalysisError(
            "Hive returned a post without a valid created timestamp."
        )

    return _normalize_time_boundary(
        created,
        "post created timestamp",
    )


def fetch_account_posts_by_time(
    username,
    start_time=None,
    end_time=None,
    max_scan=33000,
    max_results=500,
    page_size=100,
    cursor_store=None,
    progress=None,
):
    username = _normalize_username(username)
    start_time = _normalize_time_boundary(
        start_time,
        "start_time",
    )
    end_time = _normalize_time_boundary(
        end_time,
        "end_time",
    )

    if start_time and end_time and start_time > end_time:
        raise ValueError(
            "start_time must be earlier than or equal to end_time."
        )

    max_scan = max(1, min(int(max_scan), 33000))
    max_results = max(1, min(int(max_results), 2000))
    page_size = max(1, min(int(page_size), 20))

    retrieval_started = time.monotonic()
    pages_requested = 0
    newest_scanned_date = None
    oldest_scanned_date = None

    posts = []
    seen = set()
    scanned = 0
    start_author = None
    start_permlink = None
    checkpoint_used = False
    checkpoint_date = None

    if cursor_store is not None and end_time is not None:
        checkpoint = cursor_store.find_checkpoint(
            account=username,
            target_end_time=end_time.isoformat(),
        )

        if checkpoint is not None:
            start_author = checkpoint.get("cursor_author")
            start_permlink = checkpoint.get("cursor_permlink")
            checkpoint_used = bool(
                start_author and start_permlink
            )

            if checkpoint_used:
                checkpoint_date = checkpoint.get(
                    "cursor_created"
                )

    start_boundary_crossed = start_time is None
    history_exhausted = False
    scan_limit_reached = False
    result_limit_reached = False

    while scanned < max_scan:
        request_limit = min(
            page_size,
            max_scan - scanned,
        )

        page = _get_post_page(
            username,
            request_limit,
            start_author=start_author,
            start_permlink=start_permlink,
        )
        pages_requested += 1

        if not page:
            history_exhausted = True
            break

        new_posts = []

        for post in page:
            key = (
                post.get("author"),
                post.get("permlink"),
            )

            if key in seen:
                continue

            seen.add(key)
            new_posts.append(post)

        if not new_posts:
            break

        crossed_start = False

        for post in new_posts:
            if scanned >= max_scan:
                scan_limit_reached = True
                break

            scanned += 1
            created = _post_created_time(post)
            created_text = post.get("created")

            if newest_scanned_date is None:
                newest_scanned_date = created_text

            oldest_scanned_date = created_text

            if end_time and created > end_time:
                continue

            if start_time and created < start_time:
                start_boundary_crossed = True
                crossed_start = True
                break

            if len(posts) < max_results:
                posts.append(_clean_post(post))
            else:
                result_limit_reached = True

        last_post = page[-1]
        next_author = last_post.get("author")
        next_permlink = last_post.get("permlink")
        next_created = last_post.get("created")

        if (
            cursor_store is not None
            and next_author
            and next_permlink
            and next_created
        ):
            cursor_store.save_checkpoint(
                account=username,
                cursor_author=next_author,
                cursor_permlink=next_permlink,
                cursor_created=next_created,
            )

        if progress:
            progress(
                "retrieving",
                scanned,
                max_scan,
            )

        if crossed_start:
            break

        if not next_author or not next_permlink:
            history_exhausted = True
            break

        if (
            next_author == start_author
            and next_permlink == start_permlink
        ):
            break

        start_author = next_author
        start_permlink = next_permlink

        if len(page) < request_limit:
            history_exhausted = True
            break

    coverage_complete = (
        start_boundary_crossed
        or history_exhausted
    )

    if scanned >= max_scan and not coverage_complete:
        scan_limit_reached = True

    elapsed_seconds = round(
        time.monotonic() - retrieval_started,
        3,
    )

    logger.info(
        "[HISTORICAL RETRIEVAL] "
        "account=%s checkpoint=%s checkpoint_date=%s "
        "pages=%d scanned=%d matched=%d "
        "newest_scanned=%s oldest_scanned=%s "
        "coverage=%s history_exhausted=%s "
        "scan_limit=%s result_limit=%s elapsed=%.3fs",
        username,
        checkpoint_used,
        checkpoint_date,
        pages_requested,
        scanned,
        len(posts),
        newest_scanned_date,
        oldest_scanned_date,
        coverage_complete,
        history_exhausted,
        scan_limit_reached,
        result_limit_reached,
        elapsed_seconds,
    )

    return {
        "source": "Hive blockchain public API",
        "account": username,
        "requested_start_time": (
            start_time.isoformat()
            if start_time
            else None
        ),
        "requested_end_time": (
            end_time.isoformat()
            if end_time
            else None
        ),
        "posts_scanned": scanned,
        "retrieved_posts": len(posts),
        "pages_requested": pages_requested,
        "newest_scanned_date": newest_scanned_date,
        "oldest_scanned_date": oldest_scanned_date,
        "elapsed_seconds": elapsed_seconds,
        "start_boundary_crossed": start_boundary_crossed,
        "history_exhausted": history_exhausted,
        "coverage_complete": coverage_complete,
        "reached_start_boundary": coverage_complete,
        "scan_limit_reached": scan_limit_reached,
        "result_limit_reached": result_limit_reached,
        "newest_post_date": (
            posts[0].get("created")
            if posts
            else None
        ),
        "oldest_post_date": (
            posts[-1].get("created")
            if posts
            else None
        ),
        "posts": posts,
    }
