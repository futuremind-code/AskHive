import json
import re

from app.corpus_analysis import (
    fetch_account_post_corpus,
    fetch_account_posts_by_time,
)
from app.semantic_search import rank_posts_semantically
from app.hive import (
    HiveError,
    _clean_post,
    _normalize_username,
    rpc_call,
)


DEFAULT_PAGE_SIZE = 20
DEFAULT_MAX_SCAN = 200
DEFAULT_MAX_RESULTS = 5

STOP_WORDS = {
    "a",
    "about",
    "account",
    "an",
    "and",
    "are",
    "by",
    "do",
    "does",
    "for",
    "from",
    "has",
    "have",
    "he",
    "her",
    "his",
    "i",
    "in",
    "is",
    "it",
    "made",
    "me",
    "of",
    "on",
    "or",
    "post",
    "posts",
    "regarding",
    "say",
    "she",
    "tell",
    "that",
    "the",
    "their",
    "them",
    "they",
    "those",
    "to",
    "what",
    "with",
}

def _extract_topic(query):
    text = query.strip().lower()

    patterns = (
        r"\bregarding\s+([a-z0-9'-]+)",
        r"\babout\s+([a-z0-9'-]+)",
        r"\bon\s+([a-z0-9'-]+)",
    )

    for pattern in patterns:
        match = re.search(pattern, text)

        if not match:
            continue

        topic = match.group(1).strip()

        if (
            len(topic) >= 3
            and topic not in STOP_WORDS
        ):
            return topic

    return None
def _query_terms(query):
    topic = _extract_topic(query)

    if topic:
        return [topic]

    words = re.findall(
        r"[a-z0-9][a-z0-9'-]*",
        query.lower(),
    )

    terms = []

    for word in words:
        if len(word) < 3:
            continue

        if word in STOP_WORDS:
            continue

        if word not in terms:
            terms.append(word)

    return terms


def _post_tags(post):
    metadata = post.get("json_metadata")

    if isinstance(metadata, dict):
        data = metadata

    elif isinstance(metadata, str) and metadata:
        try:
            data = json.loads(metadata)
        except json.JSONDecodeError:
            data = {}

    else:
        data = {}

    tags = data.get("tags", [])

    if not isinstance(tags, list):
        return []

    return [
        str(tag).strip().lower()
        for tag in tags
        if str(tag).strip()
    ]


def _score_post(post, terms):
    title = str(post.get("title") or "").lower()
    body = str(post.get("body") or "").lower()
    permlink = str(post.get("permlink") or "").lower()
    tags = _post_tags(post)

    score = 0
    matched_terms = []

    for term in terms:
        term_score = 0

        if term in title:
            term_score += 12

        if term in tags:
            term_score += 9

        if term in permlink:
            term_score += 6

        body_count = body.count(term)

        if body_count:
            term_score += min(body_count, 5) * 2

        if term_score:
            matched_terms.append(term)
            score += term_score

    if terms and len(matched_terms) == len(terms):
        score += 10

    return score, matched_terms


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
        raise HiveError(
            "Hive returned an unexpected post-search response."
        )

    return result


def search_account_posts(
    username,
    query,
    max_scan=DEFAULT_MAX_SCAN,
    max_results=DEFAULT_MAX_RESULTS,
    page_size=DEFAULT_PAGE_SIZE,
):
    username = _normalize_username(username)
    terms = _query_terms(query)

    if not terms:
        raise ValueError(
            "The post-search query has no useful topic words."
        )

    max_scan = max(1, min(int(max_scan), 500))
    max_results = max(1, min(int(max_results), 10))
    page_size = max(1, min(int(page_size), 100))

    scanned = 0
    start_author = None
    start_permlink = None
    seen = set()
    matches = []

    while scanned < max_scan:
        remaining = max_scan - scanned
        request_limit = min(page_size, remaining)

        page = _get_post_page(
            username,
            request_limit,
            start_author=start_author,
            start_permlink=start_permlink,
        )

        if not page:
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

        for post in new_posts:
            scanned += 1

            score, matched_terms = _score_post(
                post,
                terms,
            )

            if score <= 0:
                continue

            cleaned = _clean_post(post)

            cleaned["search_score"] = score
            cleaned["matched_terms"] = matched_terms

            matches.append(cleaned)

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

    matches.sort(
        key=lambda post: (
            post["search_score"],
            post.get("created") or "",
        ),
        reverse=True,
    )

    return {
        "source": "Hive blockchain public API",
        "account": username,
        "query": query,
        "terms": terms,
        "posts_scanned": scanned,
        "matches_found": len(matches),
        "matches": matches[:max_results],
    }


def semantic_search_account_posts(
    username,
    query,
    candidate_limit=100,
    max_results=5,
    provider=None,
):
    username = _normalize_username(username)
    query = str(query).strip()

    if not query:
        raise ValueError(
            "Semantic post-search query cannot be empty."
        )

    candidate_limit = max(
        1,
        min(int(candidate_limit), 200),
    )
    max_results = max(
        1,
        min(int(max_results), 10),
    )

    corpus = fetch_account_post_corpus(
        username,
        limit=candidate_limit,
    )

    matches = rank_posts_semantically(
        query,
        corpus["posts"],
        max_results=max_results,
        provider=provider,
    )

    return {
        "source": corpus["source"],
        "account": username,
        "query": query,
        "retrieval_type": "account_semantic_post_search",
        "candidate_posts": corpus["retrieved_posts"],
        "matches_found": len(matches),
        "matches": matches,
    }


def semantic_search_account_timeframe(
    username,
    query,
    start_time,
    end_time,
    max_scan=33000,
    max_candidates=500,
    max_results=5,
    provider=None,
    cursor_store=None,
):
    username = _normalize_username(username)
    query = str(query).strip()

    if not query:
        raise ValueError(
            "Semantic timeframe query cannot be empty."
        )

    max_scan = max(
        1,
        min(int(max_scan), 33000),
    )
    max_candidates = max(
        1,
        min(int(max_candidates), 2000),
    )
    max_results = max(
        1,
        min(int(max_results), 10),
    )

    corpus = fetch_account_posts_by_time(
        username,
        start_time=start_time,
        end_time=end_time,
        max_scan=max_scan,
        max_results=max_candidates,
        cursor_store=cursor_store,
    )

    if not corpus["coverage_complete"]:
        raise HiveError(
            "Ask Hive could not completely cover the requested "
            "timeframe within the retrieval safety limits."
        )

    matches = rank_posts_semantically(
        query,
        corpus["posts"],
        max_results=max_results,
        provider=provider,
    )

    return {
        "source": corpus["source"],
        "account": username,
        "query": query,
        "retrieval_type": "account_timeframe_semantic_search",
        "requested_start_time": corpus["requested_start_time"],
        "requested_end_time": corpus["requested_end_time"],
        "posts_scanned": corpus["posts_scanned"],
        "candidate_posts": corpus["retrieved_posts"],
        "coverage_complete": corpus["coverage_complete"],
        "matches_found": len(matches),
        "matches": matches,
    }
