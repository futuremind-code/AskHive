from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request


TAVILY_SEARCH_URL = "https://api.tavily.com/search"
DEFAULT_TIMEOUT = 15
MAX_RESULTS = 10
MAX_CONTENT_CHARS = 1200

NEWS_QUERY_PATTERN = re.compile(
    r"\b(?:news|latest|recent|today|breaking)\b",
    re.IGNORECASE,
)


class WebSearchError(RuntimeError):
    pass


def _clean_text(value):
    if not isinstance(value, str):
        return ""

    return value.strip()


def search_web(
    query,
    *,
    max_results=5,
    timeout=DEFAULT_TIMEOUT,
):
    if not isinstance(query, str):
        raise TypeError("Web search query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Web search query cannot be empty.")

    api_key = os.environ.get("TAVILY_API_KEY", "").strip()

    if not api_key:
        raise WebSearchError(
            "Tavily web search is not configured."
        )

    max_results = max(
        1,
        min(int(max_results), MAX_RESULTS),
    )

    is_news_query = bool(
        NEWS_QUERY_PATTERN.search(query)
    )

    payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "topic": "news" if is_news_query else "general",
        "include_published_date": is_news_query,
        "include_answer": False,
        "include_raw_content": False,
    }

    request = urllib.request.Request(
        TAVILY_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            raw = response.read()
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
    ) as exc:
        raise WebSearchError(
            "Tavily web search request failed."
        ) from exc

    try:
        result = json.loads(raw.decode("utf-8"))
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        raise WebSearchError(
            "Tavily returned an invalid response."
        ) from exc

    if not isinstance(result, dict):
        raise WebSearchError(
            "Tavily returned an unexpected response."
        )

    raw_results = result.get("results")

    if not isinstance(raw_results, list):
        raise WebSearchError(
            "Tavily returned an unexpected response."
        )

    normalized = []

    for item in raw_results[:max_results]:
        if not isinstance(item, dict):
            continue

        title = _clean_text(item.get("title"))
        url = _clean_text(item.get("url"))
        content = _clean_text(item.get("content"))

        if not title or not url:
            continue

        normalized_result = {
            "title": title,
            "url": url,
            "content": content[:MAX_CONTENT_CHARS],
        }

        score = item.get("score")

        if (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
        ):
            normalized_result["score"] = float(score)

        published_date = _clean_text(
            item.get("published_date")
        )

        if published_date:
            normalized_result["published_date"] = (
                published_date
            )

        normalized.append(normalized_result)

    return {
        "source": "Tavily web search",
        "retrieval_type": "web_search",
        "query": query,
        "results": normalized,
    }


TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"
MAX_EXTRACT_URLS = 3
MAX_EXTRACT_CONTENT_CHARS = 4000


def extract_web(
    urls,
    *,
    query,
    timeout=DEFAULT_TIMEOUT,
):
    if not isinstance(urls, (list, tuple)):
        raise TypeError("Web extract URLs must be a list or tuple.")

    cleaned_urls = []

    for url in urls:
        if not isinstance(url, str):
            raise TypeError("Web extract URLs must be strings.")

        url = url.strip()

        if url:
            cleaned_urls.append(url)

    if not cleaned_urls:
        raise ValueError(
            "Web extract requires at least one URL."
        )

    if not isinstance(query, str):
        raise TypeError("Web extract query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError(
            "Web extract query cannot be empty."
        )

    api_key = os.environ.get(
        "TAVILY_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise WebSearchError(
            "Tavily web search is not configured."
        )

    selected_urls = cleaned_urls[:MAX_EXTRACT_URLS]

    payload = {
        "urls": selected_urls,
        "query": query,
        "chunks_per_source": 3,
        "extract_depth": "basic",
        "include_images": False,
        "include_published_date": True,
        "format": "text",
    }

    request = urllib.request.Request(
        TAVILY_EXTRACT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            raw = response.read()
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
    ) as exc:
        raise WebSearchError(
            "Tavily web extract request failed."
        ) from exc

    try:
        result = json.loads(raw.decode("utf-8"))
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        raise WebSearchError(
            "Tavily returned an invalid extract response."
        ) from exc

    if not isinstance(result, dict):
        raise WebSearchError(
            "Tavily returned an unexpected response."
        )

    raw_results = result.get("results")
    raw_failed_results = result.get("failed_results")

    if (
        not isinstance(raw_results, list)
        or not isinstance(raw_failed_results, list)
    ):
        raise WebSearchError(
            "Tavily returned an unexpected response."
        )

    normalized = []

    for item in raw_results:
        if not isinstance(item, dict):
            continue

        url = _clean_text(item.get("url"))
        content = _clean_text(item.get("raw_content"))

        if not url or not content:
            continue

        normalized_result = {
            "url": url,
            "content": (
                content[:MAX_EXTRACT_CONTENT_CHARS]
            ),
        }

        published_date = _clean_text(
            item.get("published_date")
        )

        if published_date:
            normalized_result["published_date"] = (
                published_date
            )

        normalized.append(normalized_result)

    failed_results = []

    for item in raw_failed_results:
        if not isinstance(item, dict):
            continue

        url = _clean_text(item.get("url"))
        error = _clean_text(item.get("error"))

        if not url:
            continue

        failed_results.append({
            "url": url,
            "error": error,
        })

    if not normalized:
        raise WebSearchError(
            "Tavily web extract returned no usable content."
        )

    return {
        "source": "Tavily web extract",
        "retrieval_type": "web_extract",
        "query": query,
        "results": normalized,
        "failed_results": failed_results,
    }
