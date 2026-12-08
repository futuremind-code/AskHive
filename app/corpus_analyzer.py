import json
import os
import urllib.error
import urllib.request

from app.corpus_analysis import (
    build_corpus_batches,
    fetch_account_post_corpus,
    fetch_account_posts_by_time,
)
from app.timeframe import parse_timeframe


DEFAULT_OLLAMA_URL = "http://192.168.1.213:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:8b"
DEFAULT_TIMEOUT = 180
MAX_BATCH_SUMMARY_CHARS = 1000


class CorpusAnalyzerError(RuntimeError):
    pass


def _ollama_chat(
    system_prompt,
    user_prompt,
    num_predict,
    timeout=DEFAULT_TIMEOUT,
):
    base_url = os.environ.get(
        "ASKHIVE_OLLAMA_URL",
        DEFAULT_OLLAMA_URL,
    ).rstrip("/")

    model = os.environ.get(
        "ASKHIVE_OLLAMA_MODEL",
        DEFAULT_OLLAMA_MODEL,
    )

    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "options": {
            "num_ctx": 4096,
            "num_predict": num_predict,
            "temperature": 0.2,
        },
    }

    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise CorpusAnalyzerError(
            f"Ollama returned HTTP {exc.code}."
        ) from exc
    except urllib.error.URLError as exc:
        raise CorpusAnalyzerError(
            "Corpus analysis could not reach Ollama."
        ) from exc
    except TimeoutError as exc:
        raise CorpusAnalyzerError(
            "Corpus analysis timed out while waiting for Ollama."
        ) from exc

    try:
        data = json.loads(raw)
        content = data["message"]["content"].strip()
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise CorpusAnalyzerError(
            "Ollama returned an invalid corpus-analysis response."
        ) from exc

    if not content:
        raise CorpusAnalyzerError(
            "Ollama returned an empty corpus-analysis response."
        )

    return content


BATCH_SYSTEM_PROMPT = """
You analyze a bounded batch of authored Hive posts.

Use only the supplied post evidence. Do not identify medical or mental
health conditions. Do not claim to know the author's private thoughts,
identity, motives, or offline behavior.

Describe only patterns visible in the writing: recurring subjects,
communication style, expressed values, project habits, emotional tone,
and changes across the supplied dates.

Return concise notes under these exact headings:
TOPICS:
STYLE:
VALUES_AND_PRIORITIES:
BEHAVIORAL_PATTERNS_IN_WRITING:
CAUTIONS:

Keep the entire response under 170 words. Separate strong repeated
patterns from weak impressions. Do not include an introduction.
""".strip()


CONTENT_BATCH_SYSTEM_PROMPT = """
You summarize a bounded batch of authored Hive posts.

Use only the supplied post evidence. Focus on what the posts are about,
what projects, activities, events, or subjects they discuss, and useful
concrete details supported by the supplied text.

Do not analyze personality, private motives, psychological traits,
writing style, or values unless the user explicitly asked for them.
Do not add facts that are not supported by the supplied posts.

Return concise notes under these exact headings:
MAIN_TOPICS:
POST_DETAILS:
DATES_AND_CHANGES:

Keep the entire response under 170 words. Do not include an introduction.
""".strip()


CONTENT_SYNTHESIS_SYSTEM_PROMPT = """
You answer questions about what an author posted on Hive during a
specific retrieved timeframe.

Use only the supplied evidence summaries. Answer the user's actual
question directly and naturally.

For ordinary questions such as "What did they post about?", focus on:
- the main subjects discussed;
- notable posts or activities;
- how many posts were retrieved;
- the actual covered dates.

Do not turn a simple content question into personality, writing-style,
values, or behavioral analysis. Do not speculate about private motives.
If the retrieved posts cover only part of the requested period because
there were no posts during the rest of it, state that naturally when
useful.

Be friendly, specific, and concise.
""".strip()


SYNTHESIS_SYSTEM_PROMPT = """
You synthesize evidence summaries produced from separate batches of an
author's Hive posts.

The summaries collectively represent the stated number of retrieved
posts. Use only those summaries. Do not diagnose the author, claim
access to private thoughts, or present a subjective impression as a
certain personality fact.

Frame the result as an analysis of the public writing. Distinguish:
- strong recurring patterns across several batches;
- narrower patterns present in only some batches;
- important limitations of inference from public posts.

Answer the user's actual question directly. Mention the number of posts
retrieved and the covered date range exactly as supplied. Be readable,
specific, balanced, and concise.
""".strip()


def _batch_prompt(account, question, batch, total_posts):
    evidence = {
        "account": account,
        "user_question": question,
        "total_retrieved_posts": total_posts,
        "batch_number": batch["batch_number"],
        "post_range": [
            batch["post_start"],
            batch["post_end"],
        ],
        "posts": batch["posts"],
    }

    return (
        "Analyze this evidence batch.\n\n"
        + json.dumps(
            evidence,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def analyze_batches(
    batched_corpus,
    question,
    progress=None,
    mode="analysis",
):
    if mode not in ("analysis", "content"):
        raise ValueError("Unsupported corpus analysis mode.")

    system_prompt = (
        CONTENT_BATCH_SYSTEM_PROMPT
        if mode == "content"
        else BATCH_SYSTEM_PROMPT
    )

    account = batched_corpus["account"]
    total_posts = batched_corpus["retrieved_posts"]
    batches = batched_corpus["batches"]
    summaries = []

    for index, batch in enumerate(batches, start=1):
        if progress:
            progress(
                "analyzing",
                index,
                len(batches),
            )

        summary = _ollama_chat(
            system_prompt,
            _batch_prompt(
                account,
                question,
                batch,
                total_posts,
            ),
            num_predict=300,
        )

        summaries.append({
            "batch_number": batch["batch_number"],
            "post_start": batch["post_start"],
            "post_end": batch["post_end"],
            "summary": summary[:MAX_BATCH_SUMMARY_CHARS],
        })

    return summaries


def synthesize_analysis(
    account,
    question,
    retrieved_posts,
    newest_post,
    oldest_post,
    batch_summaries,
    progress=None,
    mode="analysis",
):
    if mode not in ("analysis", "content"):
        raise ValueError("Unsupported corpus analysis mode.")

    system_prompt = (
        CONTENT_SYNTHESIS_SYSTEM_PROMPT
        if mode == "content"
        else SYNTHESIS_SYSTEM_PROMPT
    )

    if progress:
        progress("synthesizing", 1, 1)

    evidence = {
        "account": account,
        "user_question": question,
        "retrieved_posts": retrieved_posts,
        "date_range": {
            "newest": newest_post.get("created"),
            "oldest": oldest_post.get("created"),
        },
        "batch_summaries": batch_summaries,
    }

    instruction = (
        "Answer the historical content question from this evidence.\n\n"
        if mode == "content"
        else "Synthesize the corpus analysis from this evidence.\n\n"
    )

    user_prompt = (
        instruction
        + json.dumps(
            evidence,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )

    return _ollama_chat(
        system_prompt,
        user_prompt,
        num_predict=700,
    )


def analyze_corpus(
    corpus,
    question,
    batch_size=20,
    progress=None,
    mode="analysis",
):
    posts = corpus.get("posts", [])

    if not posts:
        raise CorpusAnalyzerError(
            f"No authored posts were retrieved for @{corpus['account']}."
        )

    batched = build_corpus_batches(
        corpus,
        batch_size=batch_size,
    )

    summaries = analyze_batches(
        batched,
        question,
        progress=progress,
        mode=mode,
    )

    answer = synthesize_analysis(
        account=corpus["account"],
        question=question,
        retrieved_posts=corpus["retrieved_posts"],
        newest_post=posts[0],
        oldest_post=posts[-1],
        batch_summaries=summaries,
        progress=progress,
        mode=mode,
    )

    result = {
        "source": corpus["source"],
        "account": corpus["account"],
        "retrieved_posts": corpus["retrieved_posts"],
        "batch_count": batched["batch_count"],
        "newest_post_date": posts[0].get("created"),
        "oldest_post_date": posts[-1].get("created"),
        "batch_summaries": summaries,
        "answer": answer,
    }

    for field in (
        "requested_posts",
        "requested_start_time",
        "requested_end_time",
        "posts_scanned",
        "start_boundary_crossed",
        "history_exhausted",
        "coverage_complete",
        "reached_start_boundary",
        "scan_limit_reached",
        "result_limit_reached",
    ):
        if field in corpus:
            result[field] = corpus[field]

    return result


def analyze_account_corpus(
    username,
    question,
    limit=200,
    batch_size=20,
    progress=None,
):
    if progress:
        progress("retrieving", 0, limit)

    corpus = fetch_account_post_corpus(
        username,
        limit=limit,
    )

    if progress:
        progress(
            "retrieving",
            corpus["retrieved_posts"],
            limit,
        )

    return analyze_corpus(
        corpus,
        question,
        batch_size=batch_size,
        progress=progress,
    )


def analyze_account_timeframe(
    username,
    question,
    batch_size=20,
    max_scan=33000,
    max_results=500,
    reference_time=None,
    progress=None,
    mode="analysis",
    cursor_store=None,
):
    timeframe = parse_timeframe(
        question,
        reference_time=reference_time,
    )

    if timeframe is None:
        raise ValueError(
            "The question does not contain a supported timeframe."
        )

    if progress:
        progress("retrieving", 0, max_scan)

    corpus = fetch_account_posts_by_time(
        username,
        start_time=timeframe["start_time"],
        end_time=timeframe["end_time"],
        max_scan=max_scan,
        max_results=max_results,
        cursor_store=cursor_store,
        progress=progress,
    )

    if progress:
        progress(
            "retrieving",
            corpus["posts_scanned"],
            max_scan,
        )

    if not corpus["coverage_complete"]:
        raise CorpusAnalyzerError(
            "Ask Hive could not completely cover the requested "
            "timeframe within the retrieval safety limits."
        )

    result = analyze_corpus(
        corpus,
        question,
        batch_size=batch_size,
        progress=progress,
        mode=mode,
    )

    result["timeframe_kind"] = timeframe["kind"]
    result["timeframe_text"] = timeframe["matched_text"]

    return result
