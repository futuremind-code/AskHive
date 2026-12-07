#!/usr/bin/env python3

from __future__ import annotations

import json

from ollama import Client

from app.hive import (
    HiveAccountNotFound,
    HiveError,
    HiveUnavailable,
    build_account_evidence,
)


OLLAMA_HOST = "http://192.168.1.213:11434"
MODEL = "qwen3:8b"


def get_hive_account(username: str) -> str:
    """Get current public Hive blockchain information for an account.

    Args:
        username: Hive account name, with or without the leading @.

    Returns:
        Compact JSON containing current account data and recent post metadata.
    """
    username = username.strip().lstrip("@").lower()

    evidence = build_account_evidence(username)

    compact = {
        "source": evidence["source"],
        "retrieved_account": evidence["retrieved_account"],
        "account": evidence["account"],
        "recent_posts": [
            {
                "title": post.get("title"),
                "created": post.get("created"),
                "community": post.get("community"),
                "url": post.get("url"),
            }
            for post in evidence.get("recent_posts", [])
        ],
    }

    return json.dumps(compact, separators=(",", ":"))


TOOLS = {
    "get_hive_account": get_hive_account,
}


SYSTEM = """
You are testing Ask Hive's local tool-calling architecture.

Rules:
- Use get_hive_account when the user asks for current or account-specific
  information about a Hive account.
- Never invent account information.
- Treat tool results as authoritative evidence for retrieved account fields.
- Distinguish profile text from blockchain account fields.
- Do not call a Hive tool when the request does not require Hive information.
- Keep answers concise.
""".strip()


def run_case(client, prompt, expect_tool):
    print("=" * 72)
    print(f"PROMPT: {prompt}")
    print(f"EXPECT TOOL: {expect_tool}")
    print("=" * 72)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]

    response = client.chat(
        model=MODEL,
        messages=messages,
        tools=[get_hive_account],
        stream=False,
        options={
            "num_ctx": 4096,
            "temperature": 0,
        },
    )

    messages.append(response.message)
    calls = response.message.tool_calls or []

    if expect_tool and not calls:
        print("FAIL: expected a Hive tool call, but none was requested.")
        print("MODEL:", response.message.content or "(empty)")
        return False

    if not expect_tool and calls:
        print("FAIL: model called a Hive tool when none was needed.")
        for call in calls:
            print("UNEXPECTED TOOL:", call.function.name)
        return False

    if not calls:
        print("TOOL: none")
        print("ANSWER:")
        print(response.message.content or "(empty)")
        print("PASS: no unnecessary Hive tool call.")
        return True

    print(f"TOOL CALLS: {len(calls)}")

    for call in calls:
        name = call.function.name
        arguments = call.function.arguments or {}

        print(f"TOOL: {name}")
        print(f"ARGS: {json.dumps(arguments, sort_keys=True)}")

        function = TOOLS.get(name)

        if function is None:
            print(f"FAIL: unknown tool requested: {name}")
            return False

        try:
            result = function(**arguments)
        except HiveAccountNotFound:
            result = json.dumps({
                "error": "account_not_found",
                "username": arguments.get("username"),
            })
        except HiveUnavailable:
            result = json.dumps({
                "error": "hive_unavailable",
            })
        except (HiveError, ValueError) as exc:
            result = json.dumps({
                "error": "hive_error",
                "detail": str(exc),
            })

        print(f"RESULT CHARS: {len(result)}")

        messages.append({
            "role": "tool",
            "tool_name": name,
            "content": result,
        })

    final = client.chat(
        model=MODEL,
        messages=messages,
        stream=False,
        options={
            "num_ctx": 4096,
            "temperature": 0,
        },
    )

    print("ANSWER:")
    print(final.message.content or "(empty)")
    print("PASS: Hive tool was selected and completed.")
    return True


def main():
    client = Client(host=OLLAMA_HOST)

    cases = [
        (
            "Tell me about the Hive account @futuremind.",
            True,
        ),
        (
            "Write a short haiku about bees.",
            False,
        ),
    ]

    passed = 0

    for prompt, expect_tool in cases:
        if run_case(client, prompt, expect_tool):
            passed += 1

        print()

    print("=" * 72)
    print(f"RESULT: {passed}/{len(cases)} cases passed")
    print("=" * 72)

    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
