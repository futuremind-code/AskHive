#!/usr/bin/env python3

from __future__ import annotations

import json

from ollama import Client

from app.hive import (
    HiveAccountNotFound,
    HiveError,
    HiveUnavailable,
    build_account_evidence,
    get_hive_witness_state,
)


OLLAMA_HOST = "http://192.168.1.213:11434"
MODEL = "qwen3:8b"


def get_hive_account(username: str) -> str:
    """Get current public Hive blockchain information for a specific account.

    Use this for questions about a named Hive account, its profile,
    balances, activity, or recent posts.

    Args:
        username: Hive account name, with or without the leading @.

    Returns:
        Compact JSON containing current account data and recent post metadata.
    """
    username = username.strip().lstrip("@").lower()

    evidence = build_account_evidence(username)

    compact = {
        "source": evidence["source"],
        "retrieval_type": "account_summary",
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


def get_current_hive_witness_state() -> str:
    """Get current live Hive witness and block-producer state.

    Use this for questions about current active witnesses, the current
    witness, the current witness schedule, or current witness counts.

    This tool provides live chain state. It does not by itself explain
    the protocol rules for witness voting, governance, or witness selection.

    Returns:
        Compact JSON containing current witness-related blockchain state.
    """
    state = get_hive_witness_state()
    return json.dumps(state, separators=(",", ":"))


TOOLS = {
    "get_hive_account": get_hive_account,
    "get_current_hive_witness_state": get_current_hive_witness_state,
}


SYSTEM = """
You are testing Ask Hive's local Hive tool router.

Choose tools based on the user's information need.

Rules:
- For factual questions about a specific Hive account, use get_hive_account.
- For questions about current active witnesses, the current witness, current
  witness counts, or the live witness schedule, use
  get_current_hive_witness_state.
- Do not call a Hive tool for unrelated general or creative requests.
- Never invent data that a tool did not provide.
- Tool results are evidence, not permission to invent additional protocol rules.
- Do not convert VESTS to Hive Power unless evidence explicitly provides the
  conversion.
- Live witness-state evidence does not by itself explain witness voting,
  governance, election mechanics, or why the schedule has its current shape.
- If the user asks for protocol explanations that the available evidence
  cannot establish, clearly state that the available live-state tool cannot
  verify those protocol mechanics yet.
- Keep answers concise.
""".strip()


def execute_tool(call):
    name = call.function.name
    arguments = call.function.arguments or {}

    function = TOOLS.get(name)

    if function is None:
        raise RuntimeError(f"Unknown tool requested: {name}")

    try:
        return function(**arguments)
    except HiveAccountNotFound:
        return json.dumps({
            "error": "account_not_found",
            "username": arguments.get("username"),
        })
    except HiveUnavailable:
        return json.dumps({
            "error": "hive_unavailable",
        })
    except (HiveError, ValueError) as exc:
        return json.dumps({
            "error": "hive_error",
            "detail": str(exc),
        })


def run_case(client, prompt, expected_tool):
    print("=" * 78)
    print(f"PROMPT: {prompt}")
    print(f"EXPECTED TOOL: {expected_tool or 'none'}")
    print("=" * 78)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]

    response = client.chat(
        model=MODEL,
        messages=messages,
        tools=[
            get_hive_account,
            get_current_hive_witness_state,
        ],
        stream=False,
        options={
            "num_ctx": 4096,
            "temperature": 0,
        },
    )

    messages.append(response.message)
    calls = response.message.tool_calls or []

    if expected_tool is None:
        if calls:
            print("FAIL: unexpected tool call(s):")
            for call in calls:
                print(f"  {call.function.name}")
            return False

        print("SELECTED TOOL: none")
        print("ANSWER:")
        print(response.message.content or "(empty)")
        print("PASS: no tool selected.")
        return True

    if not calls:
        print("FAIL: expected a tool call but none was requested.")
        print("MODEL:")
        print(response.message.content or "(empty)")
        return False

    selected_names = [call.function.name for call in calls]

    print("SELECTED TOOL(S):", ", ".join(selected_names))

    if selected_names != [expected_tool]:
        print(
            "FAIL: expected exactly "
            f"{expected_tool}, got {selected_names}"
        )
        return False

    for call in calls:
        print(
            "ARGS:",
            json.dumps(
                call.function.arguments or {},
                sort_keys=True,
            ),
        )

        result = execute_tool(call)

        print(f"RESULT CHARS: {len(result)}")

        messages.append({
            "role": "tool",
            "tool_name": call.function.name,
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
    print("PASS: correct tool selected and completed.")
    return True


def main():
    client = Client(host=OLLAMA_HOST)

    cases = [
        (
            "Tell me about the Hive account @futuremind.",
            "get_hive_account",
        ),
        (
            "Who are the current active Hive witnesses?",
            "get_current_hive_witness_state",
        ),
        (
            "Who is producing Hive blocks right now?",
            "get_current_hive_witness_state",
        ),
        (
            "Write a short haiku about bees.",
            None,
        ),
        (
            "Explain Hive witnesses, witness voting, block production, "
            "and governance.",
            "get_current_hive_witness_state",
        ),
    ]

    passed = 0

    for prompt, expected_tool in cases:
        if run_case(client, prompt, expected_tool):
            passed += 1

        print()

    print("=" * 78)
    print(f"RESULT: {passed}/{len(cases)} routing cases passed")
    print("=" * 78)

    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
