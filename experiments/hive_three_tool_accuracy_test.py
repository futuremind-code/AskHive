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
from app.protocol_knowledge import (
    ProtocolTopicNotFound,
    get_hive_protocol_knowledge,
)


OLLAMA_HOST = "http://192.168.1.213:11434"
MODEL = "qwen3:8b"

QUESTION = (
    "Explain Hive witnesses, witness voting, "
    "block production, and governance."
)


def get_hive_account(username: str) -> str:
    """Get current public Hive blockchain information for a specific account.

    Use this for questions about a named Hive account.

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

    Use this for current witnesses, current block producer,
    current witness counts, and the live witness schedule.

    Returns:
        Compact JSON containing live witness-related chain state.
    """
    return json.dumps(
        get_hive_witness_state(),
        separators=(",", ":"),
    )


def get_hive_protocol_facts(topic: str) -> str:
    """Get source-attributed official Hive protocol evidence.

    Use this for explaining Hive protocol concepts such as witnesses,
    witness voting, block production, governance, and DPoS.

    Args:
        topic: Hive protocol topic to retrieve.

    Returns:
        Curated JSON containing supported claims, sources, and limitations.
    """
    return json.dumps(
        get_hive_protocol_knowledge(topic),
        separators=(",", ":"),
    )


TOOLS = {
    "get_hive_account": get_hive_account,
    "get_current_hive_witness_state": get_current_hive_witness_state,
    "get_hive_protocol_facts": get_hive_protocol_facts,
}


SYSTEM = """
You are Ask Hive's experimental evidence-grounded answer engine.

Use the available tools whenever the user's Hive question depends on
blockchain state or protocol facts.

Tool roles:
- get_hive_account: facts about a specific Hive account.
- get_current_hive_witness_state: current live witness/block-producer state.
- get_hive_protocol_facts: protocol explanations about witnesses, witness
  voting, block production, governance, and Delegated Proof of Stake.

Grounding rules:
- For protocol explanations, consult get_hive_protocol_facts before answering.
- You may also consult get_current_hive_witness_state when live witness
  information improves the answer.
- Do not invent facts beyond tool evidence.
- Do not claim witnesses are selected randomly unless evidence says so.
- Do not claim witnesses must produce six consecutive blocks unless evidence
  says so.
- Do not claim witness votes add or subtract fixed amounts of Hive Power
  unless evidence says so.
- Do not claim negative witness votes exist unless evidence says so.
- Clearly distinguish documented protocol facts from current live state.
- If evidence does not establish a requested mechanic, say so.
""".strip()


def execute(call):
    name = call.function.name
    arguments = call.function.arguments or {}

    function = TOOLS.get(name)

    if function is None:
        return json.dumps({
            "error": "unknown_tool",
            "tool": name,
        })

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
    except ProtocolTopicNotFound as exc:
        return json.dumps({
            "error": "protocol_topic_not_found",
            "detail": str(exc),
        })
    except (HiveError, ValueError) as exc:
        return json.dumps({
            "error": "retrieval_error",
            "detail": str(exc),
        })


def main():
    client = Client(host=OLLAMA_HOST)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
    ]

    print("=" * 78)
    print("QUESTION")
    print("=" * 78)
    print(QUESTION)
    print()

    used_tools = []

    for round_number in range(1, 4):
        print(f"=== MODEL ROUND {round_number} ===")

        response = client.chat(
            model=MODEL,
            messages=messages,
            tools=[
                get_hive_account,
                get_current_hive_witness_state,
                get_hive_protocol_facts,
            ],
            stream=False,
            options={
                "num_ctx": 4096,
                "temperature": 0,
            },
        )

        messages.append(response.message)
        calls = response.message.tool_calls or []

        if not calls:
            answer = response.message.content or ""

            print("No additional tool calls.")
            print()
            print("=" * 78)
            print("FINAL ANSWER")
            print("=" * 78)
            print(answer)
            print()
            print("TOOLS USED:", ", ".join(used_tools) or "none")

            if "get_hive_protocol_facts" not in used_tools:
                print(
                    "FAIL: protocol question was answered without "
                    "protocol evidence."
                )
                return 1

            banned_claims = [
                "100 hp",
                "-100 hp",
                "selected randomly",
                "six blocks in a row",
                "6 blocks in a row",
                "negative witness votes",
            ]

            lowered = answer.lower()

            found = [
                claim
                for claim in banned_claims
                if claim in lowered
            ]

            if found:
                print(
                    "FAIL: answer contained known unsupported claim(s): "
                    + ", ".join(found)
                )
                return 1

            print(
                "PASS: protocol evidence was used and known "
                "unsupported claims were absent."
            )
            return 0

        print(f"Tool calls: {len(calls)}")

        for call in calls:
            name = call.function.name
            arguments = call.function.arguments or {}

            print(f"TOOL: {name}")
            print(
                "ARGS:",
                json.dumps(arguments, sort_keys=True),
            )

            result = execute(call)

            print(f"RESULT CHARS: {len(result)}")

            used_tools.append(name)

            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": result,
            })

        print()

    print("FAIL: model exceeded the experiment's three-round limit.")
    print("TOOLS USED:", ", ".join(used_tools) or "none")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
