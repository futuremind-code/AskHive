#!/usr/bin/env python3

from __future__ import annotations

import json
import sys

from ollama import Client


OLLAMA_HOST = "http://192.168.1.213:11434"
MODEL = "qwen3:8b"


def get_ask_hive_test_fact() -> str:
    """Return the private test fact for the Ask Hive tool-calling experiment."""
    return "The Ask Hive verification phrase is COBALT HONEYBEE 742."


TOOLS = {
    "get_ask_hive_test_fact": get_ask_hive_test_fact,
}


def main() -> int:
    client = Client(host=OLLAMA_HOST)

    messages = [
        {
            "role": "system",
            "content": (
                "You are testing tool calling. "
                "When asked for the Ask Hive verification phrase, "
                "you must call get_ask_hive_test_fact. "
                "Do not guess or invent the phrase."
            ),
        },
        {
            "role": "user",
            "content": (
                "Use the available tool and tell me the exact "
                "Ask Hive verification phrase."
            ),
        },
    ]

    print("=== FIRST MODEL CALL ===")

    response = client.chat(
        model=MODEL,
        messages=messages,
        tools=[get_ask_hive_test_fact],
        stream=False,
        options={
            "num_ctx": 4096,
            "temperature": 0,
        },
    )

    messages.append(response.message)

    tool_calls = response.message.tool_calls or []

    if not tool_calls:
        print("FAIL: qwen3:8b did not request a tool call.")
        print("Model content:")
        print(response.message.content or "(empty)")
        return 1

    print(f"Tool calls requested: {len(tool_calls)}")

    for call in tool_calls:
        name = call.function.name
        arguments = call.function.arguments or {}

        print(f"Tool: {name}")
        print(f"Arguments: {json.dumps(arguments, sort_keys=True)}")

        function = TOOLS.get(name)

        if function is None:
            print(f"FAIL: model requested unknown tool: {name}")
            return 1

        result = function(**arguments)

        print(f"Tool result: {result}")

        messages.append(
            {
                "role": "tool",
                "tool_name": name,
                "content": result,
            }
        )

    print()
    print("=== FINAL MODEL CALL ===")

    final_response = client.chat(
        model=MODEL,
        messages=messages,
        stream=False,
        options={
            "num_ctx": 4096,
            "temperature": 0,
        },
    )

    answer = final_response.message.content or ""

    print(answer)

    expected = "COBALT HONEYBEE 742"

    if expected not in answer:
        print()
        print("FAIL: final answer did not reproduce the tool-provided phrase.")
        return 1

    print()
    print("PASS: structured tool calling worked end-to-end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
