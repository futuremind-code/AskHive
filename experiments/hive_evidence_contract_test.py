#!/usr/bin/env python3

from __future__ import annotations

import json
import re

from ollama import Client

from app.protocol_knowledge import (
    InvalidEvidenceSelection,
    get_hive_protocol_knowledge,
    render_evidence_statements,
)


OLLAMA_HOST = "http://192.168.1.213:11434"
MODEL = "qwen3:8b"

QUESTION = (
    "Explain Hive witnesses, witness voting, "
    "block production, and governance."
)


def get_hive_protocol_facts(topic: str) -> str:
    """Get the official Hive protocol evidence-ID contract.

    Args:
        topic: Hive protocol topic requiring factual evidence.

    Returns:
        JSON containing evidence IDs, canonical statements, sources,
        and explicitly unsupported details.
    """
    return json.dumps(
        get_hive_protocol_knowledge(topic),
        separators=(",", ":"),
    )


SYSTEM = """
You are an evidence selector, not a free-form protocol author.

For Hive protocol questions:
1. Call get_hive_protocol_facts.
2. Read the returned evidence contract.
3. Return only one JSON object with this exact shape:
   {"topic":"witnesses","evidence_ids":["P1"],"limitations":["U1"]}

Rules:
- evidence_ids may contain only P-IDs present in the contract.
- limitations may contain only U-IDs present in the contract.
- Select IDs relevant to the user's question.
- Do not write explanatory prose.
- Do not add factual claims.
- Do not rename or invent IDs.
""".strip()


def extract_json(text: str) -> dict:
    text = text.strip()

    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL,
    )

    if fenced:
        text = fenced.group(1).strip()

    value = json.loads(text)

    if not isinstance(value, dict):
        raise ValueError("Model selection must be a JSON object.")

    return value


def main():
    client = Client(host=OLLAMA_HOST)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
    ]

    first = client.chat(
        model=MODEL,
        messages=messages,
        tools=[get_hive_protocol_facts],
        stream=False,
        options={
            "num_ctx": 4096,
            "temperature": 0,
        },
    )

    messages.append(first.message)
    calls = first.message.tool_calls or []

    if len(calls) != 1:
        print(
            "FAIL: expected exactly one protocol tool call, "
            f"received {len(calls)}."
        )
        return 1

    call = calls[0]

    if call.function.name != "get_hive_protocol_facts":
        print(
            "FAIL: unexpected tool selected: "
            f"{call.function.name}"
        )
        return 1

    arguments = call.function.arguments or {}
    result = get_hive_protocol_facts(**arguments)

    messages.append({
        "role": "tool",
        "tool_name": call.function.name,
        "content": result,
    })

    second = client.chat(
        model=MODEL,
        messages=messages,
        stream=False,
        options={
            "num_ctx": 4096,
            "temperature": 0,
        },
    )

    print("=== RAW MODEL SELECTION ===")
    print(second.message.content or "(empty)")
    print()

    try:
        selection = extract_json(second.message.content or "")
        topic = selection.get("topic")
        evidence_ids = selection.get("evidence_ids")
        limitation_ids = selection.get("limitations", [])

        statements = render_evidence_statements(
            topic,
            evidence_ids,
        )

        packet = get_hive_protocol_knowledge(topic)
        allowed_limitations = packet["unsupported_details"]

        if not isinstance(limitation_ids, list):
            raise InvalidEvidenceSelection(
                "limitations must be a list."
            )

        for limitation_id in limitation_ids:
            if limitation_id not in allowed_limitations:
                raise InvalidEvidenceSelection(
                    f"Unknown limitation ID: {limitation_id}"
                )

    except (
        json.JSONDecodeError,
        TypeError,
        ValueError,
        InvalidEvidenceSelection,
    ) as exc:
        print(f"FAIL: invalid model selection: {exc}")
        return 1

    print("=== DETERMINISTIC GROUNDED ANSWER ===")

    for item in statements:
        sources = ", ".join(item["source_ids"])
        print(
            f"- [{item['evidence_id']}] "
            f"{item['statement']} "
            f"(sources: {sources})"
        )

    if limitation_ids:
        print()
        print("Evidence limitations:")

        for limitation_id in limitation_ids:
            print(
                f"- [{limitation_id}] "
                f"{allowed_limitations[limitation_id]}"
            )

    print()
    print("PASS: Qwen selected IDs; Python rendered only canonical evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
