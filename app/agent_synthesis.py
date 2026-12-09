from __future__ import annotations

import json
import os
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider

from app.llm import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
)
from app.agent_output_validator import (
    AgentOutputValidationError,
    validate_agent_output,
)


SYNTHESIS_INSTRUCTIONS = """
You are Ask Hive's evidence synthesis layer.

The retrieval workflow has already decided which evidence is required.
Your job is to answer the user's request from the supplied evidence.

Rules:
- Answer the user's actual requested deliverable directly.
- Treat supplied evidence as the factual source for the answer.
- Do not silently replace missing evidence with model memory.
- Never claim that you cannot access the internet, browse the web,
  or search the web when web-search evidence was supplied.
- Never say that you do not have current information when current
  web-search evidence was supplied.
- If the user requests a list, provide the requested list rather than
  substituting general background information.
- Do not invent facts that are absent from the supplied evidence.
- If the evidence is insufficient, say specifically what the evidence
  does not establish.
- Keep source attribution consistent with the supplied evidence.
""".strip()


def build_synthesis_agent() -> Agent:
    base_url = (
        os.environ.get("ASKHIVE_OLLAMA_URL")
        or DEFAULT_OLLAMA_URL
    )
    model_name = (
        os.environ.get("ASKHIVE_OLLAMA_MODEL")
        or DEFAULT_OLLAMA_MODEL
    )

    provider = OllamaProvider(
        base_url=f"{base_url.rstrip('/')}/v1",
    )

    model = OllamaModel(
        model_name,
        provider=provider,
    )

    return Agent(
        model,
        instructions=SYNTHESIS_INSTRUCTIONS,
    )


async def synthesize_answer(
    message: str,
    evidence: dict[str, Any],
    *,
    agent: Agent | None = None,
) -> str:
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")

    if not isinstance(evidence, dict):
        raise TypeError("Evidence must be a dictionary.")

    results = evidence.get("results")

    if evidence.get("retrieval_type") == "web_search":
        if not isinstance(results, list) or not results:
            raise ValueError(
                "Web synthesis requires non-empty web evidence."
            )

    active_agent = agent or build_synthesis_agent()

    evidence_json = json.dumps(
        evidence,
        ensure_ascii=False,
        indent=2,
    )

    prompt = (
        "USER REQUEST:\n"
        f"{message.strip()}\n\n"
        "RETRIEVED EVIDENCE:\n"
        f"{evidence_json}"
    )

    result = await active_agent.run(prompt)

    answer = str(result.output).strip()

    if not answer:
        raise ValueError("Synthesis returned an empty answer.")

    try:
        return validate_agent_output(
            answer,
            evidence,
        )
    except AgentOutputValidationError as first_error:
        retry_prompt = (
            f"{prompt}\n\n"
            "CORRECTION REQUIRED:\n"
            "Your previous answer violated the response contract. "
            "The supplied web evidence was retrieved successfully. "
            "Do not claim that web or internet access is unavailable. "
            "Answer the user's requested deliverable directly using "
            "only the supplied evidence."
        )

        retry_result = await active_agent.run(retry_prompt)
        retry_answer = str(retry_result.output).strip()

        if not retry_answer:
            raise AgentOutputValidationError(
                "Corrected synthesis returned an empty answer."
            ) from first_error

        try:
            return validate_agent_output(
                retry_answer,
                evidence,
            )
        except AgentOutputValidationError as retry_error:
            raise AgentOutputValidationError(
                "Synthesis failed deterministic validation "
                "after one correction attempt."
            ) from retry_error
