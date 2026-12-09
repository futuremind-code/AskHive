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
from app.agent_evidence_fidelity import (
    EvidenceFidelityError,
    UncitedFactualLinesError,
    finalize_web_answer,
    format_numbered_web_evidence,
    remove_uncited_factual_lines,
    validate_web_citations,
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
- For web-search evidence, cite factual claims inline using the numbered
  markers exactly as [1], [2], and so on.
- Use only source numbers that appear in the supplied evidence.
- Every factual bullet, numbered item, paragraph, and concluding
  statement must contain at least one supporting [N] citation.
- Do not leave factual summary or conclusion lines uncited.
- Do not create a Sources section yourself. The system adds it
  deterministically after validation.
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

    if evidence.get("retrieval_type") == "web_search":
        evidence_text = format_numbered_web_evidence(
            evidence
        )
    else:
        evidence_text = (
            "RETRIEVED EVIDENCE:\n"
            + json.dumps(
                evidence,
                ensure_ascii=False,
                indent=2,
            )
        )

    prompt = (
        "USER REQUEST:\n"
        f"{message.strip()}\n\n"
        f"{evidence_text}"
    )

    result = await active_agent.run(prompt)

    answer = str(result.output).strip()

    if not answer:
        raise ValueError("Synthesis returned an empty answer.")

    try:
        validated = validate_agent_output(
            answer,
            evidence,
        )

        if evidence.get("retrieval_type") == "web_search":
            validate_web_citations(
                validated,
                evidence,
            )
            return finalize_web_answer(
                validated,
                evidence,
            )

        return validated
    except (
        AgentOutputValidationError,
        EvidenceFidelityError,
    ) as first_error:
        retry_prompt = (
            f"{prompt}\n\n"
            "CORRECTION REQUIRED:\n"
            "Your previous answer violated the response contract. "
            "The supplied web evidence was retrieved successfully. "
            "Do not claim that web or internet access is unavailable. "
            "Answer the user's requested deliverable directly using "
            "only the supplied evidence. "
            "For web evidence, every factual bullet, numbered item, "
            "paragraph, summary, and conclusion line must include at least "
            "one supplied citation marker such as [1] or [2]. "
            "Review every non-heading line before answering. "
            "If a factual line does not have a supporting supplied source, "
            "remove that line entirely instead of leaving it uncited. "
            "Do not add an uncited summary or concluding sentence. "
            "Use only supplied source numbers. "
            "Do not create a Sources section."
        )

        retry_result = await active_agent.run(retry_prompt)
        retry_answer = str(retry_result.output).strip()

        if not retry_answer:
            raise AgentOutputValidationError(
                "Corrected synthesis returned an empty answer."
            ) from first_error

        try:
            validated = validate_agent_output(
                retry_answer,
                evidence,
            )

            if evidence.get("retrieval_type") == "web_search":
                validate_web_citations(
                    validated,
                    evidence,
                )
                return finalize_web_answer(
                    validated,
                    evidence,
                )

            return validated
        except UncitedFactualLinesError as retry_error:
            repaired_answer = remove_uncited_factual_lines(
                retry_answer,
                retry_error,
            )

            # Re-run every deterministic validator after repair.
            validated = validate_agent_output(
                repaired_answer,
                evidence,
            )
            validate_web_citations(
                validated,
                evidence,
            )

            return finalize_web_answer(
                validated,
                evidence,
            )

        except (
            AgentOutputValidationError,
            EvidenceFidelityError,
        ) as retry_error:
            raise AgentOutputValidationError(
                "Synthesis failed deterministic validation "
                "after one correction attempt."
            ) from retry_error
