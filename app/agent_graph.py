from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class Route(str, Enum):
    HIVE = "hive"
    WEB_SEARCH = "web_search"
    CONVERSATION = "conversation"


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reason: str


HIVE_PATTERNS = (
    re.compile(r"@[a-z0-9.-]+", re.IGNORECASE),
    re.compile(
        r"\b(?:hive blockchain|hive account|hive block|hive blocks|"
        r"hive post|hive posts|hive comment|hive comments|"
        r"witness|witnesses|hbd)\b",
        re.IGNORECASE,
    ),
)

WEB_PATTERNS = (
    re.compile(
        r"\b(?:latest|current|recent|news|breaking|"
        r"search the web|search the internet|look up|research)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recommend|recommendations|examples|list of|"
        r"cultivars|products|prices|release|version)\b",
        re.IGNORECASE,
    ),
)




def build_web_search_query(message: str) -> str:
    """
    Build a focused search-engine query while preserving the original
    user request separately for synthesis.

    Ordinary web lookups are returned unchanged. Only high-confidence
    research patterns receive deterministic query refinement.
    """

    if not isinstance(message, str):
        return ""

    original = message.strip()

    if not original:
        return ""

    normalized = " ".join(
        original.lower().replace("-", " ").split()
    )

    is_ollama_release_research = (
        "ollama" in normalized
        and "release" in normalized
        and requires_deep_web_research(original)
    )

    if is_ollama_release_research:
        return (
            "site:github.com/ollama/ollama/releases "
            "Ollama release notes"
        )

    is_ethereum_transaction_research = (
        "ethereum" in normalized
        and any(
            term in normalized
            for term in (
                "transaction fee",
                "transaction fees",
                "gas model",
                "transaction access",
            )
        )
        and requires_deep_web_research(original)
    )

    if is_ethereum_transaction_research:
        return "site:ethereum.org transaction fees gas"

    return original

def requires_deep_web_research(message: str) -> bool:
    """
    Return True when a web request explicitly requires deeper
    source inspection rather than search-result snippets alone.
    """

    if not isinstance(message, str):
        return False

    normalized = " ".join(
        message.strip().lower().replace("-", " ").split()
    )

    if not normalized:
        return False

    # References to research already performed within the
    # conversation are not requests for new external research.
    prior_personal_research = any(
        phrase in normalized
        for phrase in (
            "your research on me",
            "research on me by now",
            "researched about me here",
        )
    )

    if prior_personal_research:
        return False

    explicit_research = any(
        phrase in normalized
        for phrase in (
            "research ",
            "research the ",
            "research this ",
        )
    )

    detailed_analysis = any(
        phrase in normalized
        for phrase in (
            "in detail",
            "detailed findings",
            "deeper analysis",
            "deep analysis",
        )
    )

    source_inspection = any(
        phrase in normalized
        for phrase in (
            "using the release information itself",
            "official release notes",
            "official source",
            "source itself",
            "rather than roundup",
        )
    )

    source_comparison = (
        "compare" in normalized
        and any(
            term in normalized
            for term in (
                "source",
                "sources",
                "release notes",
            )
        )
    )

    return any((
        explicit_research,
        detailed_analysis,
        source_inspection,
        source_comparison,
    ))

def route_question(message: str) -> RouteDecision:
    text = message.strip()

    if not text:
        raise ValueError("Message cannot be empty.")

    normalized = " ".join(
        text.lower().replace("-", " ").split()
    )

    # "Current" can describe a subjective conversational state rather
    # than information that needs current external retrieval.
    subjective_current = (
        "current" in normalized
        and any(
            term in normalized
            for term in (
                "opinion",
                "favorite",
                "favourite",
                "preference",
                "prefer",
            )
        )
    )

    if subjective_current:
        return RouteDecision(
            route=Route.CONVERSATION,
            reason="Subjective conversational request detected.",
        )

    # Retrospective references to research already done "on me" are
    # conversational context, not instructions to perform new research.
    personal_prior_research = any(
        phrase in normalized
        for phrase in (
            "your research on me",
            "research on me by now",
            "researched about me here",
        )
    )

    if personal_prior_research:
        return RouteDecision(
            route=Route.CONVERSATION,
            reason="Prior conversational context detected.",
        )

    if any(pattern.search(text) for pattern in HIVE_PATTERNS):
        return RouteDecision(
            route=Route.HIVE,
            reason="Hive-specific request detected.",
        )

    if any(pattern.search(text) for pattern in WEB_PATTERNS):
        return RouteDecision(
            route=Route.WEB_SEARCH,
            reason="External or current information detected.",
        )

    return RouteDecision(
        route=Route.CONVERSATION,
        reason="No mandatory retrieval route detected.",
    )


# ---------------------------------------------------------------------------
# Pydantic Graph prototype
# ---------------------------------------------------------------------------

from pydantic import BaseModel
from pydantic_graph import GraphBuilder, StepContext
from app.web_search import (
    extract_web,
    search_web,
)
from app.web_source_quality import apply_web_source_quality
from app.agent_synthesis import synthesize_answer


class GraphState(BaseModel):
    message: str = ""
    search_query: str = ""
    route: Route | None = None
    evidence_ready: bool = False
    evidence: dict[str, Any] | None = None
    answer: str | None = None
    path: list[str] = []
    tools_used: list[str] = []


def build_routing_graph(
    web_search: Callable[..., dict[str, Any]] = search_web,
    web_extract: Callable[..., dict[str, Any]] = extract_web,
    synthesizer: Callable[..., Any] = synthesize_answer,
):
    from typing import Literal
    from pydantic_graph import TypeExpression

    graph = GraphBuilder(
        state_type=GraphState,
        input_type=str,
        output_type=GraphState,
    )

    @graph.step
    async def classify(
        ctx: StepContext[GraphState, None, str],
    ) -> str:
        ctx.state.message = ctx.inputs
        ctx.state.search_query = build_web_search_query(
            ctx.inputs
        )
        ctx.state.path.append("classify")

        decision = route_question(ctx.inputs)
        ctx.state.route = decision.route
        return decision.route.value

    @graph.step
    async def hive_retrieval(
        ctx: StepContext[GraphState, None, object],
    ) -> GraphState:
        ctx.state.path.append("hive_retrieval")
        ctx.state.evidence_ready = True
        return ctx.state

    @graph.step
    async def web_retrieval(
        ctx: StepContext[GraphState, None, object],
    ) -> GraphState:
        ctx.state.path.append("web_retrieval")

        evidence = web_search(
            ctx.state.search_query,
            max_results=10,
        )

        evidence = apply_web_source_quality(
            evidence,
            max_results=5,
        )

        ctx.state.tools_used.append(
            "get_web_search"
        )
        ctx.state.evidence = evidence
        ctx.state.evidence_ready = bool(
            evidence.get("results")
        )

        return ctx.state

    @graph.step
    async def research_depth(
        ctx: StepContext[GraphState, None, GraphState],
    ) -> str:
        ctx.state.path.append("research_depth")

        if requires_deep_web_research(
            ctx.state.message
        ):
            return "deep"

        return "search_only"

    @graph.step
    async def web_extract_step(
        ctx: StepContext[GraphState, None, object],
    ) -> GraphState:
        ctx.state.path.append("web_extract")

        if ctx.state.evidence is None:
            raise ValueError(
                "Web extraction requires search evidence."
            )

        search_results = ctx.state.evidence.get(
            "results",
            [],
        )

        urls = [
            str(result.get("url") or "").strip()
            for result in search_results
            if isinstance(result, dict)
            and str(result.get("url") or "").strip()
        ][:3]

        if not urls:
            ctx.state.evidence_ready = False
            return ctx.state

        extracted = web_extract(
            urls,
            query=ctx.state.search_query,
        )

        extracted_by_url = {
            str(item.get("url") or "").strip(): item
            for item in extracted.get("results", [])
            if isinstance(item, dict)
            and str(item.get("url") or "").strip()
        }

        merged_results = []

        for result in search_results:
            if not isinstance(result, dict):
                continue

            merged = dict(result)
            url = str(
                merged.get("url") or ""
            ).strip()

            extracted_result = extracted_by_url.get(url)

            if extracted_result is not None:
                content = str(
                    extracted_result.get("content") or ""
                ).strip()

                if content:
                    merged["content"] = content

                published_date = str(
                    extracted_result.get(
                        "published_date"
                    )
                    or ""
                ).strip()

                if published_date:
                    merged["published_date"] = (
                        published_date
                    )

            merged_results.append(merged)

        merged_evidence = dict(ctx.state.evidence)
        merged_evidence["results"] = merged_results
        merged_evidence["deep_research_applied"] = True
        merged_evidence["web_extract"] = extracted

        ctx.state.evidence = merged_evidence
        ctx.state.evidence_ready = bool(
            merged_results
        )
        ctx.state.tools_used.append(
            "get_web_extract"
        )

        return ctx.state

    @graph.step
    async def evidence_gate(
        ctx: StepContext[GraphState, None, GraphState],
    ) -> str:
        ctx.state.path.append("evidence_gate")

        if ctx.state.evidence_ready:
            return "usable"

        return "empty"

    @graph.step
    async def synthesis_ready(
        ctx: StepContext[GraphState, None, object],
    ) -> GraphState:
        ctx.state.path.append("synthesis_ready")

        if ctx.state.evidence is None:
            raise ValueError(
                "Synthesis requires evidence."
            )

        answer = await synthesizer(
            ctx.state.message,
            ctx.state.evidence,
        )

        ctx.state.answer = answer
        return ctx.state

    @graph.step
    async def no_evidence(
        ctx: StepContext[GraphState, None, object],
    ) -> GraphState:
        ctx.state.path.append("no_evidence")
        return ctx.state

    @graph.step
    async def conversation(
        ctx: StepContext[GraphState, None, object],
    ) -> GraphState:
        ctx.state.path.append("conversation")
        return ctx.state

    decision = (
        graph.decision()
        .branch(
            graph.match(
                TypeExpression[Literal["hive"]]
            ).to(hive_retrieval)
        )
        .branch(
            graph.match(
                TypeExpression[Literal["web_search"]]
            ).to(web_retrieval)
        )
        .branch(
            graph.match(
                TypeExpression[Literal["conversation"]]
            ).to(conversation)
        )
    )

    graph.add(
        graph.edge_from(graph.start_node).to(classify),
        graph.edge_from(classify).to(decision),

        graph.edge_from(web_retrieval).to(research_depth),

        graph.edge_from(research_depth).to(
            graph.decision()
            .branch(
                graph.match(
                    TypeExpression[Literal["deep"]]
                ).to(web_extract_step)
            )
            .branch(
                graph.match(
                    TypeExpression[Literal["search_only"]]
                ).to(evidence_gate)
            )
        ),

        graph.edge_from(web_extract_step).to(evidence_gate),

        graph.edge_from(evidence_gate).to(
            graph.decision()
            .branch(
                graph.match(
                    TypeExpression[Literal["usable"]]
                ).to(synthesis_ready)
            )
            .branch(
                graph.match(
                    TypeExpression[Literal["empty"]]
                ).to(no_evidence)
            )
        ),

        graph.edge_from(
            hive_retrieval,
            synthesis_ready,
            no_evidence,
            conversation,
        ).to(graph.end_node),
    )

    return graph.build()


async def run_routing_graph(message: str) -> GraphState:
    graph = build_routing_graph()
    state = GraphState()

    result = await graph.run(
        inputs=message,
        state=state,
    )

    return result
