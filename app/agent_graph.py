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
from app.web_search import search_web
from app.web_source_quality import apply_web_source_quality
from app.agent_synthesis import synthesize_answer


class GraphState(BaseModel):
    message: str = ""
    route: Route | None = None
    evidence_ready: bool = False
    evidence: dict[str, Any] | None = None
    answer: str | None = None
    path: list[str] = []


def build_routing_graph(
    web_search: Callable[..., dict[str, Any]] = search_web,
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
            ctx.state.message,
            max_results=10,
        )

        evidence = apply_web_source_quality(
            evidence,
            max_results=5,
        )

        ctx.state.evidence = evidence
        ctx.state.evidence_ready = bool(
            evidence.get("results")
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

        graph.edge_from(web_retrieval).to(evidence_gate),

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
