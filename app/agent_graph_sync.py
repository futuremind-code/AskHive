from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Any, Callable

from app.agent_graph import (
    GraphState,
    Route,
    build_routing_graph,
)
from app.agent_synthesis import synthesize_answer
from app.tool_agent import ToolAgentResult
from app.web_search import (
    extract_web,
    search_web,
)


class AgentGraphSyncError(RuntimeError):
    """Raised when the synchronous graph adapter cannot complete."""


@dataclass
class _ThreadOutcome:
    result: ToolAgentResult | None = None
    error: BaseException | None = None


async def _run_web_graph(
    message: str,
    *,
    web_search: Callable[..., dict[str, Any]],
    web_extract: Callable[..., dict[str, Any]],
    synthesizer: Callable[..., Any],
    progress: Callable[[str, int, int], None] | None = None,
) -> ToolAgentResult:
    def report(stage: str) -> None:
        if progress is not None:
            progress(stage, 0, 0)

    def tracked_web_search(*args, **kwargs):
        report("retrieving")
        evidence = web_search(*args, **kwargs)
        report("analyzing")
        return evidence

    def tracked_web_extract(*args, **kwargs):
        report("retrieving")
        evidence = web_extract(*args, **kwargs)
        report("analyzing")
        return evidence

    async def tracked_synthesizer(*args, **kwargs):
        report("synthesizing")
        result = synthesizer(*args, **kwargs)

        if hasattr(result, "__await__"):
            return await result

        return result

    graph = build_routing_graph(
        web_search=tracked_web_search,
        web_extract=tracked_web_extract,
        synthesizer=tracked_synthesizer,
    )
    state = GraphState()

    await graph.run(
        inputs=message,
        state=state,
    )

    if state.route != Route.WEB_SEARCH:
        raise AgentGraphSyncError(
            "Synchronous web adapter received a non-web route."
        )

    if not state.evidence_ready:
        raise AgentGraphSyncError(
            "Web retrieval returned no usable evidence."
        )

    if not state.answer:
        raise AgentGraphSyncError(
            "Web graph completed without an answer."
        )

    return ToolAgentResult(
        answer=state.answer,
        grounded=True,
        retrieval_type="web_search",
        tools_used=tuple(state.tools_used),
        account=None,
    )


def _run_in_worker_thread(coro_factory):
    outcome = _ThreadOutcome()

    def worker():
        try:
            outcome.result = asyncio.run(
                coro_factory()
            )
        except BaseException as exc:
            outcome.error = exc

    thread = threading.Thread(
        target=worker,
        name="askhive-web-graph",
        daemon=False,
    )
    thread.start()
    thread.join()

    if outcome.error is not None:
        raise outcome.error

    if outcome.result is None:
        raise AgentGraphSyncError(
            "Web graph worker returned no result."
        )

    return outcome.result


def run_web_graph_sync(
    message: str,
    *,
    web_search: Callable[..., dict[str, Any]] = search_web,
    web_extract: Callable[..., dict[str, Any]] = extract_web,
    synthesizer: Callable[..., Any] = synthesize_answer,
    progress: Callable[[str, int, int], None] | None = None,
) -> ToolAgentResult:
    message = str(message).strip()

    if not message:
        raise ValueError("Message cannot be empty.")

    async def run():
        return await _run_web_graph(
            message,
            web_search=web_search,
            web_extract=web_extract,
            synthesizer=synthesizer,
            progress=progress,
        )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(run())

    return _run_in_worker_thread(run)
