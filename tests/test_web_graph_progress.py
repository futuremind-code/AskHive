import asyncio

from app.agent_graph_sync import (
    run_web_graph_sync,
)


def test_web_graph_reports_full_stage_transition():
    stages = []

    def progress(stage, current, total):
        stages.append(
            (stage, current, total)
        )

    def web_search(message, max_results):
        assert message == "Research this topic"
        assert max_results == 10

        return {
            "query": message,
            "results": [
                {
                    "title": "Example source",
                    "url": "https://example.com/source",
                    "content": "Grounded evidence.",
                    "score": 0.9,
                }
            ],
        }

    async def synthesizer(message, evidence):
        assert message == "Research this topic"
        assert evidence["results"]

        return "Grounded answer. [1]"

    result = run_web_graph_sync(
        "Research this topic",
        web_search=web_search,
        synthesizer=synthesizer,
        progress=progress,
    )

    assert result.answer == "Grounded answer. [1]"
    assert stages == [
        ("retrieving", 0, 0),
        ("analyzing", 0, 0),
        ("synthesizing", 0, 0),
    ]


def test_web_graph_progress_is_optional():
    def web_search(message, max_results):
        return {
            "query": message,
            "results": [
                {
                    "title": "Example source",
                    "url": "https://example.com/source",
                    "content": "Grounded evidence.",
                    "score": 0.9,
                }
            ],
        }

    async def synthesizer(message, evidence):
        return "Grounded answer. [1]"

    result = run_web_graph_sync(
        "Research this topic",
        web_search=web_search,
        synthesizer=synthesizer,
    )

    assert result.answer == "Grounded answer. [1]"
