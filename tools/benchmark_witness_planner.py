#!/usr/bin/env python3
"""Repeatable control-vs-planner benchmark for witness evidence."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evidence_plan_constructors import plan_question
from app.evidence_plan_executor import execute_question_plan
from app.evidence_plan_synthesizer import synthesize_witness_plan
from app.evidence_retrieval_adapters import (
    retrieve_current_witness,
    retrieve_witness_protocol,
)
from app.main import answer_question


QUESTION = (
    "Who is producing Hive blocks right now, "
    "and what does a witness do?"
)

EXPECTED_TOOLS = (
    "get_current_hive_witness_state",
    "get_hive_protocol_facts",
)

REQUIRED_PROTOCOL_CLAIMS = (
    "Hive witnesses are also referred to as block producers.",
    (
        "Witnesses contribute to Hive's decentralization "
        "and participate in blockchain consensus."
    ),
    "Hive describes witnesses as stakeholder-elected.",
    (
        "Hive states that witnesses produce blocks "
        "every three seconds."
    ),
)


@dataclass(frozen=True)
class RunResult:
    iteration: int
    path: str
    latency_seconds: float
    success: bool
    grounded: bool
    retrieval_type: str | None
    tools_used: tuple[str, ...]
    witness: str | None
    witness_in_answer: bool
    protocol_claims_present: bool
    sources_present: bool
    error: str | None = None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the production witness route against "
            "the experimental evidence-planner challenger."
        )
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of control/challenger pairs. Default: 5.",
    )

    parser.add_argument(
        "--output",
        default=(
            "benchmarks/results/"
            "witness-planner-shadow-latest.json"
        ),
        help="JSON output path.",
    )

    return parser.parse_args()


def _protocol_claims_present(answer: str) -> bool:
    return all(
        claim in answer
        for claim in REQUIRED_PROTOCOL_CLAIMS
    )


def _source_inventory_present(answer: str) -> bool:
    return (
        "Official sources" in answer
        and "[S1]" in answer
        and "[S2]" in answer
    )


def run_control(iteration: int) -> RunResult:
    started = time.monotonic()

    try:
        result = answer_question(QUESTION)
        latency = time.monotonic() - started

        answer = str(
            result.get("answer") or ""
        )

        tools = tuple(
            result.get("tools_used") or ()
        )

        # The control route does not expose its raw witness packet.
        # Extract only the witness it explicitly states in its answer.
        prefix = (
            "The current Hive block producer is @"
        )

        witness = None

        if prefix in answer:
            tail = answer.split(prefix, 1)[1]
            witness = tail.split(".", 1)[0].strip()

        return RunResult(
            iteration=iteration,
            path="control",
            latency_seconds=latency,
            success=(
                result.get("status") == "ok"
                and bool(result.get("grounded"))
                and tools == EXPECTED_TOOLS
                and bool(witness)
                and _protocol_claims_present(answer)
                and _source_inventory_present(answer)
            ),
            grounded=bool(result.get("grounded")),
            retrieval_type=result.get(
                "retrieval_type"
            ),
            tools_used=tools,
            witness=witness,
            witness_in_answer=bool(witness),
            protocol_claims_present=(
                _protocol_claims_present(answer)
            ),
            sources_present=(
                _source_inventory_present(answer)
            ),
        )

    except Exception as exc:
        return RunResult(
            iteration=iteration,
            path="control",
            latency_seconds=(
                time.monotonic() - started
            ),
            success=False,
            grounded=False,
            retrieval_type=None,
            tools_used=(),
            witness=None,
            witness_in_answer=False,
            protocol_claims_present=False,
            sources_present=False,
            error=(
                f"{type(exc).__name__}: {exc}"
            ),
        )


def run_challenger(iteration: int) -> RunResult:
    started = time.monotonic()

    try:
        plan = plan_question(QUESTION)

        if plan is None:
            raise RuntimeError(
                "Planner produced no question plan."
            )

        bundles = execute_question_plan(
            plan,
            current_witness_executor=(
                retrieve_current_witness
            ),
            witness_protocol_executor=(
                retrieve_witness_protocol
            ),
        )

        result = synthesize_witness_plan(
            plan,
            bundles,
        )

        latency = time.monotonic() - started

        live_bundle = next(
            bundle
            for bundle in bundles
            if bundle.need_id == "current_witness"
        )

        dynamic = live_bundle.evidence.get(
            "dynamic_global_properties",
            {},
        )

        witness = str(
            dynamic.get("current_witness") or ""
        ).strip() or None

        answer = result.answer

        witness_in_answer = (
            bool(witness)
            and f"@{witness}" in answer
        )

        return RunResult(
            iteration=iteration,
            path="challenger",
            latency_seconds=latency,
            success=(
                result.grounded
                and result.tools_used
                == EXPECTED_TOOLS
                and witness_in_answer
                and _protocol_claims_present(answer)
                and _source_inventory_present(answer)
            ),
            grounded=result.grounded,
            retrieval_type=(
                result.retrieval_type
            ),
            tools_used=result.tools_used,
            witness=witness,
            witness_in_answer=witness_in_answer,
            protocol_claims_present=(
                _protocol_claims_present(answer)
            ),
            sources_present=(
                _source_inventory_present(answer)
            ),
        )

    except Exception as exc:
        return RunResult(
            iteration=iteration,
            path="challenger",
            latency_seconds=(
                time.monotonic() - started
            ),
            success=False,
            grounded=False,
            retrieval_type=None,
            tools_used=(),
            witness=None,
            witness_in_answer=False,
            protocol_claims_present=False,
            sources_present=False,
            error=(
                f"{type(exc).__name__}: {exc}"
            ),
        )


def summarize(results, path):
    selected = [
        result
        for result in results
        if result.path == path
    ]

    latencies = [
        result.latency_seconds
        for result in selected
    ]

    successful = sum(
        1
        for result in selected
        if result.success
    )

    return {
        "runs": len(selected),
        "successful": successful,
        "success_rate": (
            successful / len(selected)
            if selected
            else 0.0
        ),
        "latency_seconds": {
            "mean": (
                statistics.mean(latencies)
                if latencies
                else None
            ),
            "median": (
                statistics.median(latencies)
                if latencies
                else None
            ),
            "min": (
                min(latencies)
                if latencies
                else None
            ),
            "max": (
                max(latencies)
                if latencies
                else None
            ),
        },
    }


def main():
    args = parse_args()

    if args.runs < 1:
        raise SystemExit(
            "--runs must be at least 1."
        )

    results = []

    print(
        "===== WITNESS PLANNER SHADOW BENCHMARK ====="
    )
    print(f"pairs: {args.runs}")
    print()

    for iteration in range(1, args.runs + 1):
        # Alternate which path runs first to reduce systematic
        # first-run/warm-state bias.
        if iteration % 2:
            functions = (
                run_control,
                run_challenger,
            )
        else:
            functions = (
                run_challenger,
                run_control,
            )

        pair = []

        for function in functions:
            result = function(iteration)
            results.append(result)
            pair.append(result)

            marker = (
                "PASS"
                if result.success
                else "FAIL"
            )

            print(
                f"{marker:4} "
                f"run={iteration} "
                f"path={result.path:10} "
                f"latency="
                f"{result.latency_seconds:7.3f}s "
                f"witness="
                f"{result.witness or 'NONE'}"
            )

            if result.error:
                print(
                    f"     error={result.error}"
                )

        print()

    control_summary = summarize(
        results,
        "control",
    )
    challenger_summary = summarize(
        results,
        "challenger",
    )

    payload = {
        "benchmark": (
            "witness-planner-shadow-v1"
        ),
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "question": QUESTION,
        "expected_tools": list(
            EXPECTED_TOOLS
        ),
        "control": control_summary,
        "challenger": challenger_summary,
        "results": [
            asdict(result)
            for result in results
        ],
    }

    output = Path(args.output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("===== SUMMARY =====")

    for name, summary in (
        ("control", control_summary),
        ("challenger", challenger_summary),
    ):
        latency = summary[
            "latency_seconds"
        ]

        print(
            f"{name:10} "
            f"success="
            f"{summary['successful']}/"
            f"{summary['runs']} "
            f"mean={latency['mean']:.3f}s "
            f"median={latency['median']:.3f}s "
            f"min={latency['min']:.3f}s "
            f"max={latency['max']:.3f}s"
        )

    control_mean = control_summary[
        "latency_seconds"
    ]["mean"]

    challenger_mean = challenger_summary[
        "latency_seconds"
    ]["mean"]

    if (
        control_mean is not None
        and challenger_mean is not None
        and challenger_mean > 0
    ):
        print(
            "mean latency ratio "
            f"control/challenger="
            f"{control_mean / challenger_mean:.2f}x"
        )

    print(f"\nJSON: {output}")


if __name__ == "__main__":
    main()
