"""Contracts for reproducible Ask Hive intelligence benchmarks."""

from dataclasses import dataclass, field
from typing import Any


BENCHMARK_SCHEMA_VERSION = 1

VALID_SUITES = frozenset({
    "frozen",
    "live",
})

VALID_CATEGORIES = frozenset({
    "hive_protocol",
    "hive_retrieval",
    "web_research",
    "reasoning",
    "conversation",
    "reliability",
})

EXPECTATION_KEYS = frozenset({
    "status",
    "grounded",
    "retrieval_type",
    "answer_contains",
    "answer_excludes",
    "tools_used_contains",
    "tools_used_excludes",
    "tools_used_exact",
})

CASE_KEYS = frozenset({
    "case_id",
    "suite",
    "category",
    "question",
    "expectation",
    "session_turns",
    "tags",
    "notes",
})


def _required_string(value, field_name):
    if not isinstance(value, str):
        raise ValueError(
            f"Benchmark {field_name} must be a string."
        )

    normalized = value.strip()

    if not normalized:
        raise ValueError(
            f"Benchmark {field_name} must not be empty."
        )

    return normalized


def _optional_string(value, field_name):
    if value is None:
        return None

    return _required_string(value, field_name)


def _string_list(
    value,
    field_name,
    *,
    allow_empty_list=True,
    reject_duplicates=False,
):
    if value is None:
        items = []
    elif not isinstance(value, list):
        raise ValueError(
            f"Benchmark {field_name} must be a list of strings."
        )
    else:
        items = value

    if not allow_empty_list and not items:
        raise ValueError(
            f"Benchmark {field_name} must not be empty."
        )

    normalized = []

    for item in items:
        if not isinstance(item, str):
            raise ValueError(
                f"Benchmark {field_name} must contain only strings."
            )

        clean = item.strip()

        if not clean:
            raise ValueError(
                f"Benchmark {field_name} must not contain "
                "empty strings."
            )

        normalized.append(clean)

    if reject_duplicates:
        folded = [item.casefold() for item in normalized]

        if len(folded) != len(set(folded)):
            raise ValueError(
                f"Benchmark {field_name} must not contain "
                "case-insensitive duplicates."
            )

    return tuple(normalized)


@dataclass(frozen=True)
class BenchmarkExpectation:
    status: str | None = None
    grounded: bool | None = None
    retrieval_type: str | None = None
    answer_contains: tuple[str, ...] = ()
    answer_excludes: tuple[str, ...] = ()
    tools_used_contains: tuple[str, ...] = ()
    tools_used_excludes: tuple[str, ...] = ()
    tools_used_exact: tuple[str, ...] | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]):
        if not isinstance(value, dict):
            raise ValueError(
                "Benchmark expectation must be an object."
            )

        unknown_keys = set(value) - EXPECTATION_KEYS

        if unknown_keys:
            names = ", ".join(sorted(unknown_keys))
            raise ValueError(
                f"Unknown benchmark expectation key(s): {names}"
            )

        status = _optional_string(
            value.get("status"),
            "expectation status",
        )

        grounded = value.get("grounded")

        if grounded is not None and not isinstance(grounded, bool):
            raise ValueError(
                "Benchmark expectation grounded must be "
                "a boolean or null."
            )

        retrieval_type = _optional_string(
            value.get("retrieval_type"),
            "expectation retrieval_type",
        )

        answer_contains = _string_list(
            value.get("answer_contains"),
            "expectation answer_contains",
            reject_duplicates=True,
        )

        answer_excludes = _string_list(
            value.get("answer_excludes"),
            "expectation answer_excludes",
            reject_duplicates=True,
        )

        tools_used_contains = _string_list(
            value.get("tools_used_contains"),
            "expectation tools_used_contains",
            reject_duplicates=True,
        )

        tools_used_excludes = _string_list(
            value.get("tools_used_excludes"),
            "expectation tools_used_excludes",
            reject_duplicates=True,
        )

        if "tools_used_exact" in value:
            tools_used_exact = _string_list(
                value.get("tools_used_exact"),
                "expectation tools_used_exact",
                reject_duplicates=True,
            )
        else:
            tools_used_exact = None

        required = {
            phrase.casefold()
            for phrase in answer_contains
        }
        forbidden = {
            phrase.casefold()
            for phrase in answer_excludes
        }
        overlap = required & forbidden

        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(
                "Benchmark expectation cannot both require and "
                f"forbid the same phrase(s): {names}"
            )

        required_tools = {
            tool.casefold()
            for tool in tools_used_contains
        }
        forbidden_tools = {
            tool.casefold()
            for tool in tools_used_excludes
        }
        tool_overlap = required_tools & forbidden_tools

        if tool_overlap:
            names = ", ".join(sorted(tool_overlap))
            raise ValueError(
                "Benchmark expectation cannot both require and "
                f"forbid the same tool(s): {names}"
            )

        if tools_used_exact is not None:
            exact_tools = {
                tool.casefold()
                for tool in tools_used_exact
            }

            missing_required = required_tools - exact_tools
            forbidden_exact = forbidden_tools & exact_tools

            if missing_required:
                names = ", ".join(sorted(missing_required))
                raise ValueError(
                    "Benchmark expectation tools_used_exact is "
                    "missing required tool(s): "
                    f"{names}"
                )

            if forbidden_exact:
                names = ", ".join(sorted(forbidden_exact))
                raise ValueError(
                    "Benchmark expectation tools_used_exact "
                    "contains forbidden tool(s): "
                    f"{names}"
                )

        return cls(
            status=status,
            grounded=grounded,
            retrieval_type=retrieval_type,
            answer_contains=answer_contains,
            answer_excludes=answer_excludes,
            tools_used_contains=tools_used_contains,
            tools_used_excludes=tools_used_excludes,
            tools_used_exact=tools_used_exact,
        )

    @property
    def has_checks(self):
        return any((
            self.status is not None,
            self.grounded is not None,
            self.retrieval_type is not None,
            bool(self.answer_contains),
            bool(self.answer_excludes),
            bool(self.tools_used_contains),
            bool(self.tools_used_excludes),
            self.tools_used_exact is not None,
        ))


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    suite: str
    category: str
    question: str
    expectation: BenchmarkExpectation
    session_turns: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    notes: str = ""

    @classmethod
    def from_dict(cls, value: dict[str, Any]):
        if not isinstance(value, dict):
            raise ValueError("Benchmark case must be an object.")

        unknown_keys = set(value) - CASE_KEYS

        if unknown_keys:
            names = ", ".join(sorted(unknown_keys))
            raise ValueError(
                f"Unknown benchmark case key(s): {names}"
            )

        case_id = _required_string(
            value.get("case_id"),
            "case_id",
        )
        suite = _required_string(
            value.get("suite"),
            "suite",
        )
        category = _required_string(
            value.get("category"),
            "category",
        )
        question = _required_string(
            value.get("question"),
            "question",
        )

        if suite not in VALID_SUITES:
            raise ValueError(
                f"Unsupported benchmark suite: {suite!r}"
            )

        if category not in VALID_CATEGORIES:
            raise ValueError(
                f"Unsupported benchmark category: {category!r}"
            )

        expectation = BenchmarkExpectation.from_dict(
            value.get("expectation") or {}
        )

        if not expectation.has_checks:
            raise ValueError(
                "Benchmark expectation must declare at least one check."
            )

        session_turns = _string_list(
            value.get("session_turns"),
            "session_turns",
        )

        tags = _string_list(
            value.get("tags"),
            "tags",
            reject_duplicates=True,
        )

        notes = value.get("notes", "")

        if not isinstance(notes, str):
            raise ValueError(
                "Benchmark notes must be a string."
            )

        return cls(
            case_id=case_id,
            suite=suite,
            category=category,
            question=question,
            expectation=expectation,
            session_turns=session_turns,
            tags=tags,
            notes=notes.strip(),
        )


@dataclass
class BenchmarkCheck:
    name: str
    passed: bool
    expected: Any = None
    actual: Any = None


@dataclass
class BenchmarkResult:
    case_id: str
    category: str
    suite: str
    latency_seconds: float
    response: dict[str, Any]
    checks: list[BenchmarkCheck] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self):
        return (
            self.error is None
            and bool(self.checks)
            and all(check.passed for check in self.checks)
        )
