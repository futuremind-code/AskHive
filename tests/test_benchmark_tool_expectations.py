import pytest

from app.benchmark_contract import BenchmarkExpectation


def make_expectation(**overrides):
    value = {
        "status": "ok",
    }
    value.update(overrides)
    return value


def test_parses_tools_used_contains():
    expectation = BenchmarkExpectation.from_dict(
        make_expectation(
            tools_used_contains=[
                "get_web_search",
                "get_web_extract",
            ]
        )
    )

    assert expectation.tools_used_contains == (
        "get_web_search",
        "get_web_extract",
    )


def test_parses_tools_used_excludes():
    expectation = BenchmarkExpectation.from_dict(
        make_expectation(
            tools_used_excludes=[
                "get_web_search",
            ]
        )
    )

    assert expectation.tools_used_excludes == (
        "get_web_search",
    )


def test_parses_tools_used_exact_in_declared_order():
    expectation = BenchmarkExpectation.from_dict(
        make_expectation(
            tools_used_exact=[
                "get_web_search",
                "get_web_extract",
            ]
        )
    )

    assert expectation.tools_used_exact == (
        "get_web_search",
        "get_web_extract",
    )


def test_omitted_tools_used_exact_remains_none():
    expectation = BenchmarkExpectation.from_dict(
        make_expectation()
    )

    assert expectation.tools_used_exact is None


def test_explicit_empty_tools_used_exact_is_preserved():
    expectation = BenchmarkExpectation.from_dict(
        make_expectation(
            tools_used_exact=[],
        )
    )

    assert expectation.tools_used_exact == ()


def test_explicit_empty_tools_used_exact_counts_as_check():
    expectation = BenchmarkExpectation.from_dict({
        "tools_used_exact": [],
    })

    assert expectation.has_checks is True


@pytest.mark.parametrize(
    "field_name",
    [
        "tools_used_contains",
        "tools_used_excludes",
        "tools_used_exact",
    ],
)
def test_tool_expectation_must_be_list(field_name):
    with pytest.raises(
        ValueError,
        match="must be a list of strings",
    ):
        BenchmarkExpectation.from_dict(
            make_expectation(
                **{field_name: "get_web_search"}
            )
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "tools_used_contains",
        "tools_used_excludes",
        "tools_used_exact",
    ],
)
def test_tool_expectation_rejects_non_string_items(
    field_name,
):
    with pytest.raises(
        ValueError,
        match="must contain only strings",
    ):
        BenchmarkExpectation.from_dict(
            make_expectation(
                **{field_name: ["get_web_search", 123]}
            )
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "tools_used_contains",
        "tools_used_excludes",
        "tools_used_exact",
    ],
)
def test_tool_expectation_rejects_empty_tool_names(
    field_name,
):
    with pytest.raises(
        ValueError,
        match="must not contain empty strings",
    ):
        BenchmarkExpectation.from_dict(
            make_expectation(
                **{field_name: ["get_web_search", "   "]}
            )
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "tools_used_contains",
        "tools_used_excludes",
        "tools_used_exact",
    ],
)
def test_tool_expectation_rejects_case_insensitive_duplicates(
    field_name,
):
    with pytest.raises(
        ValueError,
        match="case-insensitive duplicates",
    ):
        BenchmarkExpectation.from_dict(
            make_expectation(
                **{
                    field_name: [
                        "get_web_search",
                        "GET_WEB_SEARCH",
                    ]
                }
            )
        )


def test_same_tool_cannot_be_required_and_forbidden():
    with pytest.raises(
        ValueError,
        match="both require and forbid",
    ):
        BenchmarkExpectation.from_dict(
            make_expectation(
                tools_used_contains=[
                    "get_web_search",
                ],
                tools_used_excludes=[
                    "GET_WEB_SEARCH",
                ],
            )
        )


def test_exact_tools_must_include_required_tools():
    with pytest.raises(
        ValueError,
        match="missing required tool",
    ):
        BenchmarkExpectation.from_dict(
            make_expectation(
                tools_used_contains=[
                    "get_web_search",
                    "get_web_extract",
                ],
                tools_used_exact=[
                    "get_web_search",
                ],
            )
        )


def test_exact_tools_cannot_include_forbidden_tools():
    with pytest.raises(
        ValueError,
        match="contains forbidden tool",
    ):
        BenchmarkExpectation.from_dict(
            make_expectation(
                tools_used_excludes=[
                    "get_web_extract",
                ],
                tools_used_exact=[
                    "get_web_search",
                    "get_web_extract",
                ],
            )
        )


def test_consistent_combined_tool_expectations_are_allowed():
    expectation = BenchmarkExpectation.from_dict(
        make_expectation(
            tools_used_contains=[
                "get_web_search",
            ],
            tools_used_excludes=[
                "get_hive_account",
            ],
            tools_used_exact=[
                "get_web_search",
                "get_web_extract",
            ],
        )
    )

    assert expectation.tools_used_contains == (
        "get_web_search",
    )
    assert expectation.tools_used_excludes == (
        "get_hive_account",
    )
    assert expectation.tools_used_exact == (
        "get_web_search",
        "get_web_extract",
    )


@pytest.mark.parametrize(
    "value",
    [
        {
            "tools_used_contains": [
                "get_web_search",
            ],
        },
        {
            "tools_used_excludes": [
                "get_web_search",
            ],
        },
        {
            "tools_used_exact": [],
        },
    ],
)
def test_tool_only_expectation_has_checks(value):
    expectation = BenchmarkExpectation.from_dict(value)

    assert expectation.has_checks is True
