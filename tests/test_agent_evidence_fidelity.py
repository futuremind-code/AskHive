import unittest

from app.agent_evidence_fidelity import (
    EvidenceFidelityError,
    extract_inline_citations,
    finalize_web_answer,
    format_numbered_web_evidence,
    render_web_sources,
    validate_web_citations,
)


def web_evidence():
    return {
        "source": "Tavily web search",
        "retrieval_type": "web_search",
        "query": "latest example",
        "results": [
            {
                "title": "First Source",
                "url": "https://example.com/first",
                "published_date": "December 8, 2026",
                "content": "The first supported fact.",
            },
            {
                "title": "Second Source",
                "url": "https://example.com/second",
                "content": "The second supported fact.",
            },
        ],
    }


class NumberedEvidenceTests(unittest.TestCase):
    def test_formats_numbered_web_evidence(self):
        rendered = format_numbered_web_evidence(
            web_evidence()
        )

        self.assertIn("WEB SEARCH EVIDENCE:", rendered)
        self.assertIn("WEB SOURCE [1]", rendered)
        self.assertIn("title: First Source", rendered)
        self.assertIn(
            "published_date: December 8, 2026",
            rendered,
        )
        self.assertIn(
            "content: The first supported fact.",
            rendered,
        )
        self.assertIn("WEB SOURCE [2]", rendered)
        self.assertIn(
            "published_date: date unavailable",
            rendered,
        )

    def test_empty_results_cannot_be_numbered(self):
        evidence = web_evidence()
        evidence["results"] = []

        with self.assertRaises(
            EvidenceFidelityError
        ):
            format_numbered_web_evidence(evidence)


class CitationValidationTests(unittest.TestCase):
    def test_extracts_inline_citations(self):
        self.assertEqual(
            extract_inline_citations(
                "First fact [1]. Second fact [2][1]."
            ),
            (1, 2, 1),
        )

    def test_valid_inline_citations_pass(self):
        answer = (
            "The first fact is supported [1]. "
            "The second fact is supported [2]."
        )

        self.assertEqual(
            validate_web_citations(
                answer,
                web_evidence(),
            ),
            answer,
        )

    def test_missing_inline_citations_are_rejected(self):
        with self.assertRaisesRegex(
            EvidenceFidelityError,
            "requires inline citations",
        ):
            validate_web_citations(
                "This answer has no citations.",
                web_evidence(),
            )

    def test_out_of_range_citation_is_rejected(self):
        with self.assertRaisesRegex(
            EvidenceFidelityError,
            "invalid source indexes: 3",
        ):
            validate_web_citations(
                "This claim cites a missing source [3].",
                web_evidence(),
            )

    def test_zero_citation_is_rejected(self):
        with self.assertRaisesRegex(
            EvidenceFidelityError,
            "invalid source indexes: 0",
        ):
            validate_web_citations(
                "This claim uses source [0].",
                web_evidence(),
            )

    def test_model_sources_block_is_rejected(self):
        with self.assertRaisesRegex(
            EvidenceFidelityError,
            "must not generate its own Sources block",
        ):
            validate_web_citations(
                (
                    "Supported fact [1].\n\n"
                    "Sources:\n"
                    "[1] Model-authored source"
                ),
                web_evidence(),
            )


class SourceRenderingTests(unittest.TestCase):
    def test_renders_exact_source_inventory(self):
        rendered = render_web_sources(
            web_evidence()
        )

        self.assertEqual(
            rendered,
            (
                "Sources:\n"
                "[1] First Source — December 8, 2026 — "
                "https://example.com/first\n"
                "[2] Second Source — date unavailable — "
                "https://example.com/second"
            ),
        )

    def test_final_answer_appends_sources(self):
        answer = finalize_web_answer(
            (
                "The first fact is supported [1]. "
                "The second fact is supported [2]."
            ),
            web_evidence(),
        )

        self.assertEqual(
            answer,
            (
                "The first fact is supported [1]. "
                "The second fact is supported [2].\n\n"
                "Sources:\n"
                "[1] First Source — December 8, 2026 — "
                "https://example.com/first\n"
                "[2] Second Source — date unavailable — "
                "https://example.com/second"
            ),
        )


if __name__ == "__main__":
    unittest.main()


class PerLineCitationCoverageTests(unittest.TestCase):
    def test_every_factual_line_with_citation_passes(self):
        answer = (
            "Latest developments:\n"
            "- Project Alpha launched a program [1].\n"
            "- Project Beta announced an instrument [2].\n"
            "Together, these represent two developments [1][2]."
        )

        self.assertEqual(
            validate_web_citations(
                answer,
                web_evidence(),
            ),
            answer,
        )

    def test_uncited_factual_bullet_is_rejected(self):
        answer = (
            "Latest developments:\n"
            "- Project Alpha launched a program [1].\n"
            "- Project Beta announced an instrument."
        )

        with self.assertRaisesRegex(
            EvidenceFidelityError,
            "uncited factual lines: 3",
        ):
            validate_web_citations(
                answer,
                web_evidence(),
            )

    def test_uncited_conclusion_is_rejected(self):
        answer = (
            "Latest developments:\n"
            "- Project Alpha launched a program [1].\n"
            "- Project Beta announced an instrument [2].\n"
            "These developments show rapid progress."
        )

        with self.assertRaisesRegex(
            EvidenceFidelityError,
            "uncited factual lines: 4",
        ):
            validate_web_citations(
                answer,
                web_evidence(),
            )

    def test_markdown_heading_is_exempt(self):
        answer = (
            "### Latest developments\n"
            "- Project Alpha launched a program [1]."
        )

        self.assertEqual(
            validate_web_citations(
                answer,
                web_evidence(),
            ),
            answer,
        )

    def test_short_lead_in_ending_with_colon_is_exempt(self):
        answer = (
            "The supported developments are:\n"
            "- Project Alpha launched a program [1]."
        )

        self.assertEqual(
            validate_web_citations(
                answer,
                web_evidence(),
            ),
            answer,
        )

    def test_horizontal_rule_is_exempt(self):
        answer = (
            "### Latest developments\n"
            "---\n"
            "- Project Alpha launched a program [1]."
        )

        self.assertEqual(
            validate_web_citations(
                answer,
                web_evidence(),
            ),
            answer,
        )

    def test_bold_section_heading_is_exempt(self):
        answer = (
            "**Lunar exploration**\n"
            "- Project Alpha launched a program [1]."
        )

        self.assertEqual(
            validate_web_citations(
                answer,
                web_evidence(),
            ),
            answer,
        )


class UncitedLineRepairTests(unittest.TestCase):
    def test_removes_only_identified_uncited_lines(self):
        from app.agent_evidence_fidelity import (
            UncitedFactualLinesError,
            remove_uncited_factual_lines,
        )

        answer = (
            "Developments:\n"
            "1. Alpha launched a program [1].\n"
            "2. Beta announced an instrument [2].\n"
            "These developments show rapid progress."
        )

        error = UncitedFactualLinesError(
            (
                (
                    4,
                    "These developments show rapid progress.",
                ),
            )
        )

        repaired = remove_uncited_factual_lines(
            answer,
            error,
        )

        self.assertEqual(
            repaired,
            (
                "Developments:\n"
                "1. Alpha launched a program [1].\n"
                "2. Beta announced an instrument [2]."
            ),
        )

    def test_repaired_answer_passes_validation(self):
        from app.agent_evidence_fidelity import (
            UncitedFactualLinesError,
            remove_uncited_factual_lines,
        )

        answer = (
            "Developments:\n"
            "1. Alpha launched a program [1].\n"
            "2. Beta announced an instrument [2].\n"
            "These developments show rapid progress."
        )

        error = UncitedFactualLinesError(
            (
                (
                    4,
                    "These developments show rapid progress.",
                ),
            )
        )

        repaired = remove_uncited_factual_lines(
            answer,
            error,
        )

        self.assertEqual(
            validate_web_citations(
                repaired,
                web_evidence(),
            ),
            repaired,
        )

    def test_repair_rejects_empty_remaining_answer(self):
        from app.agent_evidence_fidelity import (
            UncitedFactualLinesError,
            remove_uncited_factual_lines,
        )

        answer = "Unsupported factual conclusion."

        error = UncitedFactualLinesError(
            (
                (
                    1,
                    "Unsupported factual conclusion.",
                ),
            )
        )

        with self.assertRaisesRegex(
            EvidenceFidelityError,
            "left no answer",
        ):
            remove_uncited_factual_lines(
                answer,
                error,
            )
