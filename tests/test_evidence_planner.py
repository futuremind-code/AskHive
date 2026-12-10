import unittest

from app.evidence_planner import (
    EvidenceBundle,
    EvidenceDepth,
    EvidenceKind,
    EvidenceNeed,
    EvidenceScope,
    QuestionPlan,
    SynthesisMode,
    SynthesisPlan,
)


class EvidencePlannerV2ContractTests(unittest.TestCase):
    def test_models_live_witness_plus_protocol(self):
        plan = QuestionPlan(
            original_question=(
                "Who is producing Hive blocks right now, "
                "and what does a witness do?"
            ),
            evidence_needs=(
                EvidenceNeed(
                    need_id="current_witness",
                    kind=EvidenceKind.HIVE_LIVE,
                    subject="current Hive block producer",
                    requires_current_state=True,
                ),
                EvidenceNeed(
                    need_id="witness_protocol",
                    kind=EvidenceKind.HIVE_PROTOCOL,
                    subject="Hive witness protocol",
                    topic="witnesses",
                ),
            ),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.SUMMARY,
                need_ids=(
                    "current_witness",
                    "witness_protocol",
                ),
                preserve_provenance=True,
            ),
        )

        self.assertEqual(
            len(plan.evidence_needs),
            2,
        )
        self.assertEqual(
            plan.evidence_needs[0].kind,
            EvidenceKind.HIVE_LIVE,
        )
        self.assertTrue(
            plan.evidence_needs[0].requires_current_state
        )
        self.assertEqual(
            plan.evidence_needs[1].kind,
            EvidenceKind.HIVE_PROTOCOL,
        )
        self.assertEqual(
            plan.synthesis.need_ids,
            (
                "current_witness",
                "witness_protocol",
            ),
        )

    def test_models_account_rc_state_plus_protocol(self):
        plan = QuestionPlan(
            original_question=(
                "Does @futuremind currently have enough "
                "Resource Credits to keep using Hive, and "
                "what causes Resource Credits to recover?"
            ),
            evidence_needs=(
                EvidenceNeed(
                    need_id="account_rc",
                    kind=EvidenceKind.HIVE_LIVE,
                    subject="Resource Credit state",
                    account="futuremind",
                    requires_current_state=True,
                ),
                EvidenceNeed(
                    need_id="rc_protocol",
                    kind=EvidenceKind.HIVE_PROTOCOL,
                    subject="Resource Credit regeneration",
                    topic="resource_credits",
                ),
            ),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.SUMMARY,
                need_ids=(
                    "account_rc",
                    "rc_protocol",
                ),
                preserve_provenance=True,
            ),
        )

        account_need = plan.evidence_needs[0]
        protocol_need = plan.evidence_needs[1]

        self.assertEqual(
            account_need.account,
            "futuremind",
        )
        self.assertTrue(
            account_need.requires_current_state
        )
        self.assertEqual(
            protocol_need.topic,
            "resource_credits",
        )
        self.assertNotEqual(
            account_need.kind,
            protocol_need.kind,
        )

    def test_models_deep_ollama_primary_source_research(self):
        plan = QuestionPlan(
            original_question=(
                "Research the latest Ollama release and explain "
                "the two most important changes using the release "
                "information itself rather than roundup articles."
            ),
            evidence_needs=(
                EvidenceNeed(
                    need_id="ollama_release",
                    kind=EvidenceKind.WEB_RESEARCH,
                    subject="latest Ollama release",
                    query=(
                        "site:github.com/ollama/ollama/releases "
                        "Ollama release notes"
                    ),
                    depth=EvidenceDepth.EXTRACT,
                    preferred_domains=(
                        "github.com/ollama/ollama",
                    ),
                    requires_primary_sources=True,
                ),
            ),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.SUMMARY,
                need_ids=("ollama_release",),
                preserve_provenance=True,
            ),
        )

        need = plan.evidence_needs[0]

        self.assertEqual(
            need.kind,
            EvidenceKind.WEB_RESEARCH,
        )
        self.assertEqual(
            need.depth,
            EvidenceDepth.EXTRACT,
        )
        self.assertTrue(
            need.requires_primary_sources
        )
        self.assertEqual(
            need.preferred_domains,
            ("github.com/ollama/ollama",),
        )

    def test_models_bounded_comment_theme_summary(self):
        need = EvidenceNeed(
            need_id="recent_conversations",
            kind=EvidenceKind.HIVE_CONTENT,
            subject="recent authored comments",
            account="futuremind",
            depth=EvidenceDepth.DIRECT,
        )

        bundle = EvidenceBundle(
            need_id="recent_conversations",
            kind=EvidenceKind.HIVE_CONTENT,
            source="Hive blockchain public API",
            retrieval_type="account_comments",
            grounded=True,
            scope=EvidenceScope.BOUNDED_SAMPLE,
            account="futuremind",
            tools_used=(
                "get_hive_account_comments",
            ),
            evidence={
                "comments": [
                    {
                        "body_excerpt": (
                            "Example supported comment."
                        ),
                    }
                ],
            },
            limitations=(
                "Recent bounded sample only.",
                (
                    "Does not represent complete "
                    "comment history."
                ),
            ),
        )

        plan = QuestionPlan(
            original_question=(
                "What has futuremind been talking "
                "to people about on Hive?"
            ),
            evidence_needs=(need,),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.THEMATIC,
                need_ids=(
                    "recent_conversations",
                ),
                preserve_provenance=True,
                require_bounded_language=True,
                allow_model_synthesis=True,
                fallback_to_deterministic=True,
            ),
        )

        self.assertEqual(
            bundle.scope,
            EvidenceScope.BOUNDED_SAMPLE,
        )
        self.assertEqual(
            bundle.account,
            "futuremind",
        )
        self.assertEqual(
            plan.synthesis.mode,
            SynthesisMode.THEMATIC,
        )
        self.assertTrue(
            plan.synthesis.require_bounded_language
        )
        self.assertTrue(
            plan.synthesis.fallback_to_deterministic
        )

    def test_models_mixed_hive_rc_and_ethereum_research(self):
        plan = QuestionPlan(
            original_question=(
                "Compare Hive's Resource Credit model with "
                "how another current blockchain handles "
                "transaction access. Clearly separate Hive "
                "protocol facts from external research."
            ),
            evidence_needs=(
                EvidenceNeed(
                    need_id="hive_rc_protocol",
                    kind=EvidenceKind.HIVE_PROTOCOL,
                    subject=(
                        "Hive Resource Credit "
                        "transaction access"
                    ),
                    topic="resource_credits",
                ),
                EvidenceNeed(
                    need_id="ethereum_access",
                    kind=EvidenceKind.WEB_RESEARCH,
                    subject="Ethereum transaction access",
                    query=(
                        "site:ethereum.org "
                        "transaction fees gas"
                    ),
                    depth=EvidenceDepth.EXTRACT,
                    preferred_domains=(
                        "ethereum.org",
                    ),
                    requires_primary_sources=True,
                ),
            ),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.COMPARISON,
                need_ids=(
                    "hive_rc_protocol",
                    "ethereum_access",
                ),
                preserve_provenance=True,
                require_visible_source_separation=True,
            ),
        )

        self.assertEqual(
            len(plan.evidence_needs),
            2,
        )
        self.assertEqual(
            {
                need.kind
                for need in plan.evidence_needs
            },
            {
                EvidenceKind.HIVE_PROTOCOL,
                EvidenceKind.WEB_RESEARCH,
            },
        )
        self.assertEqual(
            plan.synthesis.mode,
            SynthesisMode.COMPARISON,
        )
        self.assertTrue(
            plan.synthesis.preserve_provenance
        )
        self.assertTrue(
            plan.synthesis.require_visible_source_separation
        )
        self.assertEqual(
            plan.synthesis.need_ids,
            (
                "hive_rc_protocol",
                "ethereum_access",
            ),
        )


if __name__ == "__main__":
    unittest.main()


class EvidencePlannerInvariantTests(unittest.TestCase):
    def test_duplicate_need_ids_are_rejected(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            QuestionPlan(
                original_question="Compare two evidence needs.",
                evidence_needs=(
                    EvidenceNeed(
                        need_id="duplicate",
                        kind=EvidenceKind.HIVE_PROTOCOL,
                        subject="Hive protocol",
                    ),
                    EvidenceNeed(
                        need_id="duplicate",
                        kind=EvidenceKind.WEB_RESEARCH,
                        subject="External research",
                    ),
                ),
                synthesis=SynthesisPlan(
                    mode=SynthesisMode.COMPARISON,
                    need_ids=("duplicate",),
                ),
            )

    def test_unknown_synthesis_need_id_is_rejected(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            QuestionPlan(
                original_question="Summarize Hive evidence.",
                evidence_needs=(
                    EvidenceNeed(
                        need_id="real_need",
                        kind=EvidenceKind.HIVE_PROTOCOL,
                        subject="Hive protocol",
                    ),
                ),
                synthesis=SynthesisPlan(
                    mode=SynthesisMode.SUMMARY,
                    need_ids=("missing_need",),
                ),
            )

    def test_unused_evidence_need_is_rejected(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            QuestionPlan(
                original_question="Use all retrieved evidence.",
                evidence_needs=(
                    EvidenceNeed(
                        need_id="used",
                        kind=EvidenceKind.HIVE_PROTOCOL,
                        subject="Hive protocol",
                    ),
                    EvidenceNeed(
                        need_id="unused",
                        kind=EvidenceKind.WEB_RESEARCH,
                        subject="External evidence",
                    ),
                ),
                synthesis=SynthesisPlan(
                    mode=SynthesisMode.SUMMARY,
                    need_ids=("used",),
                ),
            )

    def test_visible_source_separation_requires_multiple_needs(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            QuestionPlan(
                original_question="Research one source.",
                evidence_needs=(
                    EvidenceNeed(
                        need_id="only_need",
                        kind=EvidenceKind.WEB_RESEARCH,
                        subject="One research need",
                    ),
                ),
                synthesis=SynthesisPlan(
                    mode=SynthesisMode.SUMMARY,
                    need_ids=("only_need",),
                    require_visible_source_separation=True,
                ),
            )

    def test_empty_direct_plan_is_valid(self):
        plan = QuestionPlan(
            original_question="Tell me a joke.",
            evidence_needs=(),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.DIRECT,
                need_ids=(),
                allow_model_synthesis=True,
            ),
        )

        self.assertEqual(plan.evidence_needs, ())
        self.assertEqual(
            plan.synthesis.mode,
            SynthesisMode.DIRECT,
        )

    def test_empty_evidence_comparison_is_rejected(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            QuestionPlan(
                original_question="Compare things.",
                evidence_needs=(),
                synthesis=SynthesisPlan(
                    mode=SynthesisMode.COMPARISON,
                    need_ids=(),
                ),
            )


class EvidencePlannerSynthesisInvariantTests(unittest.TestCase):
    def test_duplicate_synthesis_need_ids_are_rejected(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            QuestionPlan(
                original_question="Summarize one evidence need.",
                evidence_needs=(
                    EvidenceNeed(
                        need_id="one_need",
                        kind=EvidenceKind.HIVE_PROTOCOL,
                        subject="Hive protocol",
                    ),
                ),
                synthesis=SynthesisPlan(
                    mode=SynthesisMode.SUMMARY,
                    need_ids=(
                        "one_need",
                        "one_need",
                    ),
                ),
            )
