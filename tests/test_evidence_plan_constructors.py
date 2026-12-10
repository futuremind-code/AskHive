import unittest

from app.evidence_plan_constructors import plan_question
from app.evidence_planner import (
    EvidenceDepth,
    EvidenceKind,
    SynthesisMode,
)


class EvidencePlanConstructorTests(unittest.TestCase):
    def test_plans_live_witness_plus_protocol(self):
        question = (
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        plan = plan_question(question)

        self.assertIsNotNone(plan)
        self.assertEqual(
            plan.original_question,
            question,
        )
        self.assertTrue(plan.deterministic)

        self.assertEqual(
            tuple(
                need.need_id
                for need in plan.evidence_needs
            ),
            (
                "current_witness",
                "witness_protocol",
            ),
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
            plan.evidence_needs[1].topic,
            "witnesses",
        )

        self.assertEqual(
            plan.synthesis.mode,
            SynthesisMode.SUMMARY,
        )

    def test_plans_account_rc_state_plus_protocol(self):
        question = (
            "Does @futuremind currently have enough "
            "Resource Credits to keep using Hive, and "
            "what causes Resource Credits to recover?"
        )

        plan = plan_question(question)

        self.assertIsNotNone(plan)

        self.assertEqual(
            tuple(
                need.need_id
                for need in plan.evidence_needs
            ),
            (
                "account_rc",
                "rc_protocol",
            ),
        )

        account_need = plan.evidence_needs[0]
        protocol_need = plan.evidence_needs[1]

        self.assertEqual(
            account_need.kind,
            EvidenceKind.HIVE_LIVE,
        )
        self.assertEqual(
            account_need.account,
            "futuremind",
        )
        self.assertTrue(
            account_need.requires_current_state
        )

        self.assertEqual(
            protocol_need.kind,
            EvidenceKind.HIVE_PROTOCOL,
        )
        self.assertEqual(
            protocol_need.topic,
            "resource_credits",
        )

    def test_plans_deep_ollama_research(self):
        question = (
            "Research the latest Ollama release and explain "
            "the two most important changes using the release "
            "information itself rather than roundup articles."
        )

        plan = plan_question(question)

        self.assertIsNotNone(plan)
        self.assertEqual(
            len(plan.evidence_needs),
            1,
        )

        need = plan.evidence_needs[0]

        self.assertEqual(
            need.need_id,
            "ollama_release",
        )
        self.assertEqual(
            need.kind,
            EvidenceKind.WEB_RESEARCH,
        )
        self.assertEqual(
            need.depth,
            EvidenceDepth.EXTRACT,
        )
        self.assertEqual(
            need.query,
            (
                "site:github.com/ollama/ollama/releases "
                "Ollama release notes"
            ),
        )
        self.assertEqual(
            need.preferred_domains,
            ("github.com/ollama/ollama",),
        )
        self.assertTrue(
            need.requires_primary_sources
        )

    def test_plans_bounded_comment_themes(self):
        question = (
            "What has futuremind been talking "
            "to people about on Hive?"
        )

        plan = plan_question(question)

        self.assertIsNotNone(plan)
        self.assertEqual(
            len(plan.evidence_needs),
            1,
        )

        need = plan.evidence_needs[0]

        self.assertEqual(
            need.need_id,
            "recent_conversations",
        )
        self.assertEqual(
            need.kind,
            EvidenceKind.HIVE_CONTENT,
        )
        self.assertEqual(
            need.account,
            "futuremind",
        )
        self.assertEqual(
            need.depth,
            EvidenceDepth.DIRECT,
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

    def test_plans_mixed_hive_rc_and_ethereum_research(self):
        question = (
            "Compare Hive's Resource Credit model with how "
            "another current blockchain handles transaction "
            "access. Clearly separate Hive protocol facts "
            "from external research."
        )

        plan = plan_question(question)

        self.assertIsNotNone(plan)

        self.assertEqual(
            tuple(
                need.need_id
                for need in plan.evidence_needs
            ),
            (
                "hive_rc_protocol",
                "ethereum_access",
            ),
        )

        hive_need = plan.evidence_needs[0]
        web_need = plan.evidence_needs[1]

        self.assertEqual(
            hive_need.kind,
            EvidenceKind.HIVE_PROTOCOL,
        )
        self.assertEqual(
            hive_need.topic,
            "resource_credits",
        )

        self.assertEqual(
            web_need.kind,
            EvidenceKind.WEB_RESEARCH,
        )
        self.assertEqual(
            web_need.depth,
            EvidenceDepth.EXTRACT,
        )
        self.assertEqual(
            web_need.query,
            "site:ethereum.org transaction fees gas",
        )
        self.assertTrue(
            web_need.requires_primary_sources
        )

        self.assertEqual(
            plan.synthesis.mode,
            SynthesisMode.COMPARISON,
        )
        self.assertTrue(
            plan.synthesis.require_visible_source_separation
        )


class EvidencePlanConstructorSafetyTests(unittest.TestCase):
    def test_unrecognized_question_has_no_plan(self):
        self.assertIsNone(
            plan_question(
                "What's your favorite science fiction movie?"
            )
        )

    def test_non_string_has_no_plan(self):
        self.assertIsNone(
            plan_question(None)
        )

    def test_empty_question_has_no_plan(self):
        self.assertIsNone(
            plan_question("   ")
        )

    def test_plain_rc_protocol_question_is_not_compound_plan(self):
        plan = plan_question(
            "How do Hive Resource Credits work?"
        )

        self.assertIsNone(plan)

    def test_plain_web_question_is_not_deep_research_plan(self):
        plan = plan_question(
            "What is Ollama?"
        )

        self.assertIsNone(plan)


if __name__ == "__main__":
    unittest.main()


class MixedCurrentWitnessOverviewPlanTests(unittest.TestCase):
    def test_plans_current_witness_overview_as_live_list_plus_protocol(self):
        question = (
            "tell me about the witnesses on hive currently"
        )

        plan = plan_question(question)

        self.assertIsNotNone(plan)

        self.assertEqual(
            plan.original_question,
            question,
        )

        self.assertEqual(
            len(plan.evidence_needs),
            2,
        )

        self.assertEqual(
            tuple(
                need.need_id
                for need in plan.evidence_needs
            ),
            (
                "active_witnesses",
                "witness_protocol",
            ),
        )

        live_need = plan.evidence_needs[0]
        protocol_need = plan.evidence_needs[1]

        self.assertEqual(
            live_need.kind,
            EvidenceKind.HIVE_LIVE,
        )
        self.assertEqual(
            live_need.subject,
            "current active Hive witnesses",
        )
        self.assertTrue(
            live_need.requires_current_state
        )
        self.assertEqual(
            live_need.depth,
            EvidenceDepth.DIRECT,
        )

        self.assertEqual(
            protocol_need.kind,
            EvidenceKind.HIVE_PROTOCOL,
        )
        self.assertEqual(
            protocol_need.subject,
            "Hive witness protocol",
        )
        self.assertEqual(
            protocol_need.topic,
            "witnesses",
        )

        self.assertEqual(
            plan.synthesis.mode,
            SynthesisMode.SUMMARY,
        )
        self.assertEqual(
            plan.synthesis.need_ids,
            (
                "active_witnesses",
                "witness_protocol",
            ),
        )
        self.assertTrue(
            plan.synthesis.preserve_provenance
        )
