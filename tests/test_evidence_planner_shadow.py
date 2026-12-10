import unittest

from app.compound_intent import (
    CompoundIntent,
    detect_compound_intent,
)
from app.evidence_plan_constructors import (
    plan_question,
)
from app.evidence_planner import (
    EvidenceDepth,
    EvidenceKind,
    SynthesisMode,
)


def planner_signature(plan):
    if plan is None:
        return None

    return {
        "kinds": tuple(
            need.kind
            for need in plan.evidence_needs
        ),
        "need_ids": tuple(
            need.need_id
            for need in plan.evidence_needs
        ),
        "accounts": tuple(
            need.account
            for need in plan.evidence_needs
        ),
        "topics": tuple(
            need.topic
            for need in plan.evidence_needs
        ),
        "depths": tuple(
            need.depth
            for need in plan.evidence_needs
        ),
        "current_state": tuple(
            need.requires_current_state
            for need in plan.evidence_needs
        ),
        "primary_sources": tuple(
            need.requires_primary_sources
            for need in plan.evidence_needs
        ),
        "synthesis_mode": plan.synthesis.mode,
        "preserve_provenance": (
            plan.synthesis.preserve_provenance
        ),
        "visible_source_separation": (
            plan.synthesis
            .require_visible_source_separation
        ),
        "bounded_language": (
            plan.synthesis.require_bounded_language
        ),
    }


class V2ShadowEquivalenceTests(unittest.TestCase):
    def test_witness_compound_matches_production_intent(self):
        question = (
            "Who is producing Hive blocks right now, "
            "and what does a witness do?"
        )

        production = detect_compound_intent(
            question
        )
        plan = plan_question(question)
        shadow = planner_signature(plan)

        self.assertEqual(
            production,
            CompoundIntent.LIVE_WITNESS_AND_PROTOCOL,
        )

        self.assertEqual(
            shadow["kinds"],
            (
                EvidenceKind.HIVE_LIVE,
                EvidenceKind.HIVE_PROTOCOL,
            ),
        )
        self.assertEqual(
            shadow["topics"],
            (
                None,
                "witnesses",
            ),
        )
        self.assertEqual(
            shadow["current_state"],
            (
                True,
                False,
            ),
        )
        self.assertEqual(
            shadow["synthesis_mode"],
            SynthesisMode.SUMMARY,
        )

    def test_account_rc_compound_matches_production_intent(self):
        question = (
            "Does @futuremind currently have enough "
            "Resource Credits to keep using Hive, and "
            "what causes Resource Credits to recover?"
        )

        production = detect_compound_intent(
            question
        )
        plan = plan_question(question)
        shadow = planner_signature(plan)

        self.assertEqual(
            production,
            CompoundIntent.LIVE_ACCOUNT_RC_AND_PROTOCOL,
        )

        self.assertEqual(
            shadow["kinds"],
            (
                EvidenceKind.HIVE_LIVE,
                EvidenceKind.HIVE_PROTOCOL,
            ),
        )
        self.assertEqual(
            shadow["accounts"],
            (
                "futuremind",
                None,
            ),
        )
        self.assertEqual(
            shadow["topics"],
            (
                None,
                "resource_credits",
            ),
        )
        self.assertEqual(
            shadow["current_state"],
            (
                True,
                False,
            ),
        )

    def test_deep_ollama_research_matches_query_contract(self):
        from app.agent_graph import (
            build_web_search_query,
            requires_deep_web_research,
        )

        question = (
            "Research the latest Ollama release and explain "
            "the two most important changes using the release "
            "information itself rather than roundup articles."
        )

        plan = plan_question(question)
        shadow = planner_signature(plan)

        self.assertTrue(
            requires_deep_web_research(question)
        )
        self.assertEqual(
            build_web_search_query(question),
            plan.evidence_needs[0].query,
        )

        self.assertEqual(
            shadow["kinds"],
            (EvidenceKind.WEB_RESEARCH,),
        )
        self.assertEqual(
            shadow["depths"],
            (EvidenceDepth.EXTRACT,),
        )
        self.assertEqual(
            shadow["primary_sources"],
            (True,),
        )
        self.assertEqual(
            shadow["synthesis_mode"],
            SynthesisMode.SUMMARY,
        )

    def test_comment_theme_plan_matches_production_contract(self):
        from app.account_resolver import (
            detect_bare_account_candidate,
        )
        from app.comment_theme_summary import (
            is_comment_theme_summary_request,
        )
        from app.main import (
            is_account_comment_request,
        )

        question = (
            "What has futuremind been talking "
            "to people about on Hive?"
        )

        account = detect_bare_account_candidate(
            question
        )

        self.assertEqual(
            account,
            "futuremind",
        )
        self.assertTrue(
            is_account_comment_request(
                question,
                account,
            )
        )
        self.assertTrue(
            is_comment_theme_summary_request(
                question
            )
        )

        plan = plan_question(question)
        shadow = planner_signature(plan)

        self.assertEqual(
            shadow["kinds"],
            (EvidenceKind.HIVE_CONTENT,),
        )
        self.assertEqual(
            shadow["accounts"],
            ("futuremind",),
        )
        self.assertEqual(
            shadow["depths"],
            (EvidenceDepth.DIRECT,),
        )
        self.assertEqual(
            shadow["synthesis_mode"],
            SynthesisMode.THEMATIC,
        )
        self.assertTrue(
            shadow["bounded_language"]
        )

    def test_mixed_rc_web_plan_matches_production_intent(self):
        from app.agent_graph import (
            build_web_search_query,
        )

        question = (
            "Compare Hive's Resource Credit model with how "
            "another current blockchain handles transaction "
            "access. Clearly separate Hive protocol facts "
            "from external research."
        )

        production = detect_compound_intent(
            question
        )
        plan = plan_question(question)
        shadow = planner_signature(plan)

        self.assertEqual(
            production,
            CompoundIntent.HIVE_RC_AND_WEB_COMPARISON,
        )

        self.assertEqual(
            shadow["kinds"],
            (
                EvidenceKind.HIVE_PROTOCOL,
                EvidenceKind.WEB_RESEARCH,
            ),
        )
        self.assertEqual(
            shadow["topics"],
            (
                "resource_credits",
                None,
            ),
        )
        self.assertEqual(
            shadow["depths"],
            (
                EvidenceDepth.DIRECT,
                EvidenceDepth.EXTRACT,
            ),
        )
        self.assertTrue(
            shadow["visible_source_separation"]
        )
        self.assertEqual(
            shadow["synthesis_mode"],
            SynthesisMode.COMPARISON,
        )

        external_question = (
            "Research Ethereum's transaction fee and gas "
            "model using official ethereum.org documentation. "
            "Inspect the source material itself and explain "
            "how transaction access is paid for."
        )

        self.assertEqual(
            build_web_search_query(
                external_question
            ),
            plan.evidence_needs[1].query,
        )


class ShadowSafetyTests(unittest.TestCase):
    def test_conversation_does_not_get_evidence_plan(self):
        question = (
            "What's your favorite science fiction movie?"
        )

        self.assertIsNone(
            plan_question(question)
        )
        self.assertIsNone(
            detect_compound_intent(question)
        )

    def test_plain_rc_question_is_not_promoted_to_compound(self):
        question = (
            "How do Hive Resource Credits work?"
        )

        self.assertIsNone(
            plan_question(question)
        )
        self.assertIsNone(
            detect_compound_intent(question)
        )

    def test_plain_ollama_lookup_is_not_promoted_to_deep_research(self):
        from app.agent_graph import (
            requires_deep_web_research,
        )

        question = "What is Ollama?"

        self.assertIsNone(
            plan_question(question)
        )
        self.assertFalse(
            requires_deep_web_research(question)
        )


if __name__ == "__main__":
    unittest.main()
