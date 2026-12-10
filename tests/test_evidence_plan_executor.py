import unittest

from app.evidence_plan_executor import (
    EvidenceExecutionError,
    execute_evidence_need,
)
from app.evidence_planner import (
    EvidenceBundle,
    EvidenceKind,
    EvidenceNeed,
    EvidenceScope,
)


class StrictWitnessExecutorDispatchTests(unittest.TestCase):
    def test_dispatches_current_witness_need(self):
        calls = []

        def current_witness_executor(need):
            calls.append(
                ("current_witness", need.need_id)
            )

            return EvidenceBundle(
                need_id=need.need_id,
                kind=need.kind,
                source="Hive blockchain public API",
                retrieval_type="live_witness_state",
                grounded=True,
                scope=EvidenceScope.EXACT,
                tools_used=(
                    "get_current_witness",
                ),
                evidence={
                    "witness": "example-witness",
                },
            )

        def witness_protocol_executor(need):
            self.fail(
                "Protocol executor must not run "
                "for current witness need."
            )

        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current Hive block producer",
            requires_current_state=True,
        )

        bundle = execute_evidence_need(
            need,
            current_witness_executor=(
                current_witness_executor
            ),
            witness_protocol_executor=(
                witness_protocol_executor
            ),
        )

        self.assertEqual(
            calls,
            [
                (
                    "current_witness",
                    "current_witness",
                )
            ],
        )
        self.assertEqual(
            bundle.need_id,
            "current_witness",
        )
        self.assertEqual(
            bundle.kind,
            EvidenceKind.HIVE_LIVE,
        )
        self.assertEqual(
            bundle.scope,
            EvidenceScope.EXACT,
        )

    def test_dispatches_witness_protocol_need(self):
        calls = []

        def current_witness_executor(need):
            self.fail(
                "Live executor must not run "
                "for witness protocol need."
            )

        def witness_protocol_executor(need):
            calls.append(
                ("witness_protocol", need.need_id)
            )

            return EvidenceBundle(
                need_id=need.need_id,
                kind=need.kind,
                source="Reviewed Hive protocol evidence",
                retrieval_type=(
                    "protocol_evidence_contract"
                ),
                grounded=True,
                scope=EvidenceScope.STATIC_CONTRACT,
                topic="witnesses",
                tools_used=(
                    "get_hive_protocol_facts",
                ),
                evidence={
                    "topic": "witnesses",
                    "facts": [
                        "Example reviewed witness fact.",
                    ],
                },
            )

        need = EvidenceNeed(
            need_id="witness_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Hive witness protocol",
            topic="witnesses",
        )

        bundle = execute_evidence_need(
            need,
            current_witness_executor=(
                current_witness_executor
            ),
            witness_protocol_executor=(
                witness_protocol_executor
            ),
        )

        self.assertEqual(
            calls,
            [
                (
                    "witness_protocol",
                    "witness_protocol",
                )
            ],
        )
        self.assertEqual(
            bundle.need_id,
            "witness_protocol",
        )
        self.assertEqual(
            bundle.kind,
            EvidenceKind.HIVE_PROTOCOL,
        )
        self.assertEqual(
            bundle.scope,
            EvidenceScope.STATIC_CONTRACT,
        )

    def test_rejects_other_hive_live_need(self):
        need = EvidenceNeed(
            need_id="account_rc",
            kind=EvidenceKind.HIVE_LIVE,
            subject="Resource Credit state",
            account="futuremind",
            requires_current_state=True,
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
            )

    def test_rejects_other_hive_protocol_need(self):
        need = EvidenceNeed(
            need_id="rc_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Resource Credit regeneration",
            topic="resource_credits",
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
            )

    def test_rejects_web_research_need(self):
        need = EvidenceNeed(
            need_id="external",
            kind=EvidenceKind.WEB_RESEARCH,
            subject="External research",
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
            )

    def test_rejects_kind_id_mismatch(self):
        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Incorrectly typed witness need",
            topic="witnesses",
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
            )


class ExecutorResultValidationTests(unittest.TestCase):
    def test_rejects_non_bundle_result(self):
        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current Hive block producer",
            requires_current_state=True,
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=(
                    lambda need: {
                        "witness": "wrong-contract"
                    }
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
            )

    def test_rejects_bundle_with_wrong_need_id(self):
        need = EvidenceNeed(
            need_id="current_witness",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current Hive block producer",
            requires_current_state=True,
        )

        def executor(need):
            return EvidenceBundle(
                need_id="wrong_need",
                kind=EvidenceKind.HIVE_LIVE,
                source="Hive API",
                retrieval_type="live_witness_state",
                scope=EvidenceScope.EXACT,
                evidence={},
            )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=executor,
                witness_protocol_executor=(
                    lambda need: None
                ),
            )

    def test_rejects_bundle_with_wrong_kind(self):
        need = EvidenceNeed(
            need_id="witness_protocol",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Hive witness protocol",
            topic="witnesses",
        )

        def executor(need):
            return EvidenceBundle(
                need_id="witness_protocol",
                kind=EvidenceKind.HIVE_LIVE,
                source="Wrong source",
                retrieval_type="wrong",
                scope=EvidenceScope.EXACT,
                evidence={},
            )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=executor,
            )


if __name__ == "__main__":
    unittest.main()


class QuestionPlanExecutionTests(unittest.TestCase):
    def witness_plan(self):
        from app.evidence_planner import (
            QuestionPlan,
            SynthesisMode,
            SynthesisPlan,
        )

        return QuestionPlan(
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
            ),
        )

    def executors(self, calls):
        def current_witness_executor(need):
            calls.append(need.need_id)

            return EvidenceBundle(
                need_id=need.need_id,
                kind=need.kind,
                source="Hive blockchain public API",
                retrieval_type="live_witness_state",
                grounded=True,
                scope=EvidenceScope.EXACT,
                tools_used=("get_current_witness",),
                evidence={
                    "witness": "example-witness",
                },
            )

        def witness_protocol_executor(need):
            calls.append(need.need_id)

            return EvidenceBundle(
                need_id=need.need_id,
                kind=need.kind,
                source="Reviewed Hive protocol evidence",
                retrieval_type=(
                    "protocol_evidence_contract"
                ),
                grounded=True,
                scope=EvidenceScope.STATIC_CONTRACT,
                topic="witnesses",
                tools_used=(
                    "get_hive_protocol_facts",
                ),
                evidence={
                    "topic": "witnesses",
                    "facts": [
                        "Example reviewed witness fact.",
                    ],
                },
            )

        return (
            current_witness_executor,
            witness_protocol_executor,
        )

    def test_executes_needs_in_plan_order(self):
        from app.evidence_plan_executor import (
            execute_question_plan,
        )

        calls = []
        live_executor, protocol_executor = (
            self.executors(calls)
        )

        bundles = execute_question_plan(
            self.witness_plan(),
            current_witness_executor=live_executor,
            witness_protocol_executor=protocol_executor,
        )

        self.assertEqual(
            calls,
            [
                "current_witness",
                "witness_protocol",
            ],
        )

        self.assertEqual(
            tuple(
                bundle.need_id
                for bundle in bundles
            ),
            (
                "current_witness",
                "witness_protocol",
            ),
        )

    def test_returns_tuple_of_bundles(self):
        from app.evidence_plan_executor import (
            execute_question_plan,
        )

        calls = []
        live_executor, protocol_executor = (
            self.executors(calls)
        )

        bundles = execute_question_plan(
            self.witness_plan(),
            current_witness_executor=live_executor,
            witness_protocol_executor=protocol_executor,
        )

        self.assertIsInstance(
            bundles,
            tuple,
        )
        self.assertEqual(
            len(bundles),
            2,
        )
        self.assertTrue(
            all(
                isinstance(
                    bundle,
                    EvidenceBundle,
                )
                for bundle in bundles
            )
        )

    def test_result_preserves_plan_kind_order(self):
        from app.evidence_plan_executor import (
            execute_question_plan,
        )

        calls = []
        live_executor, protocol_executor = (
            self.executors(calls)
        )

        bundles = execute_question_plan(
            self.witness_plan(),
            current_witness_executor=live_executor,
            witness_protocol_executor=protocol_executor,
        )

        self.assertEqual(
            tuple(
                bundle.kind
                for bundle in bundles
            ),
            (
                EvidenceKind.HIVE_LIVE,
                EvidenceKind.HIVE_PROTOCOL,
            ),
        )

    def test_failure_stops_remaining_execution(self):
        from app.evidence_plan_executor import (
            execute_question_plan,
        )

        calls = []

        def broken_live_executor(need):
            calls.append(need.need_id)

            raise EvidenceExecutionError(
                "Witness retrieval failed."
            )

        def protocol_executor(need):
            calls.append(need.need_id)

            self.fail(
                "Execution must stop after "
                "the first failed need."
            )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_question_plan(
                self.witness_plan(),
                current_witness_executor=(
                    broken_live_executor
                ),
                witness_protocol_executor=(
                    protocol_executor
                ),
            )

        self.assertEqual(
            calls,
            ["current_witness"],
        )

    def test_unsupported_need_fails_whole_plan(self):
        from app.evidence_plan_executor import (
            execute_question_plan,
        )
        from app.evidence_planner import (
            QuestionPlan,
            SynthesisMode,
            SynthesisPlan,
        )

        plan = QuestionPlan(
            original_question="Unsupported plan.",
            evidence_needs=(
                EvidenceNeed(
                    need_id="external",
                    kind=EvidenceKind.WEB_RESEARCH,
                    subject="External research",
                ),
            ),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.SUMMARY,
                need_ids=("external",),
            ),
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_question_plan(
                plan,
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
            )

    def test_rejects_non_question_plan(self):
        from app.evidence_plan_executor import (
            execute_question_plan,
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_question_plan(
                {"not": "a plan"},
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
            )

    def test_empty_direct_plan_returns_empty_tuple(self):
        from app.evidence_plan_executor import (
            execute_question_plan,
        )
        from app.evidence_planner import (
            QuestionPlan,
            SynthesisMode,
            SynthesisPlan,
        )

        plan = QuestionPlan(
            original_question="Tell me a joke.",
            evidence_needs=(),
            synthesis=SynthesisPlan(
                mode=SynthesisMode.DIRECT,
                need_ids=(),
            ),
        )

        bundles = execute_question_plan(
            plan,
            current_witness_executor=(
                lambda need: self.fail(
                    "No executor should be called."
                )
            ),
            witness_protocol_executor=(
                lambda need: self.fail(
                    "No executor should be called."
                )
            ),
        )

        self.assertEqual(
            bundles,
            (),
        )


class ActiveWitnessExecutorDispatchTests(unittest.TestCase):
    def test_dispatches_active_witnesses_need(self):
        calls = []

        def active_witnesses_executor(need):
            calls.append(need.need_id)

            return EvidenceBundle(
                need_id=need.need_id,
                kind=need.kind,
                source="Hive blockchain public API",
                retrieval_type="witness_state",
                grounded=True,
                scope=EvidenceScope.EXACT,
                tools_used=(
                    "get_current_hive_witness_state",
                ),
                evidence={
                    "dynamic_global_properties": {
                        "current_witness": "alice",
                    },
                    "active_witnesses": [
                        "alice",
                        "bob",
                        "carol",
                    ],
                },
            )

        need = EvidenceNeed(
            need_id="active_witnesses",
            kind=EvidenceKind.HIVE_LIVE,
            subject="current active Hive witnesses",
            requires_current_state=True,
        )

        bundle = execute_evidence_need(
            need,
            current_witness_executor=(
                lambda need: self.fail(
                    "Current-witness executor must "
                    "not handle active-witness list."
                )
            ),
            witness_protocol_executor=(
                lambda need: self.fail(
                    "Protocol executor must not run."
                )
            ),
            active_witnesses_executor=(
                active_witnesses_executor
            ),
        )

        self.assertEqual(
            calls,
            ["active_witnesses"],
        )
        self.assertEqual(
            bundle.need_id,
            "active_witnesses",
        )
        self.assertEqual(
            bundle.kind,
            EvidenceKind.HIVE_LIVE,
        )

    def test_active_witnesses_wrong_kind_is_rejected(self):
        need = EvidenceNeed(
            need_id="active_witnesses",
            kind=EvidenceKind.HIVE_PROTOCOL,
            subject="Incorrect active witnesses",
            topic="witnesses",
        )

        with self.assertRaises(
            EvidenceExecutionError
        ):
            execute_evidence_need(
                need,
                current_witness_executor=(
                    lambda need: None
                ),
                witness_protocol_executor=(
                    lambda need: None
                ),
                active_witnesses_executor=(
                    lambda need: None
                ),
            )
