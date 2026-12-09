import os
import tempfile
import unittest

from app.question_gate import QuestionGate


class QuestionGateTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.lock_path = os.path.join(
            self.temp_directory.name,
            "question.lock",
        )

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_first_question_acquires_gate(self):
        gate = QuestionGate(self.lock_path)

        lease = gate.acquire()

        self.assertIsNotNone(lease)
        gate.release(lease)

    def test_second_question_is_rejected_while_first_is_active(self):
        first_gate = QuestionGate(self.lock_path)
        second_gate = QuestionGate(self.lock_path)

        first_lease = first_gate.acquire()

        try:
            second_lease = second_gate.acquire()
            self.assertIsNone(second_lease)
        finally:
            first_gate.release(first_lease)

    def test_gate_becomes_available_after_release(self):
        first_gate = QuestionGate(self.lock_path)
        second_gate = QuestionGate(self.lock_path)

        first_lease = first_gate.acquire()
        first_gate.release(first_lease)

        second_lease = second_gate.acquire()

        self.assertIsNotNone(second_lease)
        second_gate.release(second_lease)

    def test_release_accepts_none(self):
        QuestionGate.release(None)


if __name__ == "__main__":
    unittest.main()
