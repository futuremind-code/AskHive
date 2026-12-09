"""Cross-process single-question processing gate for Ask Hive."""

import fcntl
import os
from pathlib import Path


DEFAULT_LOCK_PATH = os.environ.get(
    "ASKHIVE_QUESTION_LOCK",
    "/tmp/askhive-question.lock",
)


class QuestionGate:
    """
    Allow only one active Ask Hive question across all local processes.

    Each acquisition opens the same lock file and attempts a non-blocking
    exclusive flock. The returned file descriptor owns the lock until release.
    """

    def __init__(self, path=DEFAULT_LOCK_PATH):
        self.path = Path(path)

    def acquire(self):
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        descriptor = os.open(
            self.path,
            os.O_CREAT | os.O_RDWR,
            0o600,
        )

        try:
            fcntl.flock(
                descriptor,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            os.close(descriptor)
            return None

        return descriptor

    @staticmethod
    def release(descriptor):
        if descriptor is None:
            return

        try:
            fcntl.flock(
                descriptor,
                fcntl.LOCK_UN,
            )
        finally:
            os.close(descriptor)


question_gate = QuestionGate()
