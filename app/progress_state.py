import re
import threading
import time


_PROGRESS_ID = re.compile(r"^[a-zA-Z0-9_-]{16,128}$")


class ProgressStore:
    def __init__(
        self,
        ttl_seconds=300,
        max_entries=1000,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._states = {}
        self._lock = threading.Lock()

    def _validate_id(self, progress_id):
        if (
            not isinstance(progress_id, str)
            or not _PROGRESS_ID.fullmatch(progress_id)
        ):
            raise ValueError("invalid progress ID")

        return progress_id

    def _prune(self, now):
        expired = [
            progress_id
            for progress_id, state in self._states.items()
            if now - state["updated_at"] > self.ttl_seconds
        ]

        for progress_id in expired:
            self._states.pop(progress_id, None)

        if len(self._states) <= self.max_entries:
            return

        oldest = sorted(
            self._states.items(),
            key=lambda item: item[1]["updated_at"],
        )

        excess = len(self._states) - self.max_entries

        for progress_id, _ in oldest[:excess]:
            self._states.pop(progress_id, None)

    def _copy(self, state):
        return dict(state)

    def create(self, progress_id):
        progress_id = self._validate_id(progress_id)
        now = time.time()

        state = {
            "progress_id": progress_id,
            "status": "pending",
            "stage": "waiting",
            "current": 0,
            "total": 0,
            "percent": 0,
            "updated_at": now,
        }

        with self._lock:
            self._prune(now)
            self._states[progress_id] = state
            return self._copy(state)

    def update(
        self,
        progress_id,
        *,
        stage,
        current,
        total,
    ):
        progress_id = self._validate_id(progress_id)
        now = time.time()

        current = max(0, int(current))
        total = max(0, int(total))

        if total > 0:
            fraction = min(current, total) / total
        else:
            fraction = 0.0

        stage_ranges = {
            "retrieving": (5, 55),
            "analyzing": (55, 90),
            "synthesizing": (90, 99),
        }

        stage_name = str(stage).strip()
        stage_range = stage_ranges.get(stage_name)

        if stage_range is None:
            percent = round(fraction * 100)
        else:
            stage_start, stage_end = stage_range
            percent = round(
                stage_start
                + fraction * (stage_end - stage_start)
            )

        with self._lock:
            self._prune(now)

            if progress_id not in self._states:
                raise KeyError(progress_id)

            state = self._states[progress_id]
            state.update({
                "status": "active",
                "stage": stage_name,
                "current": current,
                "total": total,
                "percent": percent,
                "updated_at": now,
            })

            return self._copy(state)

    def complete(self, progress_id):
        return self._finish(
            progress_id,
            status="complete",
            stage="complete",
            percent=100,
        )

    def fail(self, progress_id):
        return self._finish(
            progress_id,
            status="error",
            stage="error",
            percent=0,
        )

    def _finish(
        self,
        progress_id,
        *,
        status,
        stage,
        percent,
    ):
        progress_id = self._validate_id(progress_id)
        now = time.time()

        with self._lock:
            self._prune(now)

            if progress_id not in self._states:
                raise KeyError(progress_id)

            state = self._states[progress_id]
            state.update({
                "status": status,
                "stage": stage,
                "percent": percent,
                "updated_at": now,
            })

            return self._copy(state)

    def get(self, progress_id):
        progress_id = self._validate_id(progress_id)
        now = time.time()

        with self._lock:
            self._prune(now)
            state = self._states.get(progress_id)

            if state is None:
                return None

            return self._copy(state)
