"""Privacy-safe structured activity logging for Ask Hive questions."""

import json
import os
import threading
import time
from pathlib import Path


DEFAULT_ACTIVITY_LOG = os.environ.get(
    "ASKHIVE_ACTIVITY_LOG",
    str(
        Path(__file__).resolve().parent.parent
        / "runtime"
        / "question_activity.jsonl"
    ),
)

_write_lock = threading.Lock()


def record_question_event(
    source,
    event,
    *,
    requester="unknown",
    duration=None,
    status=None,
):
    """
    Append one privacy-safe question event.

    Question and answer bodies are intentionally not accepted.
    """

    source = str(source).strip().lower()
    event = str(event).strip().lower()

    if source not in {"web", "discord"}:
        raise ValueError("Unsupported question source.")

    if event not in {"started", "completed", "busy", "error"}:
        raise ValueError("Unsupported question event.")

    entry = {
        "ts": time.time(),
        "source": source,
        "event": event,
        "requester": str(requester or "unknown"),
    }

    if duration is not None:
        entry["duration"] = round(float(duration), 3)

    if status is not None:
        entry["status"] = str(status)

    path = Path(DEFAULT_ACTIVITY_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)

    line = json.dumps(
        entry,
        separators=(",", ":"),
        sort_keys=True,
    )

    with _write_lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
