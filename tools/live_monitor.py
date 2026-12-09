#!/usr/bin/env python3

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_LOG = "/var/log/caddy/askhive-access.log"
DEFAULT_ACTIVITY_LOG = str(
    BASE_DIR / "runtime" / "question_activity.jsonl"
)

LOCAL_IPS = {
    "127.0.0.1",
    "::1",
    "192.168.1.213",
    "192.168.1.239",
}

SUSPICIOUS_PARTS = (
    "/.aws",
    "/.git",
    "/.env",
    "/.npmrc",
    "/.netrc",
    "/wp-config",
    "/actuator/",
    "/serverless.",
    "/firebase-adminsdk",
    "/aws-exports",
    "/env.js",
    "/env.json",
    "/token.json",
    "/web.config",
    "/graphql",
    "/swagger",
    "/rpc2",
    "/onvif/",
)


def create_state():
    return {
        "visitors": {},
        "web_questions": 0,
        "discord_questions": 0,
        "completed": 0,
        "busy": 0,
        "errors": 0,
    }


def first_header(headers, name, default=""):
    values = headers.get(name, [])
    if not values:
        return default
    return str(values[0])


def browser_from_ua(ua):
    ua_lower = ua.lower()

    if "edg/" in ua_lower:
        return "Edge"
    if "opr/" in ua_lower or "opera" in ua_lower:
        return "Opera"
    if "firefox/" in ua_lower:
        return "Firefox"
    if "chrome/" in ua_lower or "chromium" in ua_lower:
        return "Chrome"
    if "safari/" in ua_lower:
        return "Safari"

    if (
        "bot" in ua_lower
        or "crawler" in ua_lower
        or "spider" in ua_lower
    ):
        return "Bot/Scanner"

    return "Unknown"


def device_from_ua(ua):
    ua_lower = ua.lower()

    if (
        "android" in ua_lower
        or "iphone" in ua_lower
        or "mobile" in ua_lower
    ):
        return "Mobile"
    if "windows" in ua_lower:
        return "Windows"
    if "macintosh" in ua_lower or "mac os" in ua_lower:
        return "macOS"
    if "linux" in ua_lower:
        return "Linux"

    return "Unknown"


def is_suspicious(path):
    path_lower = path.lower()
    return any(part in path_lower for part in SUSPICIOUS_PARTS)


def timestamp(entry):
    raw = entry.get("ts")

    try:
        return datetime.fromtimestamp(
            float(raw)
        ).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return time.strftime("%H:%M:%S")


def print_event(label, requester, details="", when=None):
    when = when or time.strftime("%H:%M:%S")
    suffix = f" | {details}" if details else ""

    print(
        f"{when} {label:<20} {requester}{suffix}",
        flush=True,
    )


def process_activity_entry(entry, state):
    """
    Display a privacy-safe question activity event.

    Only explicitly approved fields are displayed. Any question or answer
    fields in an entry are ignored.
    """

    source = str(entry.get("source") or "").lower()
    event = str(entry.get("event") or "").lower()

    if source not in {"web", "discord"}:
        return

    if event not in {"started", "completed", "busy", "error"}:
        return

    requester = str(entry.get("requester") or "unknown")
    when = timestamp(entry)
    source_label = source.upper()

    if event == "started":
        label = f"[{source_label} QUESTION]"

        if source == "web":
            state["web_questions"] += 1
        else:
            state["discord_questions"] += 1

        print_event(
            label,
            requester,
            "processing",
            when,
        )
        return

    if event == "busy":
        state["busy"] += 1
        print_event(
            f"[{source_label} BUSY]",
            requester,
            "Ask Hive already processing a question",
            when,
        )
        return

    duration = entry.get("duration")

    try:
        duration_text = f"{float(duration):.2f}s"
    except (TypeError, ValueError):
        duration_text = "unknown duration"

    status = str(entry.get("status") or "unknown")

    if event == "completed":
        state["completed"] += 1
        label = f"[{source_label} DONE]"
    else:
        state["errors"] += 1
        label = f"[{source_label} ERROR]"

    print_event(
        label,
        requester,
        f"reasoned={duration_text} | status={status}",
        when,
    )


def process_entry(entry, state):
    """Process one Caddy access-log entry."""

    request = entry.get("request") or {}

    ip = str(request.get("remote_ip") or "unknown")
    method = str(request.get("method") or "?")
    path = str(request.get("uri") or "/")
    proto = str(request.get("proto") or "?")
    headers = request.get("headers") or {}

    status = entry.get("status")

    ua = first_header(headers, "User-Agent")
    browser = browser_from_ua(ua)
    device = device_from_ua(ua)
    when = timestamp(entry)

    visitor = state["visitors"].get(ip)

    if visitor is None:
        visitor = {
            "requests": 0,
            "page_views": 0,
            "first_seen": when,
            "browser": browser,
            "device": device,
        }
        state["visitors"][ip] = visitor

        if ip in LOCAL_IPS:
            label = "[YOU]"
        elif is_suspicious(path):
            label = "[NEW SCANNER]"
        else:
            label = "[NEW VISITOR]"

        print_event(
            label,
            ip,
            f"{browser} | {device} | {proto}",
            when,
        )

    visitor["requests"] += 1

    if is_suspicious(path):
        print_event(
            "[SCANNER]",
            ip,
            f"{method} {path} -> {status}",
            when,
        )
        return

    if path == "/" and method == "GET":
        visitor["page_views"] += 1
        print_event(
            "[PAGE VIEW]",
            ip,
            f"{browser} | {device} | {status}",
            when,
        )
        return

    # Question lifecycle is displayed from the shared activity log.
    # This avoids counting website submissions twice.
    if path == "/api/chat" and method == "POST":
        return

    if path == "/health":
        print_event(
            "[HEALTH]",
            ip,
            f"{method} -> {status}",
            when,
        )
        return

    if isinstance(status, int) and status >= 400:
        if path not in (
            "/favicon.ico",
            "/manifest.json",
            "/robots.txt",
        ):
            print_event(
                "[HTTP ERROR]",
                ip,
                f"{method} {path} -> {status}",
                when,
            )


def summary(state):
    visitors = state["visitors"]

    external = [
        (ip, data)
        for ip, data in visitors.items()
        if ip not in LOCAL_IPS
    ]

    print()
    print("=" * 72)
    print("ASK HIVE UNIFIED LIVE MONITOR SUMMARY")
    print("=" * 72)
    print(f"Unique web addresses this session : {len(visitors)}")
    print(f"External web addresses            : {len(external)}")
    print(f"Website questions                 : {state['web_questions']}")
    print(f"Discord questions                 : {state['discord_questions']}")
    print(f"Completed questions               : {state['completed']}")
    print(f"Busy rejections                   : {state['busy']}")
    print(f"Question errors                   : {state['errors']}")
    print()

    if external:
        print("External web addresses:")

        for ip, data in external:
            print(
                f"  {ip:<39} "
                f"requests={data['requests']:<4} "
                f"pages={data['page_views']:<3} "
                f"{data['browser']}/{data['device']}"
            )

    print("=" * 72)


def open_follow_handle(path, include_existing=False):
    path = Path(path)

    if not path.exists():
        return None

    handle = path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    )

    if not include_existing:
        handle.seek(0, os.SEEK_END)

    return handle


def read_available(handle, processor, state):
    if handle is None:
        return

    while True:
        line = handle.readline()

        if not line:
            return

        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        processor(entry, state)


def follow(
    access_log,
    activity_log,
    include_existing=False,
):
    state = create_state()

    print("=" * 72)
    print("ASK HIVE UNIFIED LIVE CONNECTION MONITOR")
    print("=" * 72)
    print(f"Web access log : {access_log}")
    print(f"Question log   : {activity_log}")
    print("Website and Discord question traffic appear in this monitor.")
    print("Question and answer bodies are NOT recorded or displayed.")
    print("Press Ctrl+C for session summary.")
    print("=" * 72)
    print()

    access_handle = open_follow_handle(
        access_log,
        include_existing=include_existing,
    )

    activity_handle = open_follow_handle(
        activity_log,
        include_existing=include_existing,
    )

    try:
        while True:
            if access_handle is None:
                access_handle = open_follow_handle(
                    access_log,
                    include_existing=False,
                )

            if activity_handle is None:
                activity_handle = open_follow_handle(
                    activity_log,
                    include_existing=False,
                )

            read_available(
                access_handle,
                process_entry,
                state,
            )
            read_available(
                activity_handle,
                process_activity_entry,
                state,
            )

            time.sleep(0.2)

    except KeyboardInterrupt:
        summary(state)

    finally:
        if access_handle is not None:
            access_handle.close()

        if activity_handle is not None:
            activity_handle.close()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Read-only unified Ask Hive web and Discord monitor."
        )
    )
    parser.add_argument(
        "--log",
        default=DEFAULT_LOG,
        help=f"Caddy JSON access log (default: {DEFAULT_LOG})",
    )
    parser.add_argument(
        "--activity-log",
        default=DEFAULT_ACTIVITY_LOG,
        help=(
            "Shared question activity log "
            f"(default: {DEFAULT_ACTIVITY_LOG})"
        ),
    )
    parser.add_argument(
        "--existing",
        action="store_true",
        help="Process existing entries before following new ones.",
    )

    args = parser.parse_args()

    follow(
        args.log,
        args.activity_log,
        include_existing=args.existing,
    )


if __name__ == "__main__":
    main()
