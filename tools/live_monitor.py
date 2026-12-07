#!/usr/bin/env python3

import argparse
import json
import os
import time
from datetime import datetime

DEFAULT_LOG = "/var/log/caddy/askhive-access.log"

# Treat these as your own/local traffic.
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
    if "chrome/" in ua_lower or "chromium/" in ua_lower:
        return "Chrome"
    if "safari/" in ua_lower:
        return "Safari"

    if "bot" in ua_lower or "crawler" in ua_lower or "spider" in ua_lower:
        return "Bot/Scanner"

    return "Unknown"


def device_from_ua(ua):
    ua_lower = ua.lower()

    if "android" in ua_lower or "iphone" in ua_lower or "mobile" in ua_lower:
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
        return datetime.fromtimestamp(float(raw)).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return time.strftime("%H:%M:%S")


def print_event(label, ip, details="", when=None):
    when = when or time.strftime("%H:%M:%S")
    suffix = f" | {details}" if details else ""
    print(f"{when} {label:<14} {ip}{suffix}", flush=True)


def process_entry(entry, state):
    request = entry.get("request") or {}
    response_headers = entry.get("resp_headers") or {}

    ip = str(request.get("remote_ip") or "unknown")
    method = str(request.get("method") or "?")
    path = str(request.get("uri") or "/")
    proto = str(request.get("proto") or "?")
    headers = request.get("headers") or {}

    status = entry.get("status")
    duration = entry.get("duration")
    size = entry.get("size")

    ua = first_header(headers, "User-Agent")
    browser = browser_from_ua(ua)
    device = device_from_ua(ua)

    when = timestamp(entry)

    visitor = state["visitors"].get(ip)

    if visitor is None:
        visitor = {
            "requests": 0,
            "page_views": 0,
            "chat_requests": 0,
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

        details = f"{browser} | {device} | {proto}"
        print_event(label, ip, details, when)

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

    if path == "/api/chat" and method == "POST":
        visitor["chat_requests"] += 1

        try:
            seconds = float(duration)
            duration_text = f"{seconds:.2f}s"
        except (TypeError, ValueError):
            duration_text = "unknown duration"

        if status == 429:
            label = "[RATE LIMITED]"
        elif status == 200:
            label = "[QUESTION]"
        else:
            label = "[CHAT ERROR]"

        print_event(
            label,
            ip,
            f"status={status} | {duration_text} | response={size}B",
            when,
        )
        return

    if path == "/health":
        print_event(
            "[HEALTH]",
            ip,
            f"{method} -> {status}",
            when,
        )
        return

    # Keep routine browser asset noise quiet. Show unusual errors.
    if isinstance(status, int) and status >= 400:
        if path not in ("/favicon.ico", "/manifest.json", "/robots.txt"):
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

    chats = sum(data["chat_requests"] for data in visitors.values())

    print()
    print("=" * 64)
    print("ASK HIVE LIVE MONITOR SUMMARY")
    print("=" * 64)
    print(f"Unique addresses this session : {len(visitors)}")
    print(f"External addresses            : {len(external)}")
    print(f"Chat submissions observed     : {chats}")
    print()

    if external:
        print("External addresses:")
        for ip, data in external:
            print(
                f"  {ip:<39} "
                f"requests={data['requests']:<4} "
                f"pages={data['page_views']:<3} "
                f"chats={data['chat_requests']:<3} "
                f"{data['browser']}/{data['device']}"
            )

    print("=" * 64)


def follow(path, include_existing=False):
    state = {"visitors": {}}

    print("=" * 64)
    print("ASK HIVE LIVE CONNECTION MONITOR")
    print("=" * 64)
    print(f"Log: {path}")
    print("Question bodies are NOT recorded or displayed.")
    print("Press Ctrl+C for session summary.")
    print("=" * 64)
    print()

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            if not include_existing:
                handle.seek(0, os.SEEK_END)

            while True:
                line = handle.readline()

                if not line:
                    time.sleep(0.2)
                    continue

                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                process_entry(entry, state)

    except KeyboardInterrupt:
        summary(state)


def main():
    parser = argparse.ArgumentParser(
        description="Read-only Ask Hive Caddy access-log monitor."
    )
    parser.add_argument(
        "--log",
        default=DEFAULT_LOG,
        help=f"Caddy JSON access log (default: {DEFAULT_LOG})",
    )
    parser.add_argument(
        "--existing",
        action="store_true",
        help="Process existing log entries before following new ones.",
    )

    args = parser.parse_args()
    follow(args.log, include_existing=args.existing)


if __name__ == "__main__":
    main()
