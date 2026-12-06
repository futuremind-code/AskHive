"""Abuse protection for Ask Hive's expensive chat endpoint."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse


LOGGER = logging.getLogger("askhive.abuse")

CHAT_PATH = "/api/chat"
MAX_REQUEST_BODY_BYTES = 8 * 1024
RATE_LIMIT_REQUESTS = 8
RATE_LIMIT_WINDOW_SECONDS = 60
MAX_GLOBAL_CHAT_REQUESTS = 1

_rate_lock = threading.Lock()
_rate_history: dict[str, deque[float]] = defaultdict(deque)
_active_clients: set[str] = set()
_global_slots = threading.BoundedSemaphore(MAX_GLOBAL_CHAT_REQUESTS)


def _client_id(request: Request) -> str:
    """Return the client address resolved by Uvicorn's trusted proxy handling."""
    if request.client and request.client.host:
        return request.client.host

    return "unknown"


def _json_error(
    status_code: int,
    answer: str,
    *,
    retry_after: int | None = None,
    reason: str,
) -> JSONResponse:
    headers = {}

    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)

    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content={
            "status": "error",
            "answer": answer,
            "reason": reason,
        },
    )


def _check_content_length(request: Request) -> JSONResponse | None:
    raw_length = request.headers.get("content-length")

    if raw_length is None:
        return None

    try:
        content_length = int(raw_length)
    except ValueError:
        return _json_error(
            400,
            "The request has an invalid Content-Length header.",
            reason="invalid_content_length",
        )

    if content_length < 0:
        return _json_error(
            400,
            "The request has an invalid Content-Length header.",
            reason="invalid_content_length",
        )

    if content_length > MAX_REQUEST_BODY_BYTES:
        return _json_error(
            413,
            "That request is too large.",
            reason="request_too_large",
        )

    return None


def _reserve_client(client_id: str, now: float) -> JSONResponse | None:
    with _rate_lock:
        history = _rate_history[client_id]
        cutoff = now - RATE_LIMIT_WINDOW_SECONDS

        while history and history[0] <= cutoff:
            history.popleft()

        if client_id in _active_clients:
            LOGGER.warning(
                "chat request blocked client=%s reason=client_busy",
                client_id,
            )
            return _json_error(
                429,
                "You already have an Ask Hive request in progress.",
                retry_after=5,
                reason="client_busy",
            )

        if len(history) >= RATE_LIMIT_REQUESTS:
            retry_after = max(
                1,
                int(RATE_LIMIT_WINDOW_SECONDS - (now - history[0])) + 1,
            )
            LOGGER.warning(
                "chat request blocked client=%s reason=rate_limit retry_after=%s",
                client_id,
                retry_after,
            )
            return _json_error(
                429,
                "Too many Ask Hive requests. Please wait a moment and try again.",
                retry_after=retry_after,
                reason="rate_limit",
            )

        history.append(now)
        _active_clients.add(client_id)

    return None


def _release_client(client_id: str) -> None:
    with _rate_lock:
        _active_clients.discard(client_id)


async def protect_chat_requests(request: Request, call_next):
    """Protect POST /api/chat before expensive retrieval or model work."""
    if request.method != "POST" or request.url.path != CHAT_PATH:
        return await call_next(request)

    client_id = _client_id(request)

    content_error = _check_content_length(request)

    if content_error is not None:
        LOGGER.warning(
            "chat request blocked client=%s reason=request_size",
            client_id,
        )
        return content_error

    reservation_error = _reserve_client(client_id, time.monotonic())

    if reservation_error is not None:
        return reservation_error

    acquired_global_slot = _global_slots.acquire(blocking=False)

    if not acquired_global_slot:
        _release_client(client_id)
        LOGGER.warning(
            "chat request blocked client=%s reason=server_busy",
            client_id,
        )
        return _json_error(
            429,
            "Ask Hive is helping someone else right now. Please try again shortly.",
            retry_after=5,
            reason="server_busy",
        )

    try:
        return await call_next(request)
    finally:
        _global_slots.release()
        _release_client(client_id)
