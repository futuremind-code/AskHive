import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.hive import (
    HiveAccountNotFound,
    HiveError,
    HiveUnavailable,
    build_account_evidence,
)
from app.llm import LLMError, generate


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

USERNAME = r"[a-z][a-z0-9.-]{2,63}"

ACCOUNT_PATTERNS = (
    re.compile(
        rf"(?<![a-z0-9.-])@({USERNAME})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:hive\s+)?account\s+"
        rf"(?:named\s+)?@?({USERNAME})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bprofile\s+(?:for\s+|of\s+)?"
        rf"@?({USERNAME})\b",
        re.IGNORECASE,
    ),
)

app = FastAPI(
    title="Ask Hive",
    version="0.0.3",
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


def detect_account_username(message):
    for pattern in ACCOUNT_PATTERNS:
        match = pattern.search(message)

        if match:
            return match.group(1).lower()

    return None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ask-hive",
        "version": "0.0.3",
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        return {
            "status": "error",
            "answer": "Please enter a question.",
        }

    username = detect_account_username(message)
    evidence = None

    if username:
        try:
            evidence = build_account_evidence(username)

        except HiveAccountNotFound:
            return {
                "status": "ok",
                "grounded": True,
                "account": username,
                "answer": (
                    f"I could not find a Hive account named "
                    f"@{username}."
                ),
            }

        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }

        except (HiveError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not retrieve that Hive account."
                ),
            }

    try:
        answer = generate(
            message,
            evidence=evidence,
        )

    except LLMError:
        return {
            "status": "error",
            "answer": (
                "Ask Hive's local AI is temporarily unavailable. "
                "Please try again shortly."
            ),
        }

    except Exception:
        return {
            "status": "error",
            "answer": (
                "Ask Hive encountered an unexpected error. "
                "Please try again shortly."
            ),
        }

    return {
        "status": "ok",
        "grounded": evidence is not None,
        "account": username,
        "answer": answer,
    }


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
