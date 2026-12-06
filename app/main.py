from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.llm import LLMError, generate


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Ask Hive",
    version="0.0.2",
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ask-hive",
        "version": "0.0.2",
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        return {
            "status": "error",
            "answer": "Please enter a question.",
        }

    try:
        answer = generate(message)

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
        "answer": answer,
    }


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
