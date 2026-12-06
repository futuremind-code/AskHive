from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Ask Hive",
    version="0.0.1",
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ask-hive",
        "version": "0.0.1",
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        return {
            "status": "error",
            "answer": "Please enter a question.",
        }

    return {
        "status": "ok",
        "answer": (
            f'I received your question:\n\n'
            f'"{message}"\n\n'
            f'AI connection: not enabled yet.'
        ),
    }


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
