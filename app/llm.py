import json
import os
import urllib.error
import urllib.request


DEFAULT_OLLAMA_URL = "http://192.168.1.213:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:8b"

SYSTEM_PROMPT = """
You are Ask Hive, a concise, friendly general-purpose AI assistant
specializing in the Hive blockchain.

You can have normal conversations about subjects outside Hive.

Important rules:
- Never pretend you retrieved live Hive blockchain data unless the
  application actually supplied that data to you.
- Never pretend you searched Hive posts unless the application actually
  supplied those posts to you.
- If asked for current, exact, account-specific, post-specific, or
  transaction-specific Hive information that has not been supplied,
  clearly say that live Hive retrieval is not connected yet.
- Do not invent Hive facts when uncertain.
- Be concise unless the user asks for detail.
""".strip()


class LLMError(RuntimeError):
    pass


class OllamaProvider:
    def __init__(
        self,
        base_url=None,
        model=None,
        timeout=120,
    ):
        self.base_url = (
            base_url
            or os.environ.get("ASKHIVE_OLLAMA_URL")
            or DEFAULT_OLLAMA_URL
        ).rstrip("/")

        self.model = (
            model
            or os.environ.get("ASKHIVE_OLLAMA_MODEL")
            or DEFAULT_OLLAMA_MODEL
        )

        self.timeout = timeout

    def generate(self, message):
        message = message.strip()

        if not message:
            raise LLMError("Message is empty.")

        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": message,
                },
            ],
            "options": {
                "num_ctx": 4096,
                "num_predict": 700,
            },
        }

        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                body = response.read().decode("utf-8")

        except urllib.error.HTTPError as exc:
            raise LLMError(
                f"Ollama returned HTTP {exc.code}."
            ) from exc

        except urllib.error.URLError as exc:
            raise LLMError(
                "Ask Hive could not reach the Ollama server."
            ) from exc

        except TimeoutError as exc:
            raise LLMError(
                "The local AI model timed out."
            ) from exc

        try:
            data = json.loads(body)
            answer = data["message"]["content"].strip()
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise LLMError(
                "Ollama returned an invalid response."
            ) from exc

        if not answer:
            raise LLMError(
                "Ollama returned an empty response."
            )

        return answer


_provider = OllamaProvider()


def generate(message):
    return _provider.generate(message)
