import json
import math
import os
import urllib.error
import urllib.request


DEFAULT_OLLAMA_URL = "http:" + "//192.168.1.213:11434"
DEFAULT_EMBEDDING_MODEL = "embeddinggemma"
DEFAULT_TIMEOUT = 60
MAX_DOCUMENT_CHARS = 4000


class SemanticSearchError(RuntimeError):
    pass


def _cosine_similarity(left, right):
    if len(left) != len(right):
        raise ValueError(
            "Embedding vectors must have equal dimensions."
        )

    if not left:
        raise ValueError(
            "Embedding vectors cannot be empty."
        )

    dot = sum(
        a * b
        for a, b in zip(left, right)
    )
    left_norm = math.sqrt(
        sum(value * value for value in left)
    )
    right_norm = math.sqrt(
        sum(value * value for value in right)
    )

    if left_norm == 0 or right_norm == 0:
        raise ValueError(
            "Embedding vectors cannot have zero magnitude."
        )

    return dot / (left_norm * right_norm)


def _post_embedding_text(post):
    title = str(post.get("title") or "").strip()
    body = str(post.get("body_excerpt") or "").strip()

    text = "\n\n".join(
        part
        for part in (title, body)
        if part
    )

    if len(text) > MAX_DOCUMENT_CHARS:
        text = text[:MAX_DOCUMENT_CHARS].rstrip()

    return text


class OllamaEmbeddingProvider:
    def __init__(
        self,
        base_url=None,
        model=None,
        timeout=DEFAULT_TIMEOUT,
    ):
        self.base_url = (
            base_url
            or os.environ.get("ASKHIVE_OLLAMA_URL")
            or DEFAULT_OLLAMA_URL
        ).rstrip("/")

        self.model = (
            model
            or os.environ.get("ASKHIVE_EMBEDDING_MODEL")
            or DEFAULT_EMBEDDING_MODEL
        )

        self.timeout = timeout

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]

        texts = [
            str(text).strip()
            for text in texts
        ]

        if not texts or any(not text for text in texts):
            raise ValueError(
                "Embedding input must contain non-empty text."
            )

        payload = {
            "model": self.model,
            "input": texts,
        }

        request = urllib.request.Request(
            f"{self.base_url}/api/embed",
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
            raise SemanticSearchError(
                f"Ollama embedding endpoint returned HTTP {exc.code}."
            ) from exc
        except urllib.error.URLError as exc:
            raise SemanticSearchError(
                "Ask Hive could not reach the embedding model."
            ) from exc
        except TimeoutError as exc:
            raise SemanticSearchError(
                "The embedding request timed out."
            ) from exc

        try:
            data = json.loads(body)
            embeddings = data["embeddings"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise SemanticSearchError(
                "Ollama returned an invalid embedding response."
            ) from exc

        if len(embeddings) != len(texts):
            raise SemanticSearchError(
                "Ollama returned an unexpected number of embeddings."
            )

        return embeddings


def rank_posts_semantically(
    query,
    posts,
    max_results=5,
    provider=None,
):
    query = str(query).strip()

    if not query:
        raise ValueError(
            "Semantic search query cannot be empty."
        )

    posts = list(posts)

    if not posts:
        return []

    max_results = max(
        1,
        min(int(max_results), 20),
    )

    documents = [
        _post_embedding_text(post)
        for post in posts
    ]

    if any(not document for document in documents):
        raise ValueError(
            "Every semantic-search post must contain text."
        )

    provider = provider or OllamaEmbeddingProvider()

    embeddings = provider.embed(
        [query] + documents
    )

    query_vector = embeddings[0]
    ranked = []

    for post, vector in zip(
        posts,
        embeddings[1:],
    ):
        result = dict(post)
        result["semantic_score"] = _cosine_similarity(
            query_vector,
            vector,
        )
        ranked.append(result)

    ranked.sort(
        key=lambda post: post["semantic_score"],
        reverse=True,
    )

    return ranked[:max_results]
