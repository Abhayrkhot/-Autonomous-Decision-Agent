"""Text embeddings and cross-encoder reranking behind small, swappable interfaces.

`HashEmbedder` is the offline default: deterministic lexical hash vectors, so tests
and local runs need no model. `HTTPEmbedder` calls an OpenAI-compatible
`/embeddings` endpoint (OpenAI, or a vLLM pooling server for a model such as
Qwen3-Embedding), and `HTTPReranker` calls a `/rerank` endpoint in the
Cohere/Jina format that vLLM serves for cross-encoders such as bge-reranker-v2-m3.
Both HTTP clients use bounded retries and deadlines like the model provider.
"""

import asyncio
import hashlib
import math
import os
from typing import Protocol

import httpx

from app.retrieval import tokens
from app.telemetry import tracer

HASH_DIMENSIONS = 256


class InferenceError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str
    dimensions: int
    # Lexical embedders need a shared token before a match counts as evidence.
    lexical: bool

    async def embed(
        self, texts: list[str], query: bool = False
    ) -> list[list[float]]: ...


class Reranker(Protocol):
    name: str

    async def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class HashEmbedder:
    name = f"hash-{HASH_DIMENSIONS}"
    dimensions = HASH_DIMENSIONS
    lexical = True

    async def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        return [hash_vector(text) for text in texts]


def hash_vector(text: str) -> list[float]:
    vector = [0.0] * HASH_DIMENSIONS
    for token in tokens(text):
        index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")
        vector[index % HASH_DIMENSIONS] += 1
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


class _Client:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        transport: httpx.AsyncBaseTransport | None,
        deadline: float,
        attempts: int,
    ) -> None:
        if not base_url.startswith(("http://", "https://")) or not model:
            raise ValueError("Inference client needs an http(s) base URL and a model")
        if deadline <= 0 or not 1 <= attempts <= 3:
            raise ValueError(
                "Inference client needs a positive deadline and 1-3 attempts"
            )
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.transport, self.deadline, self.attempts = transport, deadline, attempts

    async def post(self, path: str, payload: dict) -> dict:
        try:
            async with (
                asyncio.timeout(self.deadline),
                httpx.AsyncClient(
                    transport=self.transport, timeout=self.deadline
                ) as client,
            ):
                for attempt in range(1, self.attempts + 1):
                    try:
                        response = await client.post(
                            self.base_url + path,
                            json=payload,
                            headers={"Authorization": f"Bearer {self.api_key}"},
                        )
                        if response.status_code != 429 and response.status_code < 500:
                            break
                    except httpx.TransportError:
                        if attempt == self.attempts:
                            raise
                    await asyncio.sleep(0.05 * 2 ** (attempt - 1))
                if response.status_code != 200:
                    raise InferenceError(f"{path} returned {response.status_code}")
                return response.json()
        except (TimeoutError, httpx.HTTPError, ValueError) as exc:
            raise InferenceError(f"{path} unavailable") from exc


class HTTPEmbedder(_Client):
    lexical = False

    def __init__(
        self,
        base_url: str,
        model: str,
        dimensions: int,
        api_key: str = "unused",
        query_prefix: str = "",
        batch_size: int = 64,
        transport: httpx.AsyncBaseTransport | None = None,
        deadline: float = 30,
        attempts: int = 3,
    ) -> None:
        super().__init__(base_url, model, api_key, transport, deadline, attempts)
        if dimensions < 1 or batch_size < 1:
            raise ValueError("Embedding dimensions and batch size must be positive")
        self.dimensions, self.query_prefix, self.batch_size = (
            dimensions,
            query_prefix,
            batch_size,
        )
        self.name = f"{model}:{dimensions}"

    async def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        vectors: list[list[float]] = []
        with tracer.start_as_current_span("gen_ai.embeddings") as span:
            span.set_attribute("gen_ai.request.model", self.model)
            span.set_attribute("ada.texts", len(texts))
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                if query:
                    batch = [self.query_prefix + text for text in batch]
                body = await self.post(
                    "/embeddings", {"model": self.model, "input": batch}
                )
                try:
                    rows = sorted(body["data"], key=lambda row: row["index"])
                    batch_vectors = [list(map(float, row["embedding"])) for row in rows]
                except (KeyError, TypeError, ValueError) as exc:
                    raise InferenceError("/embeddings returned invalid output") from exc
                if len(batch_vectors) != len(batch) or any(
                    len(vector) != self.dimensions for vector in batch_vectors
                ):
                    raise InferenceError("/embeddings returned the wrong shape")
                vectors += batch_vectors
        return vectors


class HTTPReranker(_Client):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "unused",
        transport: httpx.AsyncBaseTransport | None = None,
        deadline: float = 30,
        attempts: int = 3,
    ) -> None:
        super().__init__(base_url, model, api_key, transport, deadline, attempts)
        self.name = model

    async def rerank(self, query: str, texts: list[str]) -> list[float]:
        with tracer.start_as_current_span("gen_ai.rerank") as span:
            span.set_attribute("gen_ai.request.model", self.model)
            span.set_attribute("ada.texts", len(texts))
            body = await self.post(
                "/rerank", {"model": self.model, "query": query, "documents": texts}
            )
            try:
                scores = {
                    int(row["index"]): float(row["relevance_score"])
                    for row in body["results"]
                }
                return [scores[index] for index in range(len(texts))]
            except (KeyError, TypeError, ValueError) as exc:
                raise InferenceError("/rerank returned invalid output") from exc


def embedder_from_env() -> Embedder:
    base_url = os.getenv("EMBEDDING_BASE_URL")
    if not base_url:
        return HashEmbedder()
    return HTTPEmbedder(
        base_url,
        os.environ.get("EMBEDDING_MODEL", ""),
        int(os.environ.get("EMBEDDING_DIMENSIONS", "0")),
        api_key=os.getenv("EMBEDDING_API_KEY") or "unused",
        query_prefix=os.getenv("EMBEDDING_QUERY_PREFIX", ""),
    )


def reranker_from_env() -> HTTPReranker | None:
    base_url = os.getenv("RERANK_BASE_URL")
    if not base_url:
        return None
    return HTTPReranker(
        base_url,
        os.environ.get("RERANK_MODEL", ""),
        api_key=os.getenv("RERANK_API_KEY") or "unused",
    )
