import asyncio
import json

import httpx
import pytest

from app.embeddings import (
    HashEmbedder,
    HTTPEmbedder,
    HTTPReranker,
    InferenceError,
    embedder_from_env,
    reranker_from_env,
)
from app.models import Document, RetrievedDocument
from app.search import Retriever


def embeddings_server(dimensions=3, seen=None):
    def handler(request):
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        data = [
            {"index": i, "embedding": [float(len(text))] * dimensions}
            for i, text in enumerate(body["input"])
        ]
        return httpx.Response(200, json={"data": list(reversed(data))})

    return httpx.MockTransport(handler)


def run(coroutine):
    return asyncio.run(coroutine)


def test_http_embedder_batches_prefixes_and_orders():
    seen = []
    embedder = HTTPEmbedder(
        "http://embed/v1/",
        "qwen3-embedding",
        3,
        query_prefix="Query: ",
        batch_size=2,
        transport=embeddings_server(seen=seen),
    )
    assert embedder.name == "qwen3-embedding:3" and not embedder.lexical
    vectors = run(embedder.embed(["a", "bb", "ccc"]))
    assert vectors == [[1.0] * 3, [2.0] * 3, [3.0] * 3]
    assert [body["input"] for body in seen] == [["a", "bb"], ["ccc"]]
    assert run(embedder.embed(["x"], query=True)) == [[8.0] * 3]
    assert seen[-1] == {"model": "qwen3-embedding", "input": ["Query: x"]}


@pytest.mark.parametrize(
    "body,status",
    [
        ({"data": [{"index": 0, "embedding": [1.0, 2.0]}]}, 200),
        ({"data": []}, 200),
        ({"rows": []}, 200),
        ({"data": [{"index": 0, "embedding": ["x", 1, 2]}]}, 200),
        ({}, 400),
    ],
)
def test_http_embedder_rejects_bad_output(body, status):
    embedder = HTTPEmbedder(
        "http://embed/v1",
        "m",
        3,
        transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)),
    )
    with pytest.raises(InferenceError):
        run(embedder.embed(["a"]))


def test_retries_transport_errors_and_overload_then_gives_up():
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("down")
        if len(calls) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    embedder = HTTPEmbedder("http://e/v1", "m", 1, transport=httpx.MockTransport(flaky))
    assert run(embedder.embed(["a"])) == [[1.0]]
    assert len(calls) == 3

    def down(request):
        raise httpx.ConnectError("down")

    with pytest.raises(InferenceError, match="unavailable"):
        run(
            HTTPEmbedder(
                "http://e/v1", "m", 1, transport=httpx.MockTransport(down)
            ).embed(["a"])
        )
    busy = httpx.MockTransport(lambda r: httpx.Response(429))
    with pytest.raises(InferenceError, match="429"):
        run(HTTPEmbedder("http://e/v1", "m", 1, transport=busy).embed(["a"]))
    garbage = httpx.MockTransport(lambda r: httpx.Response(200, text="not json"))
    with pytest.raises(InferenceError, match="unavailable"):
        run(HTTPEmbedder("http://e/v1", "m", 1, transport=garbage).embed(["a"]))


def test_configuration_validation():
    for args in [("ftp://x", "m"), ("http://x", "")]:
        with pytest.raises(ValueError):
            HTTPReranker(*args)
    with pytest.raises(ValueError):
        HTTPReranker("http://x", "m", deadline=0)
    with pytest.raises(ValueError):
        HTTPReranker("http://x", "m", attempts=4)
    with pytest.raises(ValueError):
        HTTPEmbedder("http://x", "m", 0)
    with pytest.raises(ValueError):
        HTTPEmbedder("http://x", "m", 3, batch_size=0)


def test_reranker_scores_in_input_order():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ]
            },
        )

    reranker = HTTPReranker(
        "http://rerank/v1", "bge", transport=httpx.MockTransport(handler)
    )
    assert run(reranker.rerank("q", ["a", "b"])) == [0.2, 0.9]
    assert seen == [{"model": "bge", "query": "q", "documents": ["a", "b"]}]
    broken = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"results": [{"index": 0}]})
    )
    with pytest.raises(InferenceError, match="invalid"):
        run(HTTPReranker("http://r/v1", "bge", transport=broken).rerank("q", ["a"]))


def test_environment(monkeypatch):
    for name in ("EMBEDDING_BASE_URL", "RERANK_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert isinstance(embedder_from_env(), HashEmbedder)
    assert reranker_from_env() is None
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://embed/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1024")
    monkeypatch.setenv("EMBEDDING_QUERY_PREFIX", "Query: ")
    monkeypatch.setenv("RERANK_BASE_URL", "http://rerank/v1")
    monkeypatch.setenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    embedder = embedder_from_env()
    assert embedder.name == "Qwen/Qwen3-Embedding-0.6B:1024"
    assert embedder.query_prefix == "Query: "
    assert reranker_from_env().name == "BAAI/bge-reranker-v2-m3"


def test_retriever_reranks_the_union_and_clamps():
    class Knowledge:
        async def search(self, owner_id, query, limit=20):
            return [RetrievedDocument(document_id="kb#0", excerpt="stored", score=0.9)]

    class Reranker:
        name = "fake"

        async def rerank(self, query, texts):
            return [{"stored": 1.7, "inline alpha": -0.4}[text] for text in texts]

    documents = [Document(id="inline", text="inline alpha")]
    plain = run(Retriever(Knowledge()).search("o", "alpha", documents))
    assert [item.document_id for item in plain] == ["kb#0", "inline"]
    reranked = run(Retriever(Knowledge(), Reranker()).search("o", "alpha", documents))
    assert [(item.document_id, item.score) for item in reranked] == [
        ("kb#0", 1.0),
        ("inline", 0.0),
    ]
    assert run(Retriever(None, Reranker()).search("o", "zzz", documents)) == []
    with pytest.raises(ValueError):
        Retriever(limit=0)
    with pytest.raises(ValueError):
        Retriever(limit=5, candidates=4)
