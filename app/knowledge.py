"""Persistent owner-scoped knowledge with hybrid retrieval in PostgreSQL.

Documents are split into 500-character chunks with 80 characters of overlap and stored
with an embedding from the configured embedder (pgvector) and a generated full-text
vector. A search runs two candidate queries over the owner's chunks:

* dense: cosine distance on an HNSW index, one partial index per embedding model, with
  pgvector's iterative scan so the owner filter cannot starve the result list;
* lexical: PostgreSQL full text (`ts_rank_cd`) over the query's terms, OR-ed together;

and fuses the two rankings with reciprocal rank fusion. A cross-encoder reranker, when
configured, reorders the fused candidates afterwards (app/search.py). With the offline
hash embedder a dense match also needs a shared token, so hash collisions alone never
become evidence. Chunks remember which embedding model produced them, so changing the
model never mixes vector spaces.
"""

import hashlib
import os
from typing import Literal, Protocol

from psycopg import sql

from app.embeddings import Embedder, HashEmbedder
from app.guardrails import validate_request
from app.models import AgentRequest, Document, RetrievedDocument
from app.postgres import PostgresRunStore
from app.retrieval import tokens
from app.telemetry import tracer

DEFAULT_MAX_CHUNKS = 100_000
RRF_K = 60
Mode = Literal["hybrid", "dense", "lexical"]


def chunks(text: str, size: int = 500, overlap: int = 80) -> list[tuple[int, int, str]]:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Invalid chunk settings")
    result = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        result.append((start, end, text[start:end]))
        if end == len(text):
            break
        start = end - overlap
    return result


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"


def fuse(rankings: list[list[tuple]], limit: int) -> list[tuple[tuple, float]]:
    """Reciprocal rank fusion, normalized so a first place in every list scores 1."""
    scores: dict[tuple, float] = {}
    rows: dict[tuple, tuple] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            key = (row[0], row[1])
            rows[key] = row
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
    best = len([ranking for ranking in rankings if ranking]) / (RRF_K + 1)
    ordered = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
    return [(rows[key], min(1.0, scores[key] / best)) for key in ordered]


class KnowledgeStore(Protocol):
    async def ingest(self, owner_id: str, document: Document) -> int: ...
    async def search(
        self, owner_id: str, query: str, limit: int = 20
    ) -> list[RetrievedDocument]: ...


class PostgresKnowledge:
    def __init__(
        self,
        store: PostgresRunStore,
        embedder: Embedder | None = None,
        max_chunks: int | None = None,
        candidates: int = 50,
        mode: Mode | None = None,
    ):
        self.store = store
        self.embedder = embedder or HashEmbedder()
        self.max_chunks = max_chunks or int(
            os.getenv("KNOWLEDGE_MAX_CHUNKS", DEFAULT_MAX_CHUNKS)
        )
        self.mode = mode or os.getenv("RETRIEVAL_MODE", "hybrid")
        if self.max_chunks < 1 or candidates < 1 or self.mode not in Mode.__args__:
            raise ValueError("Invalid knowledge settings")
        self.candidates = candidates
        digest = hashlib.sha256(self.embedder.name.encode()).hexdigest()[:12]
        self.index = f"knowledge_chunks_hnsw_{digest}"
        self.column = sql.SQL("(embedding::vector({}))").format(
            sql.SQL(str(int(self.embedder.dimensions)))
        )
        self.model = sql.Literal(self.embedder.name)
        self._indexed = False

    async def ensure_index(self) -> None:
        """Create this embedding model's HNSW index once (idempotent, serialized)."""
        if self._indexed:
            return
        async with self.store.pool.connection() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(741210)")
            await connection.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {} ON knowledge_chunks USING hnsw ({} vector_cosine_ops) WHERE embedding_model = {}"
                ).format(sql.Identifier(self.index), self.column, self.model)
            )
        self._indexed = True

    async def ingest(self, owner_id: str, document: Document) -> int:
        return (await self.ingest_many(owner_id, [document]))[0]

    async def ingest_many(self, owner_id: str, documents: list[Document]) -> list[int]:
        """Replace each document's chunks atomically; embeddings are batched."""
        for document in documents:
            validate_request(
                AgentRequest(
                    objective="ingest",
                    context={"details": "knowledge"},
                    documents=[document],
                )
            )
        parts = [chunks(document.text) for document in documents]
        texts = [text for part in parts for _, _, text in part]
        vectors = iter(await self.embedder.embed(texts))
        await self.ensure_index()
        ids = [document.id for document in documents]
        rows = [
            (
                owner_id,
                document.id,
                number,
                start,
                end,
                text,
                vector_literal(next(vectors)),
                self.embedder.name,
            )
            for document, part in zip(documents, parts, strict=True)
            for number, (start, end, text) in enumerate(part)
        ]
        async with self.store.pool.connection() as connection:
            # Serialize corpus-size checks per owner, including concurrent ingestion.
            await connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s))", (owner_id,)
            )
            cursor = await connection.execute(
                "SELECT count(*) FROM knowledge_chunks WHERE owner_id=%s AND source_id <> ALL(%s)",
                (owner_id, ids),
            )
            count = (await cursor.fetchone())[0]
            if count + len(rows) > self.max_chunks:
                raise ValueError(f"Knowledge corpus exceeds {self.max_chunks} chunks")
            await connection.execute(
                "DELETE FROM knowledge_chunks WHERE owner_id=%s AND source_id = ANY(%s)",
                (owner_id, ids),
            )
            async with connection.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO knowledge_chunks (owner_id,source_id,chunk_number,start_offset,end_offset,text,embedding,embedding_model) VALUES (%s,%s,%s,%s,%s,%s,%s::vector,%s)",
                    rows,
                )
        return [len(part) for part in parts]

    async def search(
        self, owner_id: str, query: str, limit: int = 20, mode: Mode | None = None
    ) -> list[RetrievedDocument]:
        mode = mode or self.mode
        terms = sorted(set(tokens(query)))
        if self.embedder.lexical and not terms:
            return []
        with tracer.start_as_current_span("knowledge.search") as span:
            span.set_attribute("ada.retrieval_mode", mode)
            await self.ensure_index()
            vector = (
                vector_literal((await self.embedder.embed([query], query=True))[0])
                if mode != "lexical"
                else None
            )
            dense: list[tuple] = []
            lexical: list[tuple] = []
            async with self.store.pool.connection() as connection:
                if vector is not None:
                    # Keep scanning the index until enough of this owner's rows are found.
                    await connection.execute(
                        "SET LOCAL hnsw.iterative_scan = relaxed_order"
                    )
                    await connection.execute("SET LOCAL hnsw.ef_search = 100")
                    cursor = await connection.execute(
                        sql.SQL(
                            "SELECT source_id, chunk_number, start_offset, end_offset, text FROM knowledge_chunks WHERE owner_id = %s AND embedding_model = {} ORDER BY {} <=> %s::vector LIMIT %s"
                        ).format(self.model, self.column),
                        (owner_id, vector, self.candidates),
                    )
                    dense = await cursor.fetchall()
                    if self.embedder.lexical:
                        dense = [
                            row for row in dense if set(tokens(row[4])) & set(terms)
                        ]
                if mode != "dense" and terms:
                    cursor = await connection.execute(
                        "SELECT source_id, chunk_number, start_offset, end_offset, text FROM knowledge_chunks, to_tsquery('english', %s) query WHERE owner_id = %s AND tsv @@ query ORDER BY ts_rank_cd(tsv, query) DESC, source_id, chunk_number LIMIT %s",
                        (" | ".join(terms), owner_id, self.candidates),
                    )
                    lexical = await cursor.fetchall()
                span.set_attribute("ada.dense_candidates", len(dense))
                span.set_attribute("ada.lexical_candidates", len(lexical))
        return [
            RetrievedDocument(
                document_id=f"{source_id}#{number}",
                source_id=source_id,
                start_offset=start,
                end_offset=end,
                excerpt=text,
                score=round(score, 6),
            )
            for (source_id, number, start, end, text), score in fuse(
                [dense, lexical], limit
            )
        ]
