"""Retrieval benchmark on BEIR FiQA-2018 through the application's own retrieval code.

The corpus (57,638 financial Q&A passages) is ingested with `PostgresKnowledge`
(chunking, embeddings, pgvector) for one owner, and each of the 648 test queries is
searched with every method. Chunk results are reduced to documents (first chunk
wins) and scored against the official relevance judgments: nDCG@10 (the BEIR
headline metric), Recall@10 and MRR@10, plus per-query latency of the full search
path (query embedding, SQL, fusion, reranking).

Methods: `bm25` (BM25 over PostgreSQL full-text vectors), `hash` (the previous lexical
hash vectors, HNSW), `dense` (model embeddings, HNSW), `hybrid` (reciprocal rank fusion
of BM25 and dense), and `hybrid_rerank` / `dense_rerank` (cross-encoder over the top 20).

    python -m evals.retrieval_bench --dsn ... --embed-url ... --rerank-url ... --out f.json
"""

import argparse
import asyncio
import json
import platform
import time
from pathlib import Path

from datasets import load_dataset

from app.embeddings import HashEmbedder, HTTPEmbedder, HTTPReranker
from app.guardrails import GuardrailViolation, validate_request
from app.knowledge import PostgresKnowledge
from app.models import AgentRequest, Document
from app.postgres import PostgresRunStore, migrate
from evals.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, percentile, recall_at_k

OWNERS = {"dense": "fiqa-dense", "hash": "fiqa-hash"}
FIQA_INSTRUCTION = (
    "Instruct: Given a financial question, retrieve user replies that best answer "
    "the question\nQuery: "
)


def load_fiqa(limit_queries: int | None):
    corpus = load_dataset("BeIR/fiqa", "corpus")["corpus"]
    queries = {
        row["_id"]: row["text"]
        for row in load_dataset("BeIR/fiqa", "queries")["queries"]
    }
    qrels: dict[str, dict[str, int]] = {}
    for row in load_dataset("BeIR/fiqa-qrels")["test"]:
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(
            row["score"]
        )
    test = sorted(qrels)[:limit_queries] if limit_queries else sorted(qrels)
    return (
        corpus,
        {qid: queries[qid] for qid in test},
        {qid: qrels[qid] for qid in test},
    )


def documents(corpus) -> tuple[list[Document], dict]:
    kept, skipped, truncated = [], 0, 0
    for row in corpus:
        text = " ".join(part for part in (row["title"], row["text"]) if part).strip()
        if not text:
            skipped += 1
            continue
        if len(text) > 10000:
            text, truncated = text[:10000], truncated + 1
        document = Document(id=str(row["_id"]), text=text)
        try:
            validate_request(
                AgentRequest(
                    objective="ingest", context={"details": "x"}, documents=[document]
                )
            )
        except GuardrailViolation:
            skipped += 1  # The input heuristics refuse it, so the service would too.
            continue
        kept.append(document)
    return kept, {"kept": len(kept), "skipped": skipped, "truncated": truncated}


async def ingest(
    knowledge: PostgresKnowledge, owner: str, docs: list[Document], batch: int
) -> dict:
    knowledge._indexed = True  # Load first, then build the HNSW index once (faster).
    started = time.perf_counter()
    chunks = 0
    for start in range(0, len(docs), batch):
        chunks += sum(await knowledge.ingest_many(owner, docs[start : start + batch]))
    loaded = time.perf_counter() - started
    knowledge._indexed = False
    started = time.perf_counter()
    await knowledge.ensure_index()
    return {
        "chunks": chunks,
        "load_seconds": round(loaded, 1),
        "chunks_per_second": round(chunks / loaded, 1),
        "index_build_seconds": round(time.perf_counter() - started, 1),
    }


def as_documents(results) -> list[str]:
    seen: list[str] = []
    for item in results:
        if item.source_id not in seen:
            seen.append(item.source_id)
    return seen


async def run_method(name, knowledge, owner, reranker, queries, qrels) -> dict:
    mode = {"bm25": "lexical", "hash": "dense", "dense": "dense"}.get(
        name, "dense" if name.startswith("dense") else "hybrid"
    )
    rows, latencies = [], []
    for qid, query in queries.items():
        started = time.perf_counter()
        results = await knowledge.search(owner, query, limit=50, mode=mode)
        ranked = as_documents(results)
        if name.endswith("_rerank") and ranked:
            first = {item.source_id: item for item in reversed(results)}
            pool = ranked[:20]
            scores = await reranker.rerank(query, [first[doc].excerpt for doc in pool])
            ranked = [doc for _, doc in sorted(zip(scores, pool), key=lambda p: -p[0])]
        latencies.append(time.perf_counter() - started)
        rows.append(
            {
                "query": qid,
                "ndcg@10": ndcg_at_k(ranked, qrels[qid]),
                "recall@10": recall_at_k(ranked, qrels[qid]),
                "mrr@10": mrr_at_k(ranked, qrels[qid]),
            }
        )
    summary = {"method": name, "queries": len(rows)}
    for metric in ("ndcg@10", "recall@10", "mrr@10"):
        values = [row[metric] for row in rows]
        low, high = bootstrap_ci(values)
        summary[metric] = round(sum(values) / len(values), 4)
        summary[f"{metric}_ci95"] = [round(low, 4), round(high, 4)]
    summary["latency_ms_p50"] = round(1000 * percentile(latencies, 0.5), 1)
    summary["latency_ms_p95"] = round(1000 * percentile(latencies, 0.95), 1)
    return {"summary": summary, "per_query": rows}


async def main_async(args) -> dict:
    corpus, queries, qrels = load_fiqa(args.limit_queries)
    docs, prepared = documents(corpus)
    await migrate(args.dsn)
    store = PostgresRunStore(args.dsn, max_size=4, timeout=30)
    await store.open()
    report = {
        "dataset": "BeIR/fiqa test",
        "queries": len(queries),
        "corpus": prepared,
        "host": platform.node(),
        "embedding_model": args.embed_model,
        "rerank_model": args.rerank_model,
        "methods": {},
    }
    try:
        async with store.pool.connection() as conn:
            await conn.execute(
                "DELETE FROM knowledge_chunks WHERE owner_id = ANY(%s)",
                (list(OWNERS.values()),),
            )
        dense = PostgresKnowledge(
            store,
            HTTPEmbedder(
                args.embed_url,
                args.embed_model,
                args.embed_dimensions,
                query_prefix=FIQA_INSTRUCTION,
                batch_size=256,
                deadline=120,
            ),
            max_chunks=1_000_000,
        )
        hashed = PostgresKnowledge(store, HashEmbedder(), max_chunks=1_000_000)
        report["ingest_dense"] = await ingest(dense, OWNERS["dense"], docs, 512)
        print("ingested dense", report["ingest_dense"], flush=True)
        if "hash" in args.methods:
            report["ingest_hash"] = await ingest(hashed, OWNERS["hash"], docs, 512)
            print("ingested hash", report["ingest_hash"], flush=True)
        reranker = (
            HTTPReranker(args.rerank_url, args.rerank_model, deadline=60)
            if args.rerank_url
            else None
        )
        for name in args.methods:
            kind = "hash" if name == "hash" else "dense"
            knowledge = hashed if kind == "hash" else dense
            result = await run_method(
                name, knowledge, OWNERS[kind], reranker, queries, qrels
            )
            report["methods"][name] = result
            print(json.dumps(result["summary"]), flush=True)
    finally:
        await store.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--embed-url", required=True)
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--embed-dimensions", type=int, default=1024)
    parser.add_argument("--rerank-url")
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["bm25", "hash", "dense", "hybrid", "dense_rerank", "hybrid_rerank"],
    )
    parser.add_argument("--limit-queries", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(main_async(args))
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
