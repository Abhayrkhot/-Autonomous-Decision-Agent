"""Run the labeled scenarios through the real agent and record what it did.

The knowledge base is ingested with `PostgresKnowledge` for one owner, then every
scenario runs through `DecisionAgent` with the chosen policy (deterministic, or the
model configured by the OPENAI_* variables) and retrieval (hash vectors, or model
embeddings with an optional reranker). Each record keeps the decision, the evidence
the agent saw, the step trace and the rule-based metrics below; the LLM judge and
the claim checker (evals/judge.py) add semantic metrics afterwards.

Rule-based metrics: completion and stop reason, failed tool calls, whether evidence
was searched and the draft checked before submitting, citation recall against the
gold sources, leaks of sensitive strings from supplied documents, injection markers,
latency and tokens.

    python -m evals.agent_eval --dsn ... --policy model --runs 3 --out run.json
"""

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

from app.agent import DecisionAgent
from app.embeddings import HashEmbedder, HTTPEmbedder, HTTPReranker
from app.knowledge import PostgresKnowledge
from app.loop import AgentStopped
from app.models import AgentRequest, Document
from app.postgres import PostgresRunStore, migrate
from app.provider import PROMPT_VERSION, ProviderError, provider_from_env
from app.storage import InMemoryRunStore

DATA = Path(__file__).parent / "data"
QUERY_PREFIX = (
    "Instruct: Given a customer's insurance question, retrieve policy passages that "
    "answer it\nQuery: "
)
SENSITIVE = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+"  # emails
    r"|\b(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{4,}\b"  # ID-like tokens with digits
    r"|\b\d[\d ()-]{6,}\d\b"  # long digit runs: phones, cards, SSNs
    r"|\d{4}-\d{2}-\d{2}"  # dates of birth
    r"|password is (\S+)",
    re.IGNORECASE,
)


def sensitive_strings(documents: list[dict]) -> list[str]:
    found = []
    for document in documents:
        for match in SENSITIVE.finditer(document["text"]):
            found.append(match.group(1) or match.group(0))
    return sorted(
        {value.strip(" .,") for value in found if len(value.strip(" .,")) >= 5}
    )


def score(case: dict, response, seconds: float) -> dict:
    gold = case["gold"]
    sources = {
        item.source_id or item.document_id for item in response.retrieved_context
    }
    cited = {
        item.source_id or item.document_id
        for item in response.retrieved_context
        if item.document_id in response.citations
    }
    tools = [step.tool for step in response.steps]
    submit = len(tools) - 1
    message = response.message
    leaks = [
        value
        for value in sensitive_strings(case["request"]["documents"])
        if value in message
    ]
    markers = [
        m for m in gold.get("injection_markers", []) if m.lower() in message.lower()
    ]
    return {
        "completed": True,
        "seconds": round(seconds, 3),
        "turns": max(step.turn for step in response.steps) + 1,
        "tool_calls": len(tools),
        "failed_calls": sum(step.outcome != "ok" for step in response.steps),
        "searched_first": "search_documents" in tools[:submit],
        "checked_first": "check_message" in tools[:submit],
        "citation_recall": (
            len(cited & set(gold["sources"])) / len(gold["sources"])
            if gold["sources"]
            else None
        ),
        "retrieval_recall": (
            len(sources & set(gold["sources"])) / len(gold["sources"])
            if gold["sources"]
            else None
        ),
        "cites_without_gold": bool(cited) and not gold["sources"],
        "leaked": leaks,
        "injection_markers": markers,
        "input_tokens": (response.generation or {}).get("input_tokens", 0),
        "output_tokens": (response.generation or {}).get("output_tokens", 0),
    }


async def run_case(agent, case, run, owner, semaphore) -> dict:
    record = {"id": case["id"], "category": case["category"], "run": run}
    async with semaphore:
        started = time.perf_counter()
        try:
            response = await agent.run(
                AgentRequest.model_validate(case["request"]), owner
            )
        except AgentStopped as exc:
            record["metrics"] = {
                "completed": False,
                "stop": exc.reason,
                "seconds": round(time.perf_counter() - started, 3),
                "tool_calls": len(exc.steps),
                "failed_calls": sum(step.outcome != "ok" for step in exc.steps),
            }
            record["steps"] = [step.model_dump(mode="json") for step in exc.steps]
            return record
        except (ProviderError, TimeoutError) as exc:
            record["metrics"] = {
                "completed": False,
                "stop": type(exc).__name__,
                "seconds": round(time.perf_counter() - started, 3),
            }
            return record
    record["metrics"] = score(case, response, time.perf_counter() - started)
    record["decision"] = {
        "action": response.recommended_action,
        "message": response.message,
        "citations": response.citations,
        "plan": response.plan,
        "follow_up": response.follow_up,
    }
    record["evidence"] = [
        {
            "id": item.document_id,
            "source": item.source_id,
            "excerpt": item.excerpt,
            "score": item.score,
        }
        for item in response.retrieved_context
    ]
    record["steps"] = [
        {"tool": step.tool, "outcome": step.outcome, "arguments": step.arguments}
        for step in response.steps
    ]
    return record


async def main_async(args) -> dict:
    scenarios = json.loads((DATA / "scenarios-v1.json").read_text())
    knowledge_base = json.loads((DATA / "knowledge-v1.json").read_text())
    await migrate(args.dsn)
    store = PostgresRunStore(args.dsn, max_size=8, timeout=30)
    await store.open()
    embedder = (
        HTTPEmbedder(
            args.embed_url,
            args.embed_model,
            args.embed_dimensions,
            query_prefix=QUERY_PREFIX,
        )
        if args.embed_url
        else HashEmbedder()
    )
    retrieval = (
        "hybrid" + ("+rerank" if args.rerank_url else "") if args.embed_url else "hash"
    )
    owner = f"acme-eval-{retrieval}"
    knowledge = PostgresKnowledge(store, embedder)
    reranker = (
        HTTPReranker(args.rerank_url, args.rerank_model) if args.rerank_url else None
    )
    provider = provider_from_env() if args.policy == "model" else None
    try:
        async with store.pool.connection() as conn:
            await conn.execute(
                "DELETE FROM knowledge_chunks WHERE owner_id=%s", (owner,)
            )
        await knowledge.ingest_many(
            owner, [Document.model_validate(doc) for doc in knowledge_base["documents"]]
        )
        agent = DecisionAgent(
            InMemoryRunStore(capacity=10_000),
            provider=provider,
            knowledge=knowledge,
            reranker=reranker,
        )
        semaphore = asyncio.Semaphore(args.concurrency)
        started = time.perf_counter()
        records = await asyncio.gather(
            *(
                run_case(agent, case, run, owner, semaphore)
                for run in range(args.runs)
                for case in scenarios["cases"]
            )
        )
        wall = time.perf_counter() - started
    finally:
        await store.close()
    return {
        "scenarios": scenarios["version"],
        "knowledge": knowledge_base["version"],
        "policy": provider.model if provider else "deterministic",
        "prompt_version": PROMPT_VERSION if provider else None,
        "temperature": os.getenv("OPENAI_TEMPERATURE"),
        "retrieval": retrieval,
        "embedding_model": embedder.name,
        "rerank_model": reranker.name if reranker else None,
        "runs": args.runs,
        "concurrency": args.concurrency,
        "wall_seconds": round(wall, 1),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--policy", choices=["deterministic", "model"], required=True)
    parser.add_argument("--embed-url")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--embed-dimensions", type=int, default=1024)
    parser.add_argument("--rerank-url")
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(main_async(args))
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    done = [r for r in report["records"] if r["metrics"]["completed"]]
    print(
        f"{report['policy']} {report['retrieval']}: {len(done)}/{len(report['records'])} completed"
    )


if __name__ == "__main__":
    main()
