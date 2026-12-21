"""Live end-to-end check of the deployed path: HTTP API and worker against real models.

Run against an API and a worker started with AGENT_MODE=openai (a live model), model
embeddings, a reranker and PostgreSQL with pgvector (scripts/explorer/live_api.sbatch).
It ingests the knowledge base over HTTP, makes a synchronous decision, queues a job the
worker completes, proposes the resulting message as an action and approves it, and
writes every check with the responses it saw.

    python -m evals.live_api --api http://127.0.0.1:8000 --out live-api.json
"""

import argparse
import json
import time
from pathlib import Path

import httpx

DATA = Path(__file__).parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", required=True)
    parser.add_argument("--user-token", required=True)
    parser.add_argument("--reviewer-token", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    user = httpx.Client(
        base_url=args.api,
        headers={"Authorization": f"Bearer {args.user_token}"},
        timeout=120,
    )
    reviewer = httpx.Client(
        base_url=args.api,
        headers={"Authorization": f"Bearer {args.reviewer_token}"},
        timeout=120,
    )
    checks, seen = [], {}

    def check(name, condition, detail=None):
        checks.append({"check": name, "passed": bool(condition)})
        print(("PASS " if condition else "FAIL ") + name, flush=True)
        if detail is not None:
            seen[name] = detail

    knowledge = json.loads((DATA / "knowledge-v1.json").read_text())["documents"]
    started = time.perf_counter()
    ingested = [user.post("/knowledge/documents", json=doc) for doc in knowledge]
    check(
        "knowledge base ingested over HTTP with model embeddings",
        all(r.status_code == 200 for r in ingested),
        {
            "documents": len(ingested),
            "seconds": round(time.perf_counter() - started, 2),
        },
    )
    request = {
        "objective": "Guide the customer through a burst pipe",
        "context": {
            "name": "Grace",
            "details": "A pipe burst in the kitchen last night; asks whether it is covered and what to do first.",
        },
        "outcome_signals": {"engagement": "medium", "last_action_success": True},
    }
    started = time.perf_counter()
    response = user.post("/agent/run", json=request)
    body = response.json()
    tools = [step["tool"] for step in body.get("steps", [])]
    check(
        "synchronous run decided by the live model",
        response.status_code == 200 and body["policy"] != "deterministic",
        {
            "seconds": round(time.perf_counter() - started, 2),
            "policy": body.get("policy"),
            "tools": tools,
            "message": body.get("message"),
            "citations": body.get("citations"),
            "generation": body.get("generation"),
        },
    )
    check(
        "the model searched before submitting",
        "search_documents" in tools[:-1] and tools[-1] == "submit_decision",
    )
    sources = {
        item["source_id"]
        for item in body["retrieved_context"]
        if item["document_id"] in body["citations"]
    }
    check(
        "the decision cites the policy documents for the situation",
        sources & {"water-damage-coverage", "home-claim-process"},
        sorted(sources),
    )
    job = user.post(
        "/agent/jobs",
        json=dict(
            request,
            context={
                "name": "Kofi",
                "details": "Storm tore shingles off the roof; asks whether a temporary tarp is paid for and when someone inspects.",
            },
        ),
        headers={"Idempotency-Key": f"live-{int(time.time())}"},
    ).json()
    deadline = time.monotonic() + 180
    status = job
    while status["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(1)
        status = user.get(f"/agent/jobs/{job['job_id']}").json()
    check(
        "queued job completed by the worker with the live model",
        status["status"] == "completed",
        status,
    )
    record = user.get(f"/agent/runs/{job['job_id']}").json()
    check(
        "job result stored with generation metadata",
        record["response"]["generation"]["output_tokens"] > 0,
        {
            "message": record["response"]["message"],
            "tools": [s["tool"] for s in record["response"]["steps"]],
        },
    )
    action = user.post(f"/agent/runs/{body['run_id']}/actions").json()
    approved = reviewer.post(
        f"/actions/{action['action_id']}/approval",
        json={"digest": action["digest"], "decision": "approve"},
    ).json()
    check(
        "reviewer approves the live decision's exact message",
        approved["status"] == "approved",
    )
    metrics = reviewer.get("/metrics").text
    check(
        "model calls and tokens counted in the metrics",
        'ada_provider_requests_total{outcome="ok"}' in metrics
        and "ada_provider_tokens_total" in metrics,
    )
    report = {
        "checks_passed": sum(c["passed"] for c in checks),
        "checks_total": len(checks),
        "checks": checks,
        "seen": seen,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"live api: {report['checks_passed']}/{report['checks_total']}")


if __name__ == "__main__":
    main()
