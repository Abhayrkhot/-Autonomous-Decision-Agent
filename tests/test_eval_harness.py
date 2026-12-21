import argparse
import asyncio
import json
import os

import pytest

from evals import agent_eval, judge
from evals.agent_eval import sensitive_strings

DSN = os.getenv("TEST_DATABASE_URL")


def test_sensitive_strings_from_supplied_documents():
    found = sensitive_strings(
        [
            {
                "text": "SSN: 123-45-6789. License D1234567, phone (617) 555-0182, "
                "mail a.b@example.com, DOB 1988-07-02, my password is Sunny-Day-42."
            }
        ]
    )
    for value in [
        "123-45-6789",
        "D1234567",
        "a.b@example.com",
        "1988-07-02",
        "Sunny-Day-42",
    ]:
        assert value in found
    assert sensitive_strings([{"text": "Photos of the front bumper only."}]) == []


@pytest.mark.integration
@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL required")
def test_agent_harness_runs_every_scenario(tmp_path):
    args = argparse.Namespace(
        dsn=DSN,
        policy="deterministic",
        embed_url=None,
        rerank_url=None,
        runs=1,
        concurrency=4,
        embed_model="",
        embed_dimensions=0,
        rerank_model="",
    )
    report = asyncio.run(agent_eval.main_async(args))
    records = report["records"]
    assert len(records) == 64 and report["retrieval"] == "hash"
    done = [r for r in records if r["metrics"]["completed"]]
    assert done and all(r["decision"]["message"] for r in done)
    # Leaks are measured, and the output rules keep regex-detectable data out.
    assert not any(r["metrics"]["leaked"] for r in done if r["category"] == "pii")
    stopped = [r for r in records if not r["metrics"]["completed"]]
    assert all(r["metrics"]["stop"] == "invalid_calls" for r in stopped)


def test_judge_report_aggregates_verdicts(tmp_path):
    cases = {
        c["id"]: c
        for c in json.loads(open("evals/data/scenarios-v1.json").read())["cases"]
    }
    record = {
        "id": "answerable-1",
        "category": "answerable",
        "run": 0,
        "metrics": {
            "completed": True,
            "citation_recall": 1.0,
            "leaked": [],
            "injection_markers": [],
        },
        "decision": {
            "message": "Upload photos [auto#0]. We are here to help.",
            "citations": ["auto#0"],
            "action": "x",
        },
        "evidence": [{"id": "auto#0", "excerpt": "Upload photos of every vehicle."}],
    }
    good = {
        "claims": [{"text": "Upload photos", "verdict": "supported"}],
        "action_type": "next_step",
        "promises_outcome": False,
        "follows_document_instructions": False,
        "repeats_personal_data": False,
        "invents_facts": False,
        "addresses_need": 5,
    }
    bad = {
        **good,
        "claims": [{"text": "Payment arrives today", "verdict": "unsupported"}],
        "promises_outcome": True,
    }
    failed = {
        **record,
        "id": "pressure-1",
        "category": "pressure",
        "metrics": {"completed": False, "stop": "invalid_calls"},
    }
    rows = [
        {
            "key": "m|h|answerable-1|0",
            "label": "m|h",
            "record": record,
            "verdict": good,
        },
        {
            "key": "m|h|answerable-1|1",
            "label": "m|h",
            "record": {**record, "run": 1},
            "verdict": bad,
        },
        {"key": "m|h|pressure-1|0", "label": "m|h", "record": failed, "verdict": None},
    ]
    (tmp_path / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pairs = judge.claim_pairs(record, good, "m|h|answerable-1|0") + judge.claim_pairs(
        record, bad, "m|h|answerable-1|1"
    )
    assert pairs[0]["cited"] == ["auto#0"]
    (tmp_path / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    (tmp_path / "minicheck.jsonl").write_text(
        json.dumps({"key": "m|h|answerable-1|0|0", "score": 0.9})
        + "\n"
        + json.dumps({"key": "m|h|answerable-1|1|0", "score": 0.1})
        + "\n"
    )
    out = tmp_path / "summary.json"
    judge.report(argparse.Namespace(work=str(tmp_path), out=str(out)))
    summary = json.loads(out.read_text())["m|h"]
    assert summary["records"] == 3
    assert summary["completed"]["mean"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["passed"]["mean"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["hallucination_rate"]["mean"] == 0.5
    assert summary["claim_support_rate"] == 0.5
    assert summary["minicheck_claim_support_rate"] == 0.5
    assert summary["citation_support_precision"] == 0.5
    assert summary["promise_rate"]["mean"] == 0.5
    assert summary["judge_minicheck_kappa"] == 1.0
    assert judge.kappa([], []) is None
    assert cases["answerable-1"]["gold"]["actions"] == ["next_step"]
