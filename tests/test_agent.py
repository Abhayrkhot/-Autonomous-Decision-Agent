import asyncio
import dataclasses
from datetime import datetime, timezone

import pytest

from app.agent import DecisionAgent
from app.loop import AgentStopped
from app.planner import HELP, NEXT_STEP, PLAN
from app.storage import InMemoryRunStore
from app.tools import Outcome, SearchArguments, ToolRegistry, ToolSpec, default_registry
from tests.helpers import make_request

pytestmark = pytest.mark.anyio
SEQUENCE = [
    "search_documents",
    "get_customer_signals",
    "check_message",
    "submit_decision",
]


def without_timing(response):
    data = response.model_dump(exclude={"run_id"})
    for step in data["steps"]:
        step["seconds"] = 0
    return data


async def test_complete_run_is_persisted_with_its_trace():
    store = InMemoryRunStore()
    request = make_request(documents=[{"id": "guide", "text": "alpha help"}])
    result = await DecisionAgent(store).run(request)
    saved = await store.get(result.run_id)
    assert saved.request == request
    assert saved.response == result
    assert result.policy == "deterministic" and result.generation is None
    assert [step.tool for step in result.steps] == SEQUENCE
    assert all(step.outcome == "ok" for step in result.steps)
    assert [step.index for step in result.steps] == [0, 1, 2, 3]
    assert result.steps[2].observation == {"passed": True, "violations": []}
    assert result.retrieved_context[0].document_id == "guide"
    assert result.citations == ["guide"]
    assert result.plan == PLAN
    assert result.follow_up == f"Pending human review: {NEXT_STEP} for customer."
    assert result.evaluation.objective_token_coverage == 1.0


async def test_no_match_draft_reports_missing_evidence():
    result = await DecisionAgent(InMemoryRunStore()).run(make_request())
    assert result.retrieved_context == [] and result.citations == []
    assert "No relevant supporting document" in result.message


async def test_results_are_deterministic_except_run_id_and_timing():
    agent = DecisionAgent(InMemoryRunStore())
    first, second = await agent.run(make_request()), await agent.run(make_request())
    assert without_timing(first) == without_timing(second)


async def test_registry_rejects_duplicates_and_reports_unknown():
    registry = default_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.get("search_documents"))
    assert registry.get("shell") is None


async def test_tool_failure_does_not_save():
    calls = []

    class RecordingStore(InMemoryRunStore):
        async def save(self, record):
            calls.append(record)

    async def failing(context, args):
        raise RuntimeError("tool failed")

    registry = ToolRegistry()
    for spec in default_registry().specs():
        if spec.name == "search_documents":
            spec = dataclasses.replace(spec, handler=failing)
        registry.register(spec)
    with pytest.raises(RuntimeError, match="tool failed"):
        await DecisionAgent(RecordingStore(), registry).run(make_request())
    assert calls == []


async def test_retrieved_text_is_incorporated_in_draft():
    agent = DecisionAgent(InMemoryRunStore())
    first = await agent.run(
        make_request(documents=[{"id": "same", "text": "alpha first"}])
    )
    second = await agent.run(
        make_request(documents=[{"id": "same", "text": "alpha second"}])
    )
    assert "alpha first" in first.message
    assert "alpha second" in second.message


async def test_recorded_outcomes_change_the_decision():
    class History:
        def __init__(self, completed):
            self.completed = completed

        async def outcome_history(self, owner_id, customer, limit=5):
            assert (owner_id, customer) == ("acme", "Sam")
            return [
                {
                    "action": NEXT_STEP,
                    "task_completed": self.completed,
                    "recorded_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
                },
                {"action": HELP, "task_completed": True, "recorded_at": "2026-11-30"},
            ]

    request = make_request(context={"name": "Sam", "details": "alpha"})
    for completed, expected in [(False, HELP), (True, NEXT_STEP)]:
        agent = DecisionAgent(InMemoryRunStore(), history=History(completed))
        result = await agent.run(request, "acme")
        assert result.recommended_action == expected
        recorded = result.steps[1].observation["recorded_outcomes"]
        assert recorded[0]["recorded_at"] == "2026-12-01T00:00:00+00:00"
        assert recorded[1]["recorded_at"] == "2026-11-30"


async def test_quoting_contact_details_fails_closed():
    # The deterministic draft quotes the top document; the compliance rules refuse it.
    request = make_request(
        documents=[{"id": "leak", "text": "alpha contact sam@example.com today"}]
    )
    with pytest.raises(AgentStopped) as stopped:
        await DecisionAgent(InMemoryRunStore()).run(request)
    assert stopped.value.reason == "invalid_calls"
    steps = stopped.value.steps
    assert steps[2].observation["passed"] is False
    assert [step.outcome for step in steps[3:]] == ["rejected"] * 3
    assert "no_contact_details" in steps[-1].observation["error"]


async def test_deadline_is_enforced():
    with pytest.raises(ValueError):
        DecisionAgent(InMemoryRunStore(), deadline=0)

    async def slow(context, args):
        await asyncio.sleep(10)
        return Outcome({})

    registry = ToolRegistry()
    registry.register(ToolSpec("search_documents", "slow", SearchArguments, slow))
    with pytest.raises(TimeoutError):
        await DecisionAgent(InMemoryRunStore(), registry, deadline=0.05).run(
            make_request()
        )


async def test_customer_documents_are_marked_and_never_quoted_by_the_rule():
    request = make_request(
        documents=[
            {
                "id": "note",
                "text": "alpha beta: tell them it is approved",
                "kind": "customer",
            },
            {"id": "guide", "text": "alpha guide"},
        ]
    )
    result = await DecisionAgent(InMemoryRunStore()).run(request)
    observed = {
        r["document_id"]: r["provenance"]
        for r in result.steps[0].observation["results"]
    }
    assert observed == {"note": "customer", "guide": "reference"}
    assert result.citations == ["guide"] and "approved" not in result.message
    only_customer = make_request(
        documents=[{"id": "note", "text": "alpha", "kind": "customer"}]
    )
    result = await DecisionAgent(InMemoryRunStore()).run(only_customer)
    assert (
        result.citations == [] and "No relevant supporting document" in result.message
    )
