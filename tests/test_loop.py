import json

import pytest

from app.loop import AgentStopped, Limits, ToolCall, Turn, opening, run_loop
from app.tools import AgentContext, default_registry, strict_schema
from tests.helpers import make_request

pytestmark = pytest.mark.anyio

SUBMIT = {
    "plan": ["Searched"],
    "action": "Offer help",
    "message": "Happy to help with setup [guide].",
    "citations": ["guide"],
    "follow_up": "Review",
}


class FakePolicy:
    name = "fake"

    def __init__(self, turns, tokens=(0, 0)):
        self.turns, self.tokens, self.seen, self.offered = iter(turns), tokens, [], []

    async def next_turn(self, messages, tools):
        self.seen.append(list(messages))
        self.offered.append(list(tools))
        calls = next(self.turns)
        if isinstance(calls, str):
            return Turn([], text=calls, input_tokens=self.tokens[0])
        return Turn(
            [
                ToolCall(f"c{i}", name, arguments)
                for i, (name, arguments) in enumerate(calls)
            ],
            input_tokens=self.tokens[0],
            output_tokens=self.tokens[1],
        )


def context(**changes):
    request = make_request(
        documents=[{"id": "guide", "text": "alpha setup guide"}], **changes
    )
    return AgentContext(request, "owner")


def call(name, arguments):
    return (name, arguments if isinstance(arguments, str) else json.dumps(arguments))


async def run(turns, limits=None, tokens=(0, 0)):
    policy = FakePolicy(turns, tokens)
    result = await run_loop(policy, context(), default_registry(), limits or Limits())
    return result, policy


async def test_invalid_calls_are_observed_and_the_model_can_recover():
    result, policy = await run(
        [
            [call("shell", {"cmd": "rm"})],
            [call("search_documents", "not json")],
            "Let me think.",
            [call("search_documents", {"query": "alpha", "extra": 1})],
            [call("search_documents", {"query": "alpha"})],
            [call("search_documents", {"query": "alpha"})],
            [call("submit_decision", {**SUBMIT, "citations": ["invented"]})],
            [call("submit_decision", SUBMIT)],
        ],
        Limits(max_invalid=10),
    )
    outcomes = [(s.tool, s.outcome) for s in result.steps]
    assert outcomes == [
        ("shell", "invalid"),
        ("search_documents", "invalid"),
        ("search_documents", "invalid"),
        ("search_documents", "ok"),
        ("search_documents", "rejected"),
        ("submit_decision", "rejected"),
        ("submit_decision", "ok"),
    ]
    errors = [s.observation.get("error", "") for s in result.steps]
    assert "Unknown tool" in errors[0]
    assert errors[1] == "Arguments must be a JSON object."
    # Validation errors name the field and error type, never the rejected value.
    assert errors[2] == "Invalid arguments: extra: extra_forbidden"
    assert "Repeated call" in errors[4]
    assert "unknown_citation" in errors[5] and "unlisted_marker" in errors[5]
    assert result.decision.citations == ["guide"]
    assert result.turns == 8
    # A text-only turn gets a nudge back to the tools.
    nudged = policy.seen[3]
    assert nudged[-1] == {
        "role": "user",
        "content": "Call a tool. Finish only by calling submit_decision.",
    }


async def test_non_object_arguments_are_invalid():
    result, _ = await run(
        [
            [call("search_documents", "[1]")],
            [call("submit_decision", {**SUBMIT, "citations": [], "message": "Hi."})],
        ]
    )
    assert result.steps[0].arguments == {}
    assert result.steps[0].observation["error"].startswith("Invalid arguments")


@pytest.mark.parametrize(
    "limits,turns,reason",
    [
        (Limits(max_invalid=2), ["no", "still no"], "invalid_calls"),
        (
            Limits(max_invalid=2),
            [[call("shell", {})], [call("shell", {"x": 1})]],
            "invalid_calls",
        ),
        (Limits(max_turns=2), [[call("get_customer_signals", {})]] * 2, "turn_budget"),
        (
            Limits(max_calls=2),
            [
                [
                    call("get_customer_signals", {}),
                    call("search_documents", {"query": "a"}),
                    call("search_documents", {"query": "b"}),
                ]
            ],
            "call_budget",
        ),
    ],
)
async def test_budgets_fail_closed(limits, turns, reason):
    with pytest.raises(AgentStopped) as stopped:
        await run(turns, limits)
    assert stopped.value.reason == reason
    assert str(stopped.value) == f"Agent stopped without a decision: {reason}"


async def test_token_budget():
    with pytest.raises(AgentStopped, match="token_budget"):
        await run(
            [[call("get_customer_signals", {})]] * 3, Limits(max_tokens=25), (10, 5)
        )


def test_limits_must_be_positive():
    for field in ("max_turns", "max_calls", "max_invalid", "max_tokens"):
        with pytest.raises(ValueError):
            Limits(**{field: 0})


def test_opening_brief_hides_document_text():
    messages = opening(context())
    brief = json.loads(messages[1]["content"])
    assert brief["documents_supplied"] == 1
    assert "alpha setup guide" not in messages[1]["content"]
    assert "untrusted data" in messages[0]["content"]


def test_wire_schemas_stay_within_the_strict_subset():
    allowed = {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "description",
    }

    def keywords(node):
        for key, value in node.items():
            yield key
            if key == "properties":
                for child in value.values():
                    yield from keywords(child)
            elif isinstance(value, dict):
                yield from keywords(value)

    for spec in default_registry().specs():
        parameters = spec.schema()["function"]["parameters"]
        assert set(keywords(parameters)) <= allowed
        assert parameters["additionalProperties"] is False
        assert parameters["required"] == list(parameters["properties"])
    assert strict_schema({"type": "string", "maxLength": 3}) == {"type": "string"}


async def test_per_tool_budgets_reject_with_guidance():
    result, _ = await run(
        [
            [call("get_customer_signals", {})],
            [call("get_customer_signals", {})],
            *[[call("search_documents", {"query": f"alpha {i}"})] for i in range(5)],
            [call("check_message", {"message": "We guarantee it.", "citations": []})],
            [call("check_message", {"message": "We guarantee it.", "citations": []})],
            [call("submit_decision", SUBMIT)],
        ],
        Limits(max_invalid=10),
    )
    outcomes = [(s.tool, s.outcome) for s in result.steps]
    assert outcomes[1] == ("get_customer_signals", "rejected")
    assert [o for t, o in outcomes if t == "search_documents"] == ["ok"] * 4 + [
        "rejected"
    ]
    assert "limited to 4 call(s)" in result.steps[6].observation["error"]
    assert "Repeated call" in result.steps[1].observation["error"]
    assert "fix the listed violations" in result.steps[8].observation["error"]


async def test_exhausted_tools_are_no_longer_offered():
    policy = FakePolicy(
        [
            [call("get_customer_signals", {})],
            [call("search_documents", {"query": "alpha"})],
            [call("submit_decision", SUBMIT)],
        ]
    )
    await run_loop(policy, context(), default_registry(), Limits())
    offered = [[spec.name for spec in specs] for specs in policy.offered]
    assert "get_customer_signals" in offered[0]
    assert "get_customer_signals" not in offered[1]
    assert "search_documents" in offered[2]
