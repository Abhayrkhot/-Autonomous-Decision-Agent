import asyncio
import json
import os

import httpx
import pytest

from app.agent import DecisionAgent
from app.loop import AgentStopped
from app.main import create_app
from app.models import AgentRequest
from app.provider import (
    DEFAULT_BASE_URL,
    ModelPolicy,
    ProviderError,
    provider_from_env,
)
from app.storage import InMemoryRunStore
from app.tools import default_registry
from tests.helpers import chat, scripted_model


def sample(**changes):
    return AgentRequest.model_validate(
        {"objective": "help", "context": {"details": "help"}, **changes}
    )


def messages():
    return [{"role": "user", "content": "hi"}]


def test_payload_is_strict_tool_calling(monkeypatch):
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json=chat([("search_documents", {"query": "x"})]))

    async def scenario():
        policy = ModelPolicy(
            "fake",
            "test-model",
            httpx.MockTransport(handler),
            temperature=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return await policy.next_turn(messages(), default_registry().specs())

    turn = asyncio.run(scenario())
    payload = json.loads(seen[0].content)
    assert seen[0].headers["Authorization"] == "Bearer fake"
    assert str(seen[0].url) == DEFAULT_BASE_URL + "/chat/completions"
    assert payload["tool_choice"] == "required"
    assert payload["parallel_tool_calls"] is False
    assert payload["temperature"] == 0
    assert payload["max_completion_tokens"] == 1500
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    names = [tool["function"]["name"] for tool in payload["tools"]]
    assert names == [
        "search_documents",
        "get_customer_signals",
        "check_message",
        "submit_decision",
    ]
    assert all(tool["function"]["strict"] for tool in payload["tools"])
    assert [(c.name, json.loads(c.arguments)) for c in turn.calls] == [
        ("search_documents", {"query": "x"})
    ]
    assert (turn.input_tokens, turn.output_tokens) == (10, 5)


def test_text_reply_and_missing_usage_are_parsed():
    def handler(req):
        assert "temperature" not in json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "thinking", "tool_calls": None},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    async def scenario():
        policy = ModelPolicy("fake", "m", httpx.MockTransport(handler))
        return await policy.next_turn(messages(), [])

    turn = asyncio.run(scenario())
    assert turn.calls == [] and turn.text == "thinking" and turn.input_tokens == 0


@pytest.mark.parametrize(
    "status,expected_calls", [(429, 3), (500, 3), (401, 1), (400, 1)]
)
def test_bounded_retry_and_errors(status, expected_calls):
    async def scenario():
        calls = []

        def handler(req):
            calls.append(req)
            return httpx.Response(status, text="secret provider error")

        policy = ModelPolicy("fake", "test", httpx.MockTransport(handler))
        with pytest.raises(ProviderError) as caught:
            await policy.next_turn(messages(), [])
        assert "secret" not in str(caught.value)
        assert len(calls) == expected_calls

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {}}, {"message": {}}]},
        {"choices": [{"finish_reason": "length", "message": {}}]},
        {"choices": [{"message": {"tool_calls": [{"id": "1"}]}}]},
        {"choices": [{"message": {}}], "usage": {"prompt_tokens": "many"}},
    ],
)
def test_invalid_outputs(invalid):
    async def scenario():
        policy = ModelPolicy(
            "fake",
            "test",
            httpx.MockTransport(lambda req: httpx.Response(200, json=invalid)),
        )
        with pytest.raises(ProviderError, match="invalid"):
            await policy.next_turn(messages(), [])

    asyncio.run(scenario())


def test_transport_timeout_cancellation_and_recovery():
    async def scenario():
        calls = 0

        async def handler(req):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ConnectError("down")
            return httpx.Response(200, json=chat([("get_customer_signals", {})]))

        policy = ModelPolicy("fake", "test", httpx.MockTransport(handler))
        assert (await policy.next_turn(messages(), [])).calls
        assert calls == 2

        async def slow(req):
            await asyncio.sleep(10)

        policy = ModelPolicy("fake", "test", httpx.MockTransport(slow), deadline=0.01)
        with pytest.raises(ProviderError, match="unavailable"):
            await policy.next_turn(messages(), [])
        task = asyncio.create_task(policy.next_turn(messages(), []))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


def test_model_drives_the_agent_loop():
    script = [
        [("search_documents", {"query": "onboarding help"})],
        [("get_customer_signals", {})],
        [
            (
                "submit_decision",
                {
                    "plan": ["Searched", "Read signals"],
                    "action": "Offer a guided session",
                    "message": "A guided session helps [guide] finish setup.",
                    "citations": ["guide"],
                    "follow_up": "Review the session offer",
                },
            )
        ],
    ]
    requests = []

    async def scenario():
        policy = ModelPolicy(
            "fake", "test-model", scripted_model(script, requests), temperature=0
        )
        return await DecisionAgent(InMemoryRunStore(), provider=policy).run(
            sample(documents=[{"id": "guide", "text": "onboarding help guide"}])
        )

    result = asyncio.run(scenario())
    assert result.policy == "test-model"
    assert [step.tool for step in result.steps] == [
        "search_documents",
        "get_customer_signals",
        "submit_decision",
    ]
    assert result.citations == ["guide"] and result.follow_up
    assert result.generation["turns"] == 3
    assert result.generation["input_tokens"] == 30
    assert result.generation["cost_usd"] is None
    # Each turn carries the earlier calls and their observations back to the model.
    last = json.loads(requests[-1].content)["messages"]
    assert [m["role"] for m in last] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert json.loads(last[3]["content"])["results"][0]["document_id"] == "guide"


def test_configuration_and_api_errors(monkeypatch):
    for key, model, attempts, tokens in [
        ("", "x", 1, 1),
        ("x", "", 1, 1),
        ("x", "x", 4, 1),
        ("x", "x", True, 1),
        ("x", "x", 2.0, 1),
        ("x", "x", 1, 0),
    ]:
        with pytest.raises(ValueError):
            ModelPolicy(key, model, attempts=attempts, max_output_tokens=tokens)
    for base_url in ["ftp://models.example", "https://", "models.example/v1"]:
        with pytest.raises(ValueError, match="base URL"):
            ModelPolicy("x", "x", base_url=base_url)
    monkeypatch.setenv("AGENT_MODE", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        create_app()

    async def post(policy):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(provider=policy)),
            base_url="http://test",
        ) as client:
            return (
                await client.post("/agent/run", json=sample().model_dump())
            ).status_code

    silent = httpx.MockTransport(
        lambda req: httpx.Response(
            200, json={"choices": [{"message": {"content": "no"}}]}
        )
    )

    async def scenario():
        rejected = ModelPolicy(
            "fake", "t", httpx.MockTransport(lambda r: httpx.Response(401))
        )
        assert await post(rejected) == 502
        assert await post(ModelPolicy("fake", "t", silent)) == 502

    asyncio.run(scenario())


def test_agent_deadline_maps_to_504(monkeypatch):
    async def slow(req):
        await asyncio.sleep(10)

    original = DecisionAgent.__init__

    def short(self, *args, **kwargs):
        original(self, *args, **{**kwargs, "deadline": 0.05})

    monkeypatch.setattr(DecisionAgent, "__init__", short)

    async def scenario():
        policy = ModelPolicy("fake", "t", httpx.MockTransport(slow), deadline=5)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(provider=policy)),
            base_url="http://test",
        ) as client:
            return (
                await client.post("/agent/run", json=sample().model_dump())
            ).status_code

    assert asyncio.run(scenario()) == 504


def test_silent_model_stops_the_loop():
    silent = httpx.MockTransport(
        lambda req: httpx.Response(
            200, json={"choices": [{"message": {"content": "no"}}]}
        )
    )

    async def scenario():
        policy = ModelPolicy("fake", "t", silent)
        await DecisionAgent(InMemoryRunStore(), provider=policy).run(sample())

    with pytest.raises(AgentStopped, match="invalid_calls"):
        asyncio.run(scenario())


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_PROVIDER_TEST") != "1",
    reason="explicit live model opt-in required",
)
def test_live_provider():
    """Smoke test against a real OpenAI-compatible endpoint (OpenAI, or vLLM)."""

    async def scenario():
        policy = provider_from_env()
        return await DecisionAgent(InMemoryRunStore(), provider=policy).run(
            sample(
                objective="Help the customer finish onboarding",
                context={"name": "Sam", "details": "Stalled at data import"},
                documents=[
                    {
                        "id": "playbook",
                        "text": "A guided twenty minute session walks customers "
                        "through data import and most finish setup the same day.",
                    }
                ],
            )
        )

    result = asyncio.run(scenario())
    assert result.steps[-1].tool == "submit_decision"
    assert result.generation["output_tokens"] > 0


def test_environment_configuration(monkeypatch):
    monkeypatch.delenv("AGENT_MODE", raising=False)
    assert provider_from_env() is None
    monkeypatch.setenv("AGENT_MODE", "typo")
    with pytest.raises(ValueError, match="AGENT_MODE"):
        provider_from_env()
    monkeypatch.setenv("AGENT_MODE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setenv("OPENAI_MODEL", "test")
    for name in ("OPENAI_BASE_URL", "OPENAI_TEMPERATURE", "OPENAI_EXTRA_BODY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OPENAI_TURN_DEADLINE_SECONDS", raising=False)
    policy = provider_from_env()
    assert policy.url == DEFAULT_BASE_URL + "/chat/completions"
    assert (policy.temperature, policy.extra_body, policy.deadline) == (None, {}, 30)
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    assert provider_from_env().url == DEFAULT_BASE_URL + "/chat/completions"
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:9000/v1/")
    monkeypatch.setenv("OPENAI_TEMPERATURE", "0")
    monkeypatch.setenv("OPENAI_EXTRA_BODY", '{"top_k": 1}')
    monkeypatch.setenv("OPENAI_TURN_DEADLINE_SECONDS", "45")
    policy = provider_from_env()
    assert policy.url == "http://localhost:9000/v1/chat/completions"
    assert (policy.temperature, policy.extra_body, policy.deadline) == (
        0.0,
        {"top_k": 1},
        45.0,
    )
