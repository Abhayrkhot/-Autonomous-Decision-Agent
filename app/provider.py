"""Model policy over the OpenAI-compatible Chat Completions API with tool calling.

The same wire format is served by OpenAI and by open-model servers such as vLLM, so
one client covers both. Each turn sends the conversation and the strict tool
schemas with `tool_choice: required` (the model must act through a tool) and
`parallel_tool_calls: false`. Calls are bounded: four in flight per process, at most
three attempts on 429, 5xx and transport errors, and a deadline per turn. What comes
back is parsed defensively; the loop then validates every tool call like any input.
"""

import asyncio
import json
import os
from typing import Any
from urllib.parse import urlsplit

import httpx

from app.loop import ToolCall, Turn
from app.telemetry import PROVIDER_REQUESTS, PROVIDER_TOKENS, tracer
from app.tools import ToolSpec

PROMPT_VERSION = "agent-v2.3"
DEFAULT_BASE_URL = "https://api.openai.com/v1"


class ProviderError(RuntimeError):
    pass


class ModelPolicy:
    def __init__(
        self,
        api_key: str,
        model: str,
        transport: httpx.AsyncBaseTransport | None = None,
        deadline: float = 30,
        attempts: int = 3,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float | None = None,
        max_output_tokens: int = 1500,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        if (
            not api_key
            or not model
            or type(attempts) is not int
            or not 1 <= attempts <= 3
            or deadline <= 0
            or max_output_tokens < 1
        ):
            raise ValueError(
                "Provider requires key, model and valid bounded retry settings"
            )
        endpoint = urlsplit(base_url)
        if endpoint.scheme not in ("http", "https") or not endpoint.netloc:
            raise ValueError("Provider base URL must be an http(s) URL")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model, self.name = api_key, model, model
        self.transport, self.deadline, self.attempts = transport, deadline, attempts
        self.temperature, self.max_output_tokens = temperature, max_output_tokens
        self.extra_body = extra_body or {}
        self.slots = asyncio.Semaphore(4)

    async def next_turn(self, messages: list[dict], tools: list[ToolSpec]) -> Turn:
        with tracer.start_as_current_span("gen_ai.chat") as span:
            span.set_attribute("gen_ai.request.model", self.model)
            try:
                async with asyncio.timeout(self.deadline), self.slots:
                    turn = await self._complete(messages, tools)
            except (TimeoutError, httpx.HTTPError) as exc:
                PROVIDER_REQUESTS.labels("error").inc()
                raise ProviderError("Model provider unavailable") from exc
            except ProviderError:
                PROVIDER_REQUESTS.labels("error").inc()
                raise
            PROVIDER_REQUESTS.labels("ok").inc()
            for kind, count in (
                ("input", turn.input_tokens),
                ("output", turn.output_tokens),
            ):
                PROVIDER_TOKENS.labels(kind).inc(count)
                span.set_attribute(f"gen_ai.usage.{kind}_tokens", count)
            return turn

    def payload(self, messages: list[dict], tools: list[ToolSpec]) -> dict:
        body = {
            **self.extra_body,
            "model": self.model,
            "messages": messages,
            "tools": [spec.schema() for spec in tools],
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    async def _complete(self, messages: list[dict], tools: list[ToolSpec]) -> Turn:
        async with httpx.AsyncClient(
            transport=self.transport, timeout=self.deadline
        ) as client:
            response = await self._post(client, self.payload(messages, tools))
            if response.status_code != 200:
                raise ProviderError("Model provider rejected request")
            try:
                body = response.json()
                [choice] = body["choices"]
                if choice.get("finish_reason") == "length":
                    raise ValueError("Output truncated")
                message = choice["message"]
                calls = [
                    ToolCall(
                        id=str(call["id"]),
                        name=str(call["function"]["name"]),
                        arguments=str(call["function"]["arguments"]),
                    )
                    for call in message.get("tool_calls") or []
                    if call.get("type", "function") == "function"
                ]
                usage = body.get("usage") or {}
                return Turn(
                    calls=calls,
                    text=message.get("content"),
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                )
            except (ValueError, KeyError, TypeError) as exc:
                raise ProviderError("Model provider returned invalid output") from exc

    async def _post(self, client: httpx.AsyncClient, payload: dict) -> httpx.Response:
        """Retry throttling, server errors and transport failures a bounded number of times."""
        attempt = 0
        while True:
            attempt += 1
            try:
                response = await client.post(
                    self.url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    response.raise_for_status()
                return response
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt >= self.attempts:
                    raise ProviderError("Model provider retry limit reached") from None
                await asyncio.sleep(0.05 * 2 ** (attempt - 1))


def provider_from_env() -> ModelPolicy | None:
    """Build the configured model policy; deterministic mode needs no model access."""
    mode = os.getenv("AGENT_MODE", "deterministic")
    if mode == "deterministic":
        return None
    if mode != "openai":
        raise ValueError("Unknown AGENT_MODE")
    temperature = os.getenv("OPENAI_TEMPERATURE")
    extra = os.getenv("OPENAI_EXTRA_BODY")
    return ModelPolicy(
        os.environ.get("OPENAI_API_KEY", ""),
        os.environ.get("OPENAI_MODEL", ""),
        # Compose passes unset optional settings as empty strings.
        base_url=os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
        temperature=float(temperature) if temperature else None,
        deadline=float(os.getenv("OPENAI_TURN_DEADLINE_SECONDS") or 30),
        extra_body=json.loads(extra) if extra else None,
    )
