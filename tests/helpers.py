import json

import httpx

from app.models import AgentRequest


def make_request(**changes) -> AgentRequest:
    return AgentRequest.model_validate(
        {
            "objective": "alpha beta",
            "context": {"details": "alpha"},
            **changes,
        }
    )


def chat(calls: list[tuple[str, dict]], text: str | None = None) -> dict:
    """A Chat Completions response that calls the given tools."""
    return {
        "choices": [
            {
                "finish_reason": "tool_calls" if calls else "stop",
                "message": {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": [
                        {
                            "id": f"call_{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for index, (name, args) in enumerate(calls)
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def scripted_model(script: list[list[tuple[str, dict]]], seen: list | None = None):
    """A transport that answers successive turns from `script`, recording requests."""
    turns = iter(script)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(200, json=chat(next(turns)))

    return httpx.MockTransport(handler)
