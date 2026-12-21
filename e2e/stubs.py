"""Test-only services for e2e/run.sh. Never used by the application itself.

webhook: HTTPS sink on :8443 that deduplicates on Idempotency-Key, like a receiver that
         is safe to redeliver to. POST /receive processes a delivery once per key;
         GET /received lists processed deliveries, GET /stats counts them per key.
         POST /control {"hang_next": seconds} makes the next delivery be processed and
         then not answered for that long, to simulate a crash mid-dispatch.
model:   Chat Completions stub on :8080 that plays a tool-calling model: it searches,
         reads the signals, then submits a decision citing the top result.
         GET /requests lists what it was sent. It applies the request checks the
         application relies on (auth, strict function tools, tool_choice required,
         no parallel calls).
"""

import argparse
import json
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API_KEY = "e2e-model-key"
STRICT_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "description",
}
RECORDS: list[dict] = []
PER_KEY: dict[str, dict[str, int]] = {}
CONTROL = {"hang_next": 0.0}
LOCK = threading.Lock()


def keywords(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            children = value.values() if key == "properties" else [value]
            for child in children:
                yield from keywords(child)


def strict_problems(schema: dict) -> list[str]:
    problems = []
    if set(keywords(schema)) - STRICT_KEYWORDS:
        problems.append("unsupported schema keyword")
    if schema.get("additionalProperties") is not False or set(
        schema.get("required", [])
    ) != set(schema.get("properties", {})):
        problems.append("strict schemas require every property and no extras")
    return problems


def schema_problems(payload: dict) -> list[str]:
    """The request checks the application relies on from a real endpoint."""
    problems = []
    tools = payload.get("tools") or []
    if not tools:
        problems.append("tools required")
    if payload.get("tool_choice") != "required":
        problems.append("tool_choice must be required")
    if payload.get("parallel_tool_calls") is not False:
        problems.append("parallel tool calls must be disabled")
    for tool in tools:
        function = tool.get("function", {})
        if tool.get("type") != "function" or function.get("strict") is not True:
            problems.append("strict function tools required")
        problems += strict_problems(function.get("parameters", {}))
    return problems


def turn(messages: list[dict]) -> tuple[str, dict]:
    """A scripted model: search, read signals, then submit citing the top result."""
    brief = json.loads(messages[1]["content"])
    observations = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if not observations:
        return "search_documents", {"query": brief["objective"]}
    if len(observations) == 1:
        return "get_customer_signals", {}
    results = observations[0].get("results", [])
    cited = [results[0]["document_id"]] if results else []
    reference = f" [{cited[0]}]" if cited else ""
    name = brief["customer"]["name"]
    return "submit_decision", {
        "plan": ["Searched the playbook", "Read the outcome signals", "Chose one step"],
        "action": "Offer a guided onboarding session",
        "message": f"Hi {name}, a short guided session can unblock setup{reference}.",
        "citations": cited,
        "follow_up": "Review the guided session offer",
    }


class Handler(BaseHTTPRequestHandler):
    mode = "webhook"

    def log_message(self, *args):
        pass

    def reply(self, code: int, body) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/received", "/requests"):
            with LOCK:
                return self.reply(200, list(RECORDS))
        if self.path == "/stats":
            with LOCK:
                return self.reply(200, {"per_key": PER_KEY})
        if self.path == "/health":
            return self.reply(200, {"status": "ok"})
        self.reply(404, {"detail": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if self.mode == "webhook" and self.path == "/control":
            with LOCK:
                CONTROL["hang_next"] = float(body["hang_next"])
            return self.reply(200, CONTROL)
        if self.mode == "webhook" and self.path == "/receive":
            key = self.headers.get("Idempotency-Key")
            with LOCK:
                counts = PER_KEY.setdefault(key, {"processed": 0, "duplicates": 0})
                duplicate = counts["processed"] > 0
                counts["duplicates" if duplicate else "processed"] += 1
                if not duplicate:
                    RECORDS.append({"idempotency_key": key, "body": body})
                hang, CONTROL["hang_next"] = CONTROL["hang_next"], 0.0
            if hang:
                time.sleep(hang)  # Processed, but the sender never hears back in time.
            return self.reply(200, {"received": True, "duplicate": duplicate})
        if self.mode == "model" and self.path == "/v1/chat/completions":
            return self.model(body)
        self.reply(404, {"detail": "not found"})

    def model(self, payload: dict) -> None:
        authorized = self.headers.get("Authorization") == f"Bearer {API_KEY}"
        problems = schema_problems(payload)
        messages = payload.get("messages", [])
        failing = len(messages) > 1 and "stub-fail" in messages[1]["content"]
        with LOCK:
            RECORDS.append(
                {
                    "model": payload.get("model"),
                    "authorized": authorized,
                    "schema_problems": problems,
                    "turn": sum(m["role"] == "tool" for m in messages),
                    "forced_failure": failing,
                }
            )
        if not authorized:
            return self.reply(401, {"error": {"message": "invalid api key"}})
        if problems:
            return self.reply(400, {"error": {"message": "; ".join(problems)}})
        if failing:
            return self.reply(503, {"error": {"message": "overloaded"}})
        name, arguments = turn(messages)
        self.reply(
            200,
            {
                "id": f"chatcmpl-e2e-{len(RECORDS)}",
                "object": "chat.completion",
                "model": payload.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{len(RECORDS)}",
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(arguments),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": len(json.dumps(messages)) // 4,
                    "completion_tokens": len(json.dumps(arguments)) // 4,
                },
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["webhook", "model"])
    parser.add_argument("--cert")
    parser.add_argument("--key")
    args = parser.parse_args()
    Handler.mode = args.mode
    port = 8443 if args.mode == "webhook" else 8080
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    if args.mode == "webhook":
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.cert, args.key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
