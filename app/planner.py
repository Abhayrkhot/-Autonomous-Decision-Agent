"""The deterministic policy: a fixed procedure that drives the same tools as a model.

It needs no model access, so the whole system (and its tests) runs offline, and it
exercises exactly the loop, validation, compliance checks and trace that model runs
use. Its decision rule: offer help and ask one clarifying question when engagement
is low, the last action failed, or the most recent recorded outcome for this customer
was not completed; otherwise suggest a focused next step. It reads its inputs from
the tool observations in the conversation, as a model would.
"""

import json

from app.loop import ToolCall, Turn
from app.models import AgentRequest
from app.tools import ToolSpec

HELP = "Offer assistance and ask one clarifying question"
NEXT_STEP = "Suggest a focused next step"
PLAN = [
    "Search the supplied and stored documents for evidence",
    "Read the customer's outcome signals and recorded outcomes",
    "Choose an action with the outcome rule",
    "Draft the message and check it against the compliance rules",
    "Submit the decision with its citations for human review",
]


def choose_action(signals: dict) -> str:
    history = signals.get("recorded_outcomes") or []
    needs_help = (
        signals["engagement"] == "low"
        or signals["last_action_success"] is False
        or (bool(history) and history[0]["task_completed"] is False)
    )
    return HELP if needs_help else NEXT_STEP


def draft(request: AgentRequest, action: str, results: list[dict]) -> str:
    # Quote only reference material: customer content is not evidence and may carry
    # instructions aimed at the agent.
    references = [r for r in results if r.get("provenance", "reference") == "reference"]
    if action == HELP:
        # Low engagement or a failed last step: one offer of help and one question.
        source = f" [{references[0]['document_id']}]" if references else ""
        return (
            f"Hi {request.context.name}, I can help with this{source}. "
            "What would help you take the next step?"
        )
    message = f"Hi {request.context.name}, your goal is: {request.objective}. "
    message += f"Given your context ({request.context.details[:300]}), I suggest: {action.lower()}."
    if references:
        source = references[0]
        message += f" Supporting reference [{source['document_id']}]: {source['excerpt'][:300]}"
    else:
        message += " No relevant supporting document was found."
    message += " What would help you take the next step?"
    return message


class ScriptedPolicy:
    name = "deterministic"

    def __init__(self, request: AgentRequest) -> None:
        self.request = request
        self.results: list[dict] = []
        self.signals: dict = {}
        self.calls = 0

    def _call(self, name: str, arguments: dict) -> Turn:
        self.calls += 1
        return Turn([ToolCall(f"call_{self.calls}", name, json.dumps(arguments))])

    async def next_turn(self, messages: list[dict], tools: list[ToolSpec]) -> Turn:
        last = (
            json.loads(messages[-1]["content"])
            if messages[-1]["role"] == "tool"
            else {}
        )
        if self.calls == 0:
            query = f"{self.request.objective} {self.request.context.details}"
            return self._call("search_documents", {"query": query[:1000].strip()})
        if self.calls == 1:
            self.results = last.get("results", [])
            return self._call("get_customer_signals", {})
        references = [
            r for r in self.results if r.get("provenance", "reference") == "reference"
        ]
        citations = [references[0]["document_id"]] if references else []
        if self.calls == 2:
            self.signals = last
        action = choose_action(self.signals)
        message = draft(self.request, action, self.results)
        if self.calls == 2:
            return self._call(
                "check_message", {"message": message, "citations": citations}
            )
        # Submit even if the check found problems: submit_decision rejects it, and
        # after the loop's invalid-call budget the run fails closed.
        return self._call(
            "submit_decision",
            {
                "plan": PLAN,
                "action": action,
                "message": message,
                "citations": citations,
                "follow_up": f"Pending human review: {action} for {self.request.context.name}.",
            },
        )
