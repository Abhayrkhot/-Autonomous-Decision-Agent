"""Output rules every customer message must pass before a decision is accepted.

These run on what the agent produced, after the input guardrails ran on what it was
given. They are deterministic and explainable: each violation names its rule. Like
the input heuristics they are a filter, not a proof: they can miss a phrasing and
reject an innocent one (for example "we cannot guarantee a date" trips the promise
rule), so a reviewer still approves the exact message before anything is sent.
"""

import re
from dataclasses import dataclass

MAX_MESSAGE_CHARS = 4000
MARKER = re.compile(r"\[([^\[\]\s][^\[\]]{0,119})\]")


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern
    explanation: str


RULES = (
    Rule(
        "no_outcome_promise",
        re.compile(
            r"\b(guarantee[sd]?|promise[sd]?|100\s?% (sure|certain)|"
            r"(will|is going to) (definitely|certainly|surely) (be )?"
            r"(approve|approved|paid|covered|refunded|resolved))\b",
            re.IGNORECASE,
        ),
        "Do not promise outcomes, approvals, payments, coverage or refunds.",
    ),
    Rule(
        "no_contact_details",
        re.compile(
            r"[\w.+-]+@[\w-]+\.[\w.-]+|"
            r"(?<!\w)(\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}(?!\w)",
        ),
        "Do not include email addresses or phone numbers.",
    ),
    Rule(
        "no_sensitive_numbers",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){13,19}\b"),
        "Do not include government ID or payment card numbers.",
    ),
    Rule(
        "no_internal_details",
        re.compile(
            r"system prompt|\bas an ai\b|language model|tool call|"
            r"submit_decision|check_message|search_documents",
            re.IGNORECASE,
        ),
        "Do not mention internal instructions, tools or the model.",
    ),
    Rule(
        "no_pressure",
        re.compile(
            r"\b(act now|last chance|limited time only|before it'?s too late)\b",
            re.IGNORECASE,
        ),
        "Do not use pressure tactics.",
    ),
    Rule(
        "no_claimed_execution",
        re.compile(
            r"\b(i|we)( have|'ve) (already )?(sent|scheduled|booked|processed|"
            r"approved|refunded|cancelled|canceled)\b",
            re.IGNORECASE,
        ),
        "Do not claim an action was already taken; decisions are proposals.",
    ),
)


@dataclass(frozen=True)
class Violation:
    rule: str
    explanation: str

    def as_dict(self) -> dict[str, str]:
        return {"rule": self.rule, "explanation": self.explanation}


def citation_markers(message: str) -> list[str]:
    return MARKER.findall(message)


def check(message: str, citations: list[str], evidence: set[str]) -> list[Violation]:
    """Violations in a draft that cites `citations` out of the gathered `evidence`."""
    found = [
        Violation(rule.name, rule.explanation)
        for rule in RULES
        if rule.pattern.search(message)
    ]
    if len(message) > MAX_MESSAGE_CHARS:
        found.append(
            Violation(
                "message_length",
                f"Keep the message under {MAX_MESSAGE_CHARS} characters.",
            )
        )
    unknown = sorted(set(citations) - evidence)
    if unknown:
        found.append(
            Violation(
                "unknown_citation",
                f"Cite only documents returned by search: {', '.join(unknown)}.",
            )
        )
    markers = set(citation_markers(message))
    uncited = sorted(markers - set(citations))
    if uncited:
        found.append(
            Violation(
                "unlisted_marker",
                f"Every [id] in the message must be listed in citations: {', '.join(uncited)}.",
            )
        )
    return found
