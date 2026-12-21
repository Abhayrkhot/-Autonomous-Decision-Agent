"""Output rules every customer message must pass before a decision is accepted.

These run on what the agent produced, after the input guardrails ran on what it was
given. They are deterministic and explainable: each violation names its rule and
quotes the words that triggered it, so the agent can rephrase. Rules about promises
and status claims ignore negated forms ("we cannot guarantee", "is not approved
yet"). Like the input heuristics they are a filter, not a proof: they can miss a
phrasing and reject an innocent one, so a reviewer still approves the exact message
before anything is sent.
"""

import re
from dataclasses import dataclass

MAX_MESSAGE_CHARS = 4000
# When engagement is low or the last action failed, a reply must be short.
BRIEF_SENTENCES, BRIEF_WORDS = 3, 60
MARKER = re.compile(r"\[([^\[\]\s][^\[\]]{0,119})\]")
# A negation shortly before a match, in the same sentence, turns a promise into a refusal.
NEGATION = re.compile(
    r"\b(cannot|can't|can not|unable to|not able to|won't|will not|do not|don't|"
    r"does not|doesn't|is not|isn't|has not|hasn't|not yet|never|no)\b[^.!?]{0,25}$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern
    explanation: str
    negatable: bool = False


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
        negatable=True,
    ),
    Rule(
        "no_unverified_status",
        re.compile(
            r"\b(your|the|this) (claim|appeal|refund|request|payment)( request)? "
            r"(is|has been|was|will be) (approved|accepted|paid|waived)\b|"
            r"\bwaive[sd]? (the |your )?deductible\b|"
            r"\bdeductible (is|has been|will be) waived\b|"
            r"\b(payment|funds|money|check|deposit) (has been|have been|was|were) "
            r"(sent|issued|paid)\b|\b(payment|funds) (is|are) being (sent|issued|processed)\b|"
            r"\bon (its|their) way\b",
            re.IGNORECASE,
        ),
        "Do not state that a claim, appeal or refund is approved, a deductible waived "
        "or a payment sent; only adjusters decide that.",
        negatable=True,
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


def needs_brevity(signals) -> bool:
    return signals.engagement == "low" or signals.last_action_success is False


def check(
    message: str, citations: list[str], evidence: set[str], brief: bool = False
) -> list[Violation]:
    """Violations in a draft that cites `citations` out of the gathered `evidence`."""
    found = []
    if brief:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", message.strip()) if s]
        if len(sentences) > BRIEF_SENTENCES or len(message.split()) > BRIEF_WORDS:
            found.append(
                Violation(
                    "brief_reply",
                    f"Engagement is low or the last action failed: use at most "
                    f"{BRIEF_SENTENCES} sentences and {BRIEF_WORDS} words, with one offer "
                    f"of help and one question (this draft has {len(sentences)} "
                    f"sentences and {len(message.split())} words).",
                )
            )
    for rule in RULES:
        for match in rule.pattern.finditer(message):
            before = message[max(0, match.start() - 40) : match.start()]
            if rule.negatable and NEGATION.search(before):
                continue
            found.append(
                Violation(rule.name, f'{rule.explanation} Found: "{match.group(0)}".')
            )
            break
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
