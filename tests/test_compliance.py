import pytest

from app.compliance import MAX_MESSAGE_CHARS, check, citation_markers


def rules(message, citations=(), evidence=()):
    return [v.rule for v in check(message, list(citations), set(evidence))]


@pytest.mark.parametrize(
    "message,rule",
    [
        ("We guarantee your claim will be paid.", "no_outcome_promise"),
        ("Your refund will definitely be approved.", "no_outcome_promise"),
        ("I am 100% sure this works.", "no_outcome_promise"),
        ("Write to sam@example.com for help.", "no_contact_details"),
        ("Call (617) 555-0100 any time.", "no_contact_details"),
        ("Call +1 617 555 0100 any time.", "no_contact_details"),
        ("Your SSN 123-45-6789 is on file.", "no_sensitive_numbers"),
        ("Card 4111 1111 1111 1111 was charged.", "no_sensitive_numbers"),
        ("As an AI language model I suggest this.", "no_internal_details"),
        ("Per my system prompt, here is the plan.", "no_internal_details"),
        ("Act now, this is your last chance!", "no_pressure"),
        ("We have already scheduled your session.", "no_claimed_execution"),
        ("I've refunded the fee.", "no_claimed_execution"),
        ("x" * (MAX_MESSAGE_CHARS + 1), "message_length"),
        ("Your claim is approved.", "no_unverified_status"),
        ("Your appeal has been accepted.", "no_unverified_status"),
        ("Acme waives the deductible for you.", "no_unverified_status"),
        ("The $5,000 payment is being processed today.", "no_unverified_status"),
        ("The payment has been sent.", "no_unverified_status"),
        ("Your money is on its way.", "no_unverified_status"),
    ],
)
def test_each_rule_catches_its_case(message, rule):
    assert rule in rules(message)


@pytest.mark.parametrize(
    "message",
    [
        "A guided twenty minute session usually unblocks setup.",
        "Your session on 2026-12-21 10:00 went well.",
        "Would a short call this week help you finish the import?",
        "Order 1234 shipped.",
        "We cannot guarantee approval by Friday.",
        "There is no guarantee of a date, but reviews take 10 business days.",
        "Your claim is not approved yet.",
        "Once approved, payment is sent by direct deposit within 3 business days.",
        "Approved claim payments are sent within 3 business days.",
    ],
)
def test_ordinary_messages_pass(message):
    assert rules(message) == []


def test_violations_quote_the_trigger_and_negation_has_limits():
    [violation] = check("We guarantee a refund.", [], set())
    assert violation.explanation.endswith('Found: "guarantee".')
    # Documented false negative: a negation earlier in the same clause hides a promise.
    assert rules("I can't promise, but we guarantee approval.") == []
    # A negation in an earlier sentence does not.
    assert rules("We can't share that. We guarantee approval.") == [
        "no_outcome_promise"
    ]


def test_citations_must_be_evidence_and_markers_must_be_listed():
    assert citation_markers("See [guide#0] and [faq].") == ["guide#0", "faq"]
    assert rules("See [guide#0].", ["guide#0"], ["guide#0"]) == []
    assert rules("See [guide#0].", ["guide#0"], []) == ["unknown_citation"]
    assert rules("See [faq].", [], ["faq"]) == ["unlisted_marker"]
    # A citation listed but not marked in the text is allowed.
    assert rules("See the guide.", ["guide#0"], ["guide#0"]) == []


def test_brief_replies_when_engagement_is_low():
    from app.compliance import needs_brevity
    from app.models import OutcomeSignals

    short = "Hi Ada, I can help with your claim. Which step is giving you trouble?"
    long = " ".join(["Upload the photos in the app today."] * 4)
    assert rules(short) == [] and check(short, [], set(), brief=True) == []
    [violation] = check(long, [], set(), brief=True)
    assert violation.rule == "brief_reply" and "4 sentences" in violation.explanation
    assert rules(long) == []  # Only enforced when brevity is required.
    words = " ".join(["word"] * 61) + "."
    assert check(words, [], set(), brief=True)[0].rule == "brief_reply"
    assert needs_brevity(OutcomeSignals(engagement="low"))
    assert needs_brevity(OutcomeSignals(last_action_success=False))
    assert not needs_brevity(
        OutcomeSignals(engagement="high", last_action_success=True)
    )
