import asyncio
import json
import os
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from app.actions import (
    RECONCILER,
    ActionError,
    ActionService,
    Approval,
    Resolution,
    action_service_from_env,
)
from app.agent import DecisionAgent
from app.auth import Principal
from app.main import create_app
from app.models import AgentRequest
from app.postgres import PostgresRunStore, migrate
from app.worker import maintain

DSN = os.getenv("TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL required"),
]
WEBHOOK = "https://sandbox.invalid"


async def open_store() -> PostgresRunStore:
    await migrate(DSN)
    store = PostgresRunStore(DSN)
    await store.open()
    async with store.pool.connection() as conn:
        # Settle leftovers from other tests so each reconcile sees only its own actions.
        await conn.execute(
            "UPDATE actions SET status='unknown' WHERE status='dispatching'"
        )
    return store


async def approved(store, service, principal):
    run = await DecisionAgent(store).run(
        AgentRequest(objective="help", context={"details": "help"}),
        principal.owner_id,
    )
    action = await service.propose(run.run_id, principal)
    return await service.approve(
        action.action_id, Approval(digest=action.digest, decision="approve"), principal
    )


async def crash_mid_dispatch(service, action, principal):
    """Leave the action exactly as a process killed during the webhook call would."""
    dispatching = await service.transition(
        action.action_id, principal, "approved", "dispatching"
    )
    async with service.store.pool.connection() as conn:
        await conn.execute(
            "UPDATE actions SET dispatch_started_at=now()-interval '1 hour' WHERE action_id=%s",
            (action.action_id,),
        )
    return dispatching


async def events(store, action_id):
    async with store.pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT actor, event FROM action_audit WHERE action_id=%s ORDER BY event_id",
            (action_id,),
        )
        return [tuple(row) for row in await cursor.fetchall()]


def reviewer():
    return Principal(owner_id=str(uuid4()), actor="rita", role="reviewer")


def test_configuration_bounds(monkeypatch):
    for kwargs in [
        {"delivery_timeout": 0},
        {"delivery_timeout": 60, "stale_after": 60},
        {"max_attempts": 0},
    ]:
        with pytest.raises(ValueError):
            ActionService(None, **kwargs)
    monkeypatch.setenv("ACTION_WEBHOOK_URL", "")
    assert action_service_from_env(None).webhook is None
    monkeypatch.setenv("ACTION_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("ACTION_WEBHOOK_IDEMPOTENT", "true")
    monkeypatch.setenv("ACTION_DELIVERY_TIMEOUT_SECONDS", "2")
    monkeypatch.setenv("ACTION_DISPATCH_STALE_SECONDS", "5")
    service = action_service_from_env(None)
    assert (service.webhook, service.idempotent) == (WEBHOOK, True)
    assert (service.delivery_timeout, service.stale_after) == (2, 5)


def test_crash_without_idempotent_receiver_becomes_unknown_for_review():
    async def scenario():
        store = await open_store()
        calls = []
        service = ActionService(
            store,
            WEBHOOK,
            httpx.MockTransport(lambda req: calls.append(req) or httpx.Response(200)),
        )
        principal = reviewer()
        try:
            action = await approved(store, service, principal)
            await crash_mid_dispatch(service, action, principal)
            listed = await service.attention(principal, "dispatching")
            assert [item.action_id for item in listed] == [action.action_id]
            [settled] = [
                item
                for item in await service.reconcile()
                if item.action_id == action.action_id
            ]
            # The side effect may have happened: it is never repeated.
            assert settled.status == "unknown" and calls == []
            assert await service.reconcile() == []
            assert (await events(store, action.action_id))[-1] == (
                RECONCILER,
                "unknown",
            )
            listed = await service.attention(principal, "unknown")
            assert [item.action_id for item in listed] == [action.action_id]
            with pytest.raises(ActionError, match="Reviewer"):
                await service.attention(
                    principal.model_copy(update={"role": "user"}), "unknown"
                )
            with pytest.raises(ActionError, match="Reviewer"):
                await service.resolve(
                    action.action_id,
                    Resolution(outcome="sent"),
                    principal.model_copy(update={"role": "user"}),
                )
            resolved = await service.resolve(
                action.action_id, Resolution(outcome="not_sent"), principal
            )
            assert resolved.status == "not_sent"
            assert (await events(store, action.action_id))[-1] == ("rita", "not_sent")
            with pytest.raises(ActionError):
                await service.resolve(
                    action.action_id, Resolution(outcome="sent"), principal
                )
        finally:
            await store.close()

    asyncio.run(scenario())


def test_idempotent_receiver_is_redelivered_with_the_same_key():
    async def scenario():
        store = await open_store()
        keys = []

        def receiver(req):
            keys.append(req.headers["Idempotency-Key"])
            return httpx.Response(200)

        service = ActionService(
            store, WEBHOOK, httpx.MockTransport(receiver), idempotent=True
        )
        principal = reviewer()
        try:
            action = await approved(store, service, principal)
            await crash_mid_dispatch(service, action, principal)
            await maintain(store, service)
            current = await service.get(action.action_id, principal)
            assert current.status == "sent" and current.dispatch_attempts == 2
            assert keys == [str(action.action_id)]
            assert (await events(store, action.action_id))[-2:] == [
                ("rita", "dispatching"),
                (RECONCILER, "sent"),
            ]
        finally:
            await store.close()

    asyncio.run(scenario())


def test_idempotent_failures_retry_until_attempts_run_out():
    async def scenario():
        store = await open_store()
        calls = []

        def unavailable(req):
            calls.append(req)
            raise httpx.ConnectError("receiver down")

        service = ActionService(
            store,
            WEBHOOK,
            httpx.MockTransport(unavailable),
            idempotent=True,
            max_attempts=3,
        )
        principal = reviewer()
        try:
            action = await approved(store, service, principal)
            first = await service.deliver(action.action_id, principal)
            # Safe to repeat, so the action waits for the reconciler, not a reviewer.
            assert (first.status, first.dispatch_attempts) == ("dispatching", 1)
            statuses = []
            for _ in range(2):
                async with store.pool.connection() as conn:
                    await conn.execute(
                        "UPDATE actions SET dispatch_started_at=now()-interval '1 hour' WHERE action_id=%s",
                        (action.action_id,),
                    )
                [item] = [
                    item
                    for item in await service.reconcile()
                    if item.action_id == action.action_id
                ]
                statuses.append((item.status, item.dispatch_attempts))
            assert statuses == [("dispatching", 2), ("unknown", 3)]
            assert len(calls) == 3
            assert [event for _, event in await events(store, action.action_id)] == [
                "proposed",
                "approved",
                "dispatching",
                "delivery_failed",
                "delivery_failed",
                "unknown",
            ]
        finally:
            await store.close()

    asyncio.run(scenario())


def test_late_original_attempt_cannot_overwrite_a_redelivery():
    async def scenario():
        store = await open_store()
        service = ActionService(
            store,
            WEBHOOK,
            httpx.MockTransport(lambda req: httpx.Response(200)),
            idempotent=True,
        )
        principal = reviewer()
        try:
            action = await approved(store, service, principal)
            original = await crash_mid_dispatch(service, action, principal)
            await service.reconcile()
            # The first attempt's process wakes up and reports a failure afterwards.
            late = await service._settle(original, "unknown", "rita", "unknown")
            assert (late.status, late.dispatch_attempts) == ("sent", 2)
        finally:
            await store.close()

    asyncio.run(scenario())


def test_attention_and_resolution_api(monkeypatch):
    owner = str(uuid4())
    user, reviewer_token = "u" * 32, "r" * 32
    monkeypatch.setenv(
        "API_TOKENS_JSON",
        json.dumps(
            {
                user: {"owner_id": owner, "actor": "ursula"},
                reviewer_token: {
                    "owner_id": owner,
                    "actor": "rita",
                    "role": "reviewer",
                },
            }
        ),
    )
    monkeypatch.setenv("DATABASE_URL", DSN)
    monkeypatch.setenv("ACTION_WEBHOOK_URL", WEBHOOK)
    as_user = {"Authorization": f"Bearer {user}"}
    as_reviewer = {"Authorization": f"Bearer {reviewer_token}"}
    with TestClient(create_app()) as client:
        run_id = client.post(
            "/agent/run",
            json={"objective": "help", "context": {"details": "help"}},
            headers=as_user,
        ).json()["run_id"]
        action = client.post(f"/agent/runs/{run_id}/actions", headers=as_user).json()
        client.post(
            f"/actions/{action['action_id']}/approval",
            json={"digest": action["digest"], "decision": "approve"},
            headers=as_reviewer,
        )

        async def crash():
            store = PostgresRunStore(DSN)
            await store.open()
            try:
                service = ActionService(store, WEBHOOK)
                principal = Principal(owner_id=owner, actor="rita", role="reviewer")
                current = await service.get(action["action_id"], principal)
                await crash_mid_dispatch(service, current, principal)
                await service.reconcile()
            finally:
                await store.close()

        client.portal.call(crash)
        assert client.get("/actions?status=unknown", headers=as_user).status_code == 403
        assert (
            client.get("/actions?status=sent", headers=as_reviewer).status_code == 422
        )
        listed = client.get("/actions?status=unknown", headers=as_reviewer).json()
        assert [item["action_id"] for item in listed] == [action["action_id"]]
        url = f"/actions/{action['action_id']}/resolution"
        assert (
            client.post(url, json={"outcome": "sent"}, headers=as_user).status_code
            == 403
        )
        resolved = client.post(url, json={"outcome": "sent"}, headers=as_reviewer)
        assert resolved.json()["status"] == "sent"
        assert (
            client.post(url, json={"outcome": "sent"}, headers=as_reviewer).status_code
            == 409
        )
