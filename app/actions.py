"""Human-reviewed immutable outbox actions with conservative delivery semantics.

Delivery is at most once unless the receiver is declared idempotent. Every dispatch
attempt is stamped (`dispatch_started_at`, `dispatch_attempts`), so an attempt that a
crash or a lost database write leaves in `dispatching` is found by `reconcile`, which
workers run periodically:

* idempotent receiver: redeliver with the same Idempotency-Key, up to `max_attempts`;
* otherwise: never repeat an ambiguous side effect; mark it `unknown` for a reviewer,
  who settles it as `sent` or `not_sent` after checking the receiving system.

Settling an attempt is fenced by its attempt number, so a slow original delivery can
never overwrite the outcome of a later redelivery.
"""

import asyncio
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID, uuid4

import httpx
from psycopg.types.json import Jsonb
from pydantic import Field

from app.auth import Principal
from app.errors import Forbidden, NotFound
from app.models import RequestModel, ResponseModel
from app.postgres import PostgresRunStore
from app.telemetry import ACTION_EVENTS, tracer

COLUMNS = "action_id,run_id,owner_id,payload,digest,status,expires_at,dispatch_started_at,dispatch_attempts"
RECONCILER = "system:reconciler"
Status = Literal[
    "pending", "approved", "rejected", "dispatching", "sent", "unknown", "not_sent"
]


class ActionError(ValueError):
    pass


class ActionNotFound(ActionError, NotFound):
    pass


class ActionForbidden(ActionError, Forbidden):
    pass


class Approval(RequestModel):
    digest: str = Field(min_length=64, max_length=64)
    decision: Literal["approve", "reject"]


class Resolution(RequestModel):
    """A reviewer's finding after checking the receiver for an `unknown` delivery."""

    outcome: Literal["sent", "not_sent"]


class Action(ResponseModel):
    action_id: UUID
    run_id: UUID
    owner_id: str
    payload: dict[str, str]
    digest: str
    status: Status
    expires_at: datetime
    dispatch_started_at: datetime | None = None
    dispatch_attempts: int = 0


def decode(row) -> Action:
    return Action(**dict(zip(Action.model_fields, row, strict=True)))


def require_reviewer(principal: Principal) -> None:
    if principal.role != "reviewer":
        raise ActionForbidden("Reviewer role required")


class ActionService:
    def __init__(
        self,
        store: PostgresRunStore,
        webhook: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        idempotent: bool = False,
        delivery_timeout: float = 15,
        stale_after: float = 60,
        max_attempts: int = 3,
    ):
        if webhook and not webhook.startswith("https://"):
            raise ValueError("Action webhook must use HTTPS")
        # A dispatch is only stale once the original attempt has certainly timed out.
        if not 0 < delivery_timeout < stale_after or max_attempts < 1:
            raise ValueError("Delivery timeout must be positive and below stale_after")
        self.store, self.webhook, self.transport = store, webhook, transport
        self.idempotent, self.max_attempts = idempotent, max_attempts
        self.delivery_timeout, self.stale_after = delivery_timeout, stale_after

    async def propose(self, run_id: UUID, principal: Principal) -> Action:
        record = await self.store.get(run_id, principal.owner_id)
        if record is None:
            raise ActionNotFound("Run not found")
        payload = {"run_id": str(run_id), "message": record.response.message}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        action = Action(
            action_id=uuid4(),
            run_id=run_id,
            owner_id=principal.owner_id,
            payload=payload,
            digest=digest,
            status="pending",
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        async with self.store.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO actions (action_id,run_id,owner_id,payload,digest,status,expires_at) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (run_id) DO NOTHING",
                (
                    action.action_id,
                    run_id,
                    principal.owner_id,
                    Jsonb(payload),
                    digest,
                    action.status,
                    action.expires_at,
                ),
            )
            cursor = await conn.execute(
                f"SELECT {COLUMNS} FROM actions WHERE run_id=%s AND owner_id=%s",
                (run_id, principal.owner_id),
            )
            result = decode(await cursor.fetchone())
            if result.action_id == action.action_id:
                await self._audit(conn, action.action_id, principal.actor, "proposed")
        return result

    async def get(self, action_id: UUID, principal: Principal) -> Action:
        async with self.store.pool.connection() as conn:
            cursor = await conn.execute(
                f"SELECT {COLUMNS} FROM actions WHERE action_id=%s AND owner_id=%s",
                (action_id, principal.owner_id),
            )
            row = await cursor.fetchone()
            if not row:
                raise ActionNotFound("Action not found")
            return decode(row)

    async def attention(
        self, principal: Principal, status: Literal["dispatching", "unknown"]
    ) -> list[Action]:
        """The owner's actions in flight or awaiting a reviewer's reconciliation."""
        require_reviewer(principal)
        async with self.store.pool.connection() as conn:
            cursor = await conn.execute(
                f"SELECT {COLUMNS} FROM actions WHERE owner_id=%s AND status=%s ORDER BY dispatch_started_at, action_id LIMIT 100",
                (principal.owner_id, status),
            )
            return [decode(row) for row in await cursor.fetchall()]

    async def transition(
        self,
        action_id: UUID,
        principal: Principal,
        expected: str,
        target: str,
        digest: str | None = None,
    ) -> Action:
        async with self.store.pool.connection() as conn:
            cursor = await conn.execute(
                f"SELECT {COLUMNS} FROM actions WHERE action_id=%s AND owner_id=%s FOR UPDATE",
                (action_id, principal.owner_id),
            )
            row = await cursor.fetchone()
            if not row:
                raise ActionNotFound("Action not found")
            action = decode(row)
            if action.status != expected or (
                digest is not None and digest != action.digest
            ):
                raise ActionError("Action state or digest mismatch")
            if target in (
                "approved",
                "dispatching",
            ) and action.expires_at <= datetime.now(timezone.utc):
                raise ActionError("Action expired")
            stamp = (
                ",dispatch_started_at=now(),dispatch_attempts=dispatch_attempts+1"
                if target == "dispatching"
                else ""
            )
            cursor = await conn.execute(
                f"UPDATE actions SET status=%s{stamp} WHERE action_id=%s RETURNING {COLUMNS}",
                (target, action_id),
            )
            updated = decode(await cursor.fetchone())
            await self._audit(conn, action_id, principal.actor, target)
            return updated

    async def approve(
        self, action_id: UUID, approval: Approval, principal: Principal
    ) -> Action:
        require_reviewer(principal)
        return await self.transition(
            action_id,
            principal,
            "pending",
            "approved" if approval.decision == "approve" else "rejected",
            approval.digest,
        )

    async def resolve(
        self, action_id: UUID, resolution: Resolution, principal: Principal
    ) -> Action:
        require_reviewer(principal)
        return await self.transition(
            action_id, principal, "unknown", resolution.outcome
        )

    async def deliver(self, action_id: UUID, principal: Principal) -> Action:
        if not self.webhook:
            raise ActionError("No action webhook configured")
        with tracer.start_as_current_span("action.deliver") as span:
            span.set_attribute("ada.action_id", str(action_id))
            action = await self.transition(
                action_id, principal, "approved", "dispatching"
            )
            return await self._attempt(action, principal.actor)

    async def reconcile(self, limit: int = 20) -> list[Action]:
        """Settle dispatch attempts left in `dispatching` past their timeout."""
        async with self.store.pool.connection() as conn:
            # Restamping claims the row: other workers skip it until it is stale again.
            cursor = await conn.execute(
                f"UPDATE actions SET dispatch_started_at=now(),dispatch_attempts=dispatch_attempts+1 WHERE action_id IN (SELECT action_id FROM actions WHERE status='dispatching' AND dispatch_started_at < now() - %s * interval '1 second' ORDER BY dispatch_started_at LIMIT %s FOR UPDATE SKIP LOCKED) RETURNING {COLUMNS}",
                (self.stale_after, limit),
            )
            stale = [decode(row) for row in await cursor.fetchall()]
        settled = []
        for action in stale:
            with tracer.start_as_current_span("action.reconcile") as span:
                span.set_attribute("ada.action_id", str(action.action_id))
                span.set_attribute("ada.dispatch_attempt", action.dispatch_attempts)
                if self.idempotent and self.webhook:
                    settled.append(await self._attempt(action, RECONCILER))
                else:
                    settled.append(
                        await self._settle(action, "unknown", RECONCILER, "unknown")
                    )
        return settled

    async def _attempt(self, action: Action, actor: str) -> Action:
        """POST one attempt and record what it proves about delivery."""
        try:
            async with (
                asyncio.timeout(self.delivery_timeout),
                httpx.AsyncClient(
                    transport=self.transport,
                    timeout=self.delivery_timeout,
                    follow_redirects=False,
                ) as client,
            ):
                response = await client.post(
                    self.webhook,
                    json=action.payload,
                    headers={"Idempotency-Key": str(action.action_id)},
                )
            # Only a 2xx confirms receipt; anything else may still have been processed.
            delivered = response.is_success
        except (httpx.HTTPError, TimeoutError):
            delivered = False
        if delivered:
            return await self._settle(action, "sent", actor, "sent")
        if self.idempotent and action.dispatch_attempts < self.max_attempts:
            # Safe to repeat: leave it dispatching for the reconciler's next attempt.
            return await self._settle(action, "dispatching", actor, "delivery_failed")
        # Delivery may have happened: never repeat an ambiguous side effect.
        return await self._settle(action, "unknown", actor, "unknown")

    async def _settle(
        self, action: Action, status: str, actor: str, event: str
    ) -> Action:
        async with self.store.pool.connection() as conn:
            cursor = await conn.execute(
                f"UPDATE actions SET status=%s WHERE action_id=%s AND status='dispatching' AND dispatch_attempts=%s RETURNING {COLUMNS}",
                (status, action.action_id, action.dispatch_attempts),
            )
            row = await cursor.fetchone()
            if row is None:
                # A later attempt owns the action now; report its current state.
                cursor = await conn.execute(
                    f"SELECT {COLUMNS} FROM actions WHERE action_id=%s",
                    (action.action_id,),
                )
                return decode(await cursor.fetchone())
            await self._audit(conn, action.action_id, actor, event)
            return decode(row)

    @staticmethod
    async def _audit(conn, action_id: UUID, actor: str, event: str) -> None:
        await conn.execute(
            "INSERT INTO action_audit(action_id,actor,event) VALUES (%s,%s,%s)",
            (action_id, actor, event),
        )
        ACTION_EVENTS.labels(event).inc()


def action_service_from_env(store: PostgresRunStore) -> ActionService:
    return ActionService(
        store,
        os.getenv("ACTION_WEBHOOK_URL") or None,
        idempotent=os.getenv("ACTION_WEBHOOK_IDEMPOTENT", "false") == "true",
        delivery_timeout=float(os.getenv("ACTION_DELIVERY_TIMEOUT_SECONDS", "15")),
        stale_after=float(os.getenv("ACTION_DISPATCH_STALE_SECONDS", "60")),
    )
