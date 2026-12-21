"""Start one worker with python -m app.worker; scale using more processes.

SIGTERM or SIGINT stops the loop after the current job instead of relying on task
cancellation, which Python 3.11's asyncio.wait_for can lose when it races with a
completing operation. An interrupted lease is reclaimed after it expires.

Every WORKER_MAINTENANCE_SECONDS the loop also reconciles action deliveries left in
`dispatching` and samples queue and action gauges for Prometheus.
"""

import asyncio
import os
import signal
import time
from pathlib import Path

from psycopg import Error
from psycopg_pool import PoolTimeout

from app.actions import ActionService, action_service_from_env
from app.embeddings import embedder_from_env, reranker_from_env
from app.jobs import JobService
from app.knowledge import PostgresKnowledge
from app.postgres import PostgresRunStore
from app.provider import provider_from_env
from app.telemetry import ACTIONS, JOBS, configure_tracing, start_metrics_server


async def pause(stop: asyncio.Event, seconds: float) -> None:
    try:
        async with asyncio.timeout(seconds):
            await stop.wait()
    except TimeoutError:
        pass


def heartbeat() -> None:
    # Liveness for the container health check: one touch per loop iteration.
    Path(os.getenv("WORKER_HEARTBEAT_FILE", "/tmp/ada-worker-heartbeat")).touch()


async def sample(store: PostgresRunStore) -> None:
    async with store.pool.connection() as conn:
        for table, statuses, gauge in (
            ("jobs", ("queued", "running", "failed"), JOBS),
            ("actions", ("dispatching", "unknown"), ACTIONS),
        ):
            cursor = await conn.execute(
                f"SELECT status, count(*) FROM {table} WHERE status = ANY(%s) GROUP BY status",
                (list(statuses),),
            )
            counts = dict(await cursor.fetchall())
            for status in statuses:
                gauge.labels(status).set(counts.get(status, 0))


async def maintain(store: PostgresRunStore, actions: ActionService) -> None:
    await actions.reconcile()
    await sample(store)


async def work(stop: asyncio.Event | None = None) -> None:
    stop = stop or asyncio.Event()
    provider = provider_from_env()
    store = PostgresRunStore(os.environ["DATABASE_URL"])
    jobs = JobService(
        store,
        os.getenv("REDIS_URL"),
        knowledge=PostgresKnowledge(store, embedder_from_env()),
        reranker=reranker_from_env(),
    )
    actions = action_service_from_env(store)
    interval = float(os.getenv("WORKER_MAINTENANCE_SECONDS", "10"))
    due = 0.0
    await store.open()
    try:
        while not stop.is_set():
            heartbeat()
            try:
                if time.monotonic() >= due:
                    due = time.monotonic() + interval
                    await maintain(store, actions)
                if not await jobs.run_once(provider):
                    await jobs.wait()
            except (Error, PoolTimeout):
                await pause(stop, 1)
    finally:
        await jobs.close()
        await store.close()


async def serve() -> None:
    configure_tracing("ada-worker")
    start_metrics_server()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    await work(stop)


def main() -> None:
    asyncio.run(serve())


if __name__ == "__main__":  # pragma: no cover -- thin wrapper; main is tested directly.
    main()
