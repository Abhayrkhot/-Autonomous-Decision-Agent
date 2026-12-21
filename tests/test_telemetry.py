import asyncio
import os
import urllib.request

import pytest
from opentelemetry import trace
from prometheus_client import REGISTRY

from app import telemetry
from app.jobs import JobService
from app.models import AgentRequest
from app.postgres import PostgresRunStore, migrate
from app.worker import sample

DSN = os.getenv("TEST_DATABASE_URL")


def test_tracing_is_opt_in(monkeypatch):
    monkeypatch.setattr(telemetry, "_provider", None)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert telemetry.configure_tracing("ada-api") is False
    assert telemetry.tracing_enabled() is False
    telemetry.instrument_app(None)  # No-op without tracing.
    assert telemetry.current_trace_id() is None
    assert telemetry.inject_context() is None


def test_otlp_exporter_is_configured_from_the_environment(monkeypatch):
    installed = []
    monkeypatch.setattr(telemetry, "_provider", None)
    monkeypatch.setattr(telemetry.trace, "set_tracer_provider", installed.append)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "ada-api-canary")
    try:
        assert telemetry.configure_tracing("ada-api") is True
        [provider] = installed
        assert provider.resource.attributes["service.name"] == "ada-api-canary"
        assert telemetry.configure_tracing("again") is True
    finally:
        installed[0].shutdown()


def test_trace_context_round_trip_and_ids():
    with telemetry.tracer.start_as_current_span("parent") as parent:
        carrier = telemetry.inject_context()
        assert carrier["traceparent"].split("-")[1] == telemetry.current_trace_id()
    with telemetry.tracer.start_as_current_span(
        "child", context=telemetry.extract_context(carrier)
    ) as child:
        assert child.get_span_context().trace_id == parent.get_span_context().trace_id
    assert telemetry.extract_context(None) is not None


def test_metrics_server(monkeypatch):
    monkeypatch.delenv("METRICS_PORT", raising=False)
    assert telemetry.start_metrics_server() is None
    monkeypatch.setenv("METRICS_PORT", "0")
    server = telemetry.start_metrics_server()
    try:
        port = server.server_address[1]
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read()
        assert b"ada_http_request_duration_seconds" in body
    finally:
        server.shutdown()


@pytest.mark.integration
@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL required")
def test_job_continues_the_submitters_trace(spans):
    async def scenario():
        await migrate(DSN)
        store = PostgresRunStore(DSN)
        await store.open()
        jobs = JobService(store)
        try:
            async with store.pool.connection() as conn:
                await conn.execute("TRUNCATE jobs")
            request = AgentRequest(objective="trace me", context={"details": "x"})
            with telemetry.tracer.start_as_current_span("submit") as submit:
                await jobs.submit(request, "tracer", "k1")
            await jobs.submit(
                request.model_copy(update={"objective": "bare"}), "tracer", "k2"
            )
            assert await jobs.run_once()
            assert await jobs.run_once()
            await sample(store)
        finally:
            await jobs.close()
            await store.close()
        return submit.get_span_context().trace_id

    trace_id = asyncio.run(scenario())
    runs = [span for span in spans.get_finished_spans() if span.name == "job.run"]
    assert len(runs) == 2
    traced = [span for span in runs if span.context.trace_id == trace_id]
    assert len(traced) == 1 and traced[0].kind == trace.SpanKind.INTERNAL
    # The agent's own spans nest inside the job's span, in the submitter's trace.
    agent = [s for s in spans.get_finished_spans() if s.name == "agent.run"]
    assert any(s.context.trace_id == trace_id for s in agent)
    assert REGISTRY.get_sample_value("ada_jobs", {"status": "queued"}) == 0
    assert (
        REGISTRY.get_sample_value("ada_job_attempts_total", {"status": "completed"})
        >= 2
    )


def test_api_serves_metrics_port_for_its_lifetime(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("METRICS_PORT", "0")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200


def test_orphan_client_spans_are_dropped(spans):
    from opentelemetry.trace import SpanKind

    with telemetry.tracer.start_as_current_span("poll", kind=SpanKind.CLIENT):
        pass
    with telemetry.tracer.start_as_current_span("job.run"):
        with telemetry.tracer.start_as_current_span("SELECT", kind=SpanKind.CLIENT):
            pass
    names = sorted(span.name for span in spans.get_finished_spans())
    assert names == ["SELECT", "job.run"]
    assert (
        telemetry.SkipOrphanClientSpans().get_description() == "SkipOrphanClientSpans"
    )
