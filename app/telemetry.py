"""OpenTelemetry tracing and Prometheus metrics shared by the API and the workers.

Tracing is opt-in: it is configured only when OTEL_EXPORTER_OTLP_ENDPOINT is set, and
until then every span comes from the no-op tracer and costs nothing. Metrics are always
collected in-process. Each API and worker process serves them on METRICS_PORT for a
central Prometheus, which is where per-process numbers are aggregated and alerted on.
Spans and labels never carry request content: only IDs, route templates and counts.
"""

import os

from opentelemetry import propagate, trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_ON,
    Decision,
    ParentBased,
    Sampler,
    SamplingResult,
)
from prometheus_client import Counter, Gauge, Histogram, start_http_server

tracer = trace.get_tracer("autonomous_decision_agent")
_provider: TracerProvider | None = None

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)

HTTP_REQUESTS = Counter(
    "ada_http_requests",
    "HTTP requests by route template and status",
    ["route", "status"],
)
HTTP_SECONDS = Histogram(
    "ada_http_request_duration_seconds",
    "HTTP request latency by route template",
    ["route"],
    buckets=LATENCY_BUCKETS,
)
AGENT_RUNS = Counter(
    "ada_agent_runs", "Agent runs by mode and outcome", ["mode", "outcome"]
)
AGENT_SECONDS = Histogram(
    "ada_agent_run_duration_seconds",
    "Agent run latency by mode",
    ["mode"],
    buckets=LATENCY_BUCKETS,
)
TOOL_CALLS = Counter(
    "ada_agent_tool_calls", "Tool calls made by the agent loop", ["tool", "outcome"]
)
PROVIDER_TOKENS = Counter(
    "ada_provider_tokens", "Model tokens reported by the provider", ["kind"]
)
PROVIDER_REQUESTS = Counter(
    "ada_provider_requests", "Model provider calls by outcome", ["outcome"]
)
JOBS_FINISHED = Counter(
    "ada_job_attempts", "Finished job attempts by resulting status", ["status"]
)
JOBS = Gauge("ada_jobs", "Jobs by status, sampled by workers", ["status"])
ACTION_EVENTS = Counter(
    "ada_action_events", "Action state changes and delivery events", ["event"]
)
ACTIONS = Gauge(
    "ada_actions", "Actions that are in flight or need attention", ["status"]
)


class SkipOrphanClientSpans(Sampler):
    """Keep every trace of real work; drop client spans that start a trace.

    Database and HTTP client spans inside a request, job or reconciliation have a
    parent and are kept. Without a parent they come from the workers' idle polling
    (claiming jobs, sampling gauges), which would otherwise add a one-span trace per
    poll and bury the traces that matter.
    """

    _inner = ParentBased(ALWAYS_ON)

    def should_sample(
        self,
        parent_context,
        trace_id,
        name,
        kind=None,
        attributes=None,
        links=None,
        trace_state=None,
    ) -> SamplingResult:
        parent = trace.get_current_span(parent_context).get_span_context()
        if not parent.is_valid and kind == trace.SpanKind.CLIENT:
            return SamplingResult(Decision.DROP)
        return self._inner.should_sample(
            parent_context, trace_id, name, kind, attributes, links, trace_state
        )

    def get_description(self) -> str:
        return "SkipOrphanClientSpans"


def configure_tracing(service: str, exporter: SpanExporter | None = None) -> bool:
    """Install the global tracer provider once per process; return whether tracing is on."""
    global _provider
    if _provider is not None:
        return True
    if exporter is None:
        if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
            return False
        # Imported lazily so processes without tracing never load the exporter stack.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        processor = BatchSpanProcessor(OTLPSpanExporter())
    else:
        processor = SimpleSpanProcessor(exporter)
    name = os.getenv("OTEL_SERVICE_NAME") or service
    _provider = TracerProvider(
        resource=Resource.create({"service.name": name}),
        sampler=SkipOrphanClientSpans(),
    )
    _provider.add_span_processor(processor)
    trace.set_tracer_provider(_provider)
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor

    HTTPXClientInstrumentor().instrument()
    PsycopgInstrumentor().instrument(enable_commenter=False)
    return True


def tracing_enabled() -> bool:
    return _provider is not None


def instrument_app(application) -> None:
    if tracing_enabled():
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(
            application, excluded_urls="/health,/ready,/metrics"
        )


def inject_context() -> dict[str, str] | None:
    """W3C trace headers for the current span, to carry a trace across the job queue."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier or None


def extract_context(carrier: dict[str, str] | None) -> Context:
    return propagate.extract(carrier or {})


def current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def start_metrics_server():
    """Serve /metrics on METRICS_PORT for Prometheus; return the server or None."""
    port = os.getenv("METRICS_PORT")
    if not port:
        return None
    server, _thread = start_http_server(int(port))
    return server
