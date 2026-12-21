import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from app import telemetry

# Tests run with tracing on (the production configuration when an OTLP endpoint is
# set), exporting to memory so they can assert on spans.
SPANS = InMemorySpanExporter()
telemetry.configure_tracing("ada-test", SPANS)


@pytest.fixture(autouse=True)
def spans():
    SPANS.clear()
    yield SPANS


@pytest.fixture
def anyio_backend():
    # The application and concurrency tests use asyncio; Trio is not a dependency.
    return "asyncio"
