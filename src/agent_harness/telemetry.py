from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)


def configure_telemetry() -> TracerProvider:

    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": "agent-harness",
            }
        )
    )

    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)

    metric_reader = PeriodicExportingMetricReader(
        ConsoleMetricExporter(),
        export_interval_millis=10000,
    )

    meter_provider = MeterProvider(
        metric_readers=[metric_reader],
        resource=Resource.create(
            {
                "service.name": "agent-harness",
            }
        ),
    )

    metrics.set_meter_provider(meter_provider)

    return provider
