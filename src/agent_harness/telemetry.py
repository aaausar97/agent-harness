from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

from opentelemetry.sdk.trace.export import (
	ConsoleSpanExporter,
	SimpleSpanProcessor,
)


def configure_telemetry() -> TracerProvider:
	
	provider = TracerProvider(
		resource = Resource.create({
			"service.name": "agent-harness",
		})
	)

	provider.add_span_processor(
		SimpleSpanProcessor(ConsoleSpanExporter())
	)

	trace.set_tracer_provider(provider)
	return provider


