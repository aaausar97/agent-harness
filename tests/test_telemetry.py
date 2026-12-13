import asyncio
import uuid

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from test_runner import FakeModel

from agent_harness.agents import AgentDefinition
from agent_harness.langgraph_runner import LangGraphRunner
from agent_harness.runtime import RunContext


@pytest.fixture
def telemetry(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()

    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(
        "agent_harness.langgraph_runner.tracer",
        provider.get_tracer("agent_harness.tests"),
    )

    yield exporter

    provider.shutdown()


@pytest.fixture
def traced_runner(monkeypatch, telemetry):
    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model", lambda model_id: FakeModel()
    )
    return LangGraphRunner()


def test_tool_execution_trace(traced_runner, telemetry):
    async def exercise():
        agent = AgentDefinition(
            name="traced-agent",
            instructions="You are test agent.",
            model="openrouter:openai/gpt-4.1-mini",
            allowed_tools=("lookup_artist",),
        )

        context = RunContext(
            run_id=str(uuid.uuid4()),
            session_id=str(uuid.uuid4()),
        )

        result = await traced_runner.run(
            agent=agent,
            message="Lookup an artist.",
            context=context,
        )

        assert result.status == "completed"

    asyncio.run(exercise())

    spans = telemetry.get_finished_spans()

    names = [span.name for span in spans]

    assert names.count("agent.run") == 1
    assert names.count("agent.model") == 2
    assert names.count("agent.tool") == 1
    assert len(spans) == 4

    root = next(span for span in spans if span.name == "agent.run")

    assert root.parent is None

    children = [span for span in spans if span.name != "agent.run"]

    for child in children:
        assert child.context.trace_id == root.context.trace_id
        assert child.parent.span_id == root.context.span_id

    assert root.attributes["agent.name"] == "traced-agent"

    tool_span = next(span for span in spans if span.name == "agent.tool")

    assert tool_span.attributes["tool.name"] == "lookup_artist"


def test_model_failure_trace(monkeypatch, telemetry):

    class FailingModel(FakeModel):
        async def ainvoke(self, messages):
            raise RuntimeError("Simulated provider failure")

    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model", lambda model_id: FailingModel()
    )

    runner = LangGraphRunner()

    agent = AgentDefinition(
        name="traced-agent",
        instructions="You are a test agent.",
        model="openrouter:openai/gpt-4.1-mini",
        allowed_tools=("lookup_artist",),
    )

    async def excercise():
        with pytest.raises(RuntimeError, match="Simulated provider failure"):
            await runner.run(
                agent=agent,
                message="Hello",
                context=RunContext(
                    run_id=str(uuid.uuid4()), session_id=str(uuid.uuid4())
                ),
            )

    asyncio.run(excercise())

    spans = telemetry.get_finished_spans()

    root = next(span for span in spans if span.name == "agent.run")

    model_span = next(span for span in spans if span.name == "agent.model")

    assert root.status.status_code == StatusCode.ERROR
    assert model_span.status.status_code == StatusCode.ERROR
    assert any(event.name == "exception" for event in root.events)
