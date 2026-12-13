import asyncio
import uuid

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from agent_harness import metrics as agent_metrics
from agent_harness.agents import AgentDefinition
from agent_harness.langgraph_runner import LangGraphRunner, RunContext
from tests.fakes import FakeModel


@pytest.fixture
def captured_metrics(monkeypatch):
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    meter = provider.get_meter("agent_harness.tests")

    monkeypatch.setattr(
        agent_metrics,
        "run_counter",
        meter.create_counter("agent.runs", unit="1"),
    )

    monkeypatch.setattr(
        agent_metrics,
        "run_duration",
        meter.create_histogram("agent.run.duration", unit="s"),
    )

    monkeypatch.setattr(
        agent_metrics,
        "model_counter",
        meter.create_counter("agent.model.calls", unit="1"),
    )

    monkeypatch.setattr(
        agent_metrics,
        "tool_counter",
        meter.create_counter("agent.tool.calls", unit="1"),
    )

    yield reader

    provider.shutdown()


def test_agent_run_metrics(monkeypatch, captured_metrics):
    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: FakeModel(),
    )

    runner = LangGraphRunner()

    agent = AgentDefinition(
        name="metrics-test-agent",
        instructions="You are a test agent.",
        model="openrouter:openai/gpt4.1-mini",
        allowed_tools=("lookup_artist",),
    )

    async def test():
        return await runner.run(
            agent=agent,
            message="Lookup an artist.",
            context=RunContext(run_id=str(uuid.uuid4()), session_id=str(uuid.uuid4())),
        )

    result = asyncio.run(test())

    assert result.status == "completed"

    data = captured_metrics.get_metrics_data()

    assert data is not None

    recorded = {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }

    print("Recorded metrics:", list(recorded.keys()))

    assert recorded["agent.runs"].data.data_points[0].value == 1
    assert recorded["agent.model.calls"].data.data_points[0].value == 2
    tool_points = recorded["agent.tool.calls"].data.data_points

    assert len(tool_points) == 1
    assert tool_points[0].value == 1
    assert tool_points[0].attributes == {
        "agent.name": "metrics-test-agent",
        "tool.name": "lookup_artist",
    }

    duration = recorded["agent.run.duration"].data.data_points[0]

    assert duration.count == 1
    assert duration.sum >= 0
