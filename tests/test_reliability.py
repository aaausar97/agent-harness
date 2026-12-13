import asyncio
import uuid
from unittest.mock import AsyncMock

import pytest
from langchain.messages import AIMessage

from agent_harness.agents import AgentDefinition
from agent_harness.langgraph_runner import LangGraphRunner
from agent_harness.runtime import ExecutionPolicy
from agent_harness.tools import TOOL_REGISTRY


@pytest.fixture
def agent():
    return AgentDefinition(
        name="reliability-test-agent",
        instructions="You are a test agent.",
        model="test-model",
        allowed_tools=("lookup_artist",),
    )


class SlowModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        await asyncio.sleep(10)
        raise AssertionError("Timeout did not trigger")


class LoopingModel:
    def __init__(self, calls_per_response=1):
        self.calls = 0
        self.calls_per_response = calls_per_response

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1

        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_artist",
                    "args": {
                        "city": "Detroit",
                        "genre": "techno",
                    },
                    "id": str(uuid.uuid4()),
                }
                for _ in range(self.calls_per_response)
            ],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": -1},
        {"max_model_calls": 0},
        {"max_model_calls": -1},
        {"max_tool_calls": -1},
    ],
)
def test_invalid_execution_policy(kwargs):
    with pytest.raises(ValueError):
        ExecutionPolicy(**kwargs)


def test_agent_timeout(monkeypatch, agent, make_context):
    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: SlowModel(),
    )

    runner = LangGraphRunner(
        policy=ExecutionPolicy(
            timeout_seconds=0.1,
        )
    )

    result = asyncio.run(
        runner.run(
            agent=agent,
            message="Find an artist.",
            context=make_context(),
        )
    )

    assert result.status == "failed"
    assert "timed out" in result.output.lower()


def test_model_call_limit(monkeypatch, agent, make_context):
    model = LoopingModel()

    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: model,
    )

    runner = LangGraphRunner(
        policy=ExecutionPolicy(
            max_model_calls=2,
            max_tool_calls=10,
        )
    )

    result = asyncio.run(
        runner.run(
            agent=agent,
            message="Find an artist.",
            context=make_context(),
        )
    )

    assert result.status == "failed"
    assert "maximum model calls" in result.output.lower()
    assert model.calls == 2


def test_tool_call_limit(monkeypatch, agent, make_context):
    model = LoopingModel(calls_per_response=3)
    tool = AsyncMock()
    tool.ainvoke = AsyncMock(return_value="Juan Atkins")

    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: model,
    )

    monkeypatch.setitem(
        TOOL_REGISTRY,
        "lookup_artist",
        tool,
    )

    runner = LangGraphRunner(
        policy=ExecutionPolicy(
            max_tool_calls=2,
        )
    )

    result = asyncio.run(
        runner.run(
            agent=agent,
            message="Find three artists.",
            context=make_context(),
        )
    )

    assert result.status == "failed"
    assert "maximum tool calls" in result.output.lower()

    tool.ainvoke.assert_not_awaited()


def test_budget_resets_between_runs(monkeypatch, agent, make_context):
    model = LoopingModel()

    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: model,
    )

    runner = LangGraphRunner(
        policy=ExecutionPolicy(
            max_model_calls=2,
            max_tool_calls=10,
        )
    )

    session_id = str(uuid.uuid4())

    async def test():
        first = await runner.run(
            agent=agent,
            message="Find an artist.",
            context=make_context(session_id),
        )

        second = await runner.run(
            agent=agent,
            message="Find another artist.",
            context=make_context(session_id),
        )

        assert first.status == "failed"
        assert second.status == "failed"

        assert "maximum model calls" in first.output.lower()
        assert "maximum model calls" in second.output.lower()

    asyncio.run(test())

    assert model.calls == 4
