import asyncio
import uuid

import pytest
from langchain_core.messages import (
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver

from agent_harness.agents import AgentDefinition
from agent_harness.langgraph_runner import LangGraphRunner
from tests.fakes import FakeModel


def make_agent():
    return AgentDefinition(
        name="test agent",
        instructions="You are a test.",
        model="openrouter:openai/gpt4.1-mini",
        allowed_tools=("lookup_artist",),
    )


def make_restricted_agent():
    return AgentDefinition(
        name="restricted agent",
        instructions="you are a test.",
        model="openrouter:openai/gpt-4.1-mini",
        allowed_tools=(),
    )


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: FakeModel(),
    )

    return LangGraphRunner()


def test_tool_routing(runner, make_context):

    async def exercise():
        agent = make_agent()
        session_id = str(uuid.uuid4())

        result = await runner.run(
            agent=agent,
            message="Lookup an artist.",
            context=make_context(session_id),
        )

        assert result.status == "completed"
        assert "Juan Atkins" in result.output
        assert len(result.tool_calls) == 1

        assert result.tool_calls[0].name == "lookup_artist"
        assert result.tool_calls[0].args == {
            "city": "Detroit",
            "genre": "techno",
        }

        graph = runner.build_graph(agent)

        snapshot = await graph.aget_state(
            {
                "configurable": {
                    "thread_id": session_id,
                }
            }
        )

        messages = snapshot.values["messages"]

        assert any(
            isinstance(msg, ToolMessage) and msg.content == "Juan Atkins"
            for msg in messages
        )

        assert snapshot.values["llm_calls"] == 2

    asyncio.run(exercise())


def test_session_memory_isolation(runner, make_context):

    async def excercise():
        agent = make_agent()

        session_a = str(uuid.uuid4())
        session_b = str(uuid.uuid4())

        await runner.run(
            agent=agent,
            message="My favorite genre is techno.",
            context=make_context(session_a),
        )

        remembered = await runner.run(
            agent=agent,
            message="Remember my favorite genre?",
            context=make_context(session_a),
        )

        isolated = await runner.run(
            agent=agent,
            message="Remember my favorite genre?",
            context=make_context(session_b),
        )

        assert remembered.output == "techno"
        assert isolated.output == "unknown"

    asyncio.run(excercise())


def test_unauthorized_tool_cannot_execute(runner, make_context):
    async def exercise():
        agent = make_restricted_agent()
        session_id = str(uuid.uuid4())

        await runner.run(
            agent=agent,
            message="Lookup an artist.",
            context=make_context(session_id),
        )

        graph = runner.build_graph(agent)

        snapshot = await graph.aget_state(
            {
                "configurable": {
                    "thread_id": session_id,
                }
            }
        )

        messages = snapshot.values["messages"]

        assert not any(isinstance(msg, ToolMessage) for msg in messages)

        assert snapshot.values["llm_calls"] == 1

    asyncio.run(exercise())


def test_tool_calls_are_scoped_to_current_run(runner, make_context):
    async def test():
        agent = make_agent()
        session_id = str(uuid.uuid4())

        first = await runner.run(
            agent=agent, message="Lookup an artists.", context=make_context(session_id)
        )

        assert first.status == "completed"
        assert len(first.tool_calls) == 1

        second = await runner.run(
            agent=agent,
            message="Thanks!",
            context=make_context(session_id),
        )

        assert second.status == "completed"
        assert second.tool_calls == []

        third = await runner.run(
            agent=agent,
            message="Lookup another artist.",
            context=make_context(session_id),
        )

        assert third.status == "completed"
        assert len(third.tool_calls) == 1
        assert third.tool_calls[0].name == "lookup_artist"

    asyncio.run(test())


def test_default_checkpointer():
    runner = LangGraphRunner()

    assert isinstance(runner.checkpointer, InMemorySaver)


def test_injected_checkpointer():
    checkpointer = InMemorySaver()
    runner = LangGraphRunner(checkpointer=checkpointer)

    assert runner.checkpointer is checkpointer
