import asyncio
import uuid

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from agent_harness.agents import AgentDefinition
from agent_harness.langgraph_runner import LangGraphRunner
from agent_harness.runtime import RunContext


class FakeModel:
    def bind_tools(self, tools):
        self.tools = tools
        return self

    async def ainvoke(self, messages):
        last = messages[-1]

        if isinstance(last, ToolMessage):
            return AIMessage(content=f"Tool returened: {last.content}")

        if isinstance(last, HumanMessage) and "lookup" in last.content.lower():
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_artist",
                        "args": {
                            "city": "Detroit",
                            "genre": "techno",
                        },
                        "id": "test-tool-call-1",
                        "type": "tool_call",
                    }
                ],
            )

        remembered = any(
            isinstance(msg, HumanMessage)
            and "favorite genre is techno" in msg.content.lower()
            for msg in messages[:-1]
        )

        if "remember" in last.content.lower():
            return AIMessage(content="techno" if remembered else "unknown")

        return AIMessage(content="OK")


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


def make_context(session_id):
    return RunContext(
        run_id=str(uuid.uuid4()),
        session_id=session_id,
    )


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: FakeModel(),
    )

    return LangGraphRunner()


def test_tool_routing(runner):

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


def test_session_memory_isolation(runner):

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


def test_unauthorized_tool_cannot_execute(runner):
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
