import asyncio
import os
import uuid

import pytest

from agent_harness.agents import AgentDefinition
from agent_harness.config import DatabaseSettings
from agent_harness.langgraph_runner import LangGraphRunner
from agent_harness.persistence import postgres_checkpointer
from tests.fakes import FakeModel

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_POSTGRES_TESTS") != "1",
        reason="PostgreSQL integration tests are opt-in",
    ),
]


@pytest.fixture
def agent():
    return AgentDefinition(
        name="persistence-test",
        instructions="You are a test agent.",
        model="test-model",
        allowed_tools=(),
    )


@pytest.fixture
def settings():
    return DatabaseSettings()


@pytest.fixture(autouse=True)
def mock_model(monkeypatch):
    monkeypatch.setattr(
        "agent_harness.langgraph_runner.create_model",
        lambda model_id: FakeModel(),
    )


def test_session_survives_runner_recreation(
    agent,
    settings,
    make_context,
):
    async def test():
        session_id = str(uuid.uuid4())

        async with postgres_checkpointer(settings) as checkpointer:
            runner = LangGraphRunner(checkpointer=checkpointer)

            result = await runner.run(
                agent=agent,
                message="My favorite genre is techno.",
                context=make_context(session_id),
            )

            assert result.status == "completed"

        async with postgres_checkpointer(settings) as checkpointer:
            runner = LangGraphRunner(checkpointer=checkpointer)

            result = await runner.run(
                agent=agent,
                message="Remember my favorite genre.",
                context=make_context(session_id),
            )

            assert result.status == "completed"
            assert result.output == "techno"

    asyncio.run(test())


def test_persistent_session_isolation(
    agent,
    settings,
    make_context,
):
    async def test():
        session_a = str(uuid.uuid4())
        session_b = str(uuid.uuid4())

        async with postgres_checkpointer(settings) as checkpointer:
            runner = LangGraphRunner(checkpointer=checkpointer)

            await runner.run(
                agent=agent,
                message="My favorite genre is techno.",
                context=make_context(session_a),
            )

            result_a = await runner.run(
                agent=agent,
                message="Remember my favorite genre.",
                context=make_context(session_a),
            )

            result_b = await runner.run(
                agent=agent,
                message="Remember my favorite genre.",
                context=make_context(session_b),
            )

            assert result_a.output == "techno"
            assert result_b.output == "unknown"

    asyncio.run(test())


def test_connection_pool_closes(settings):
    async def test():
        async with postgres_checkpointer(settings) as checkpointer:
            pool = checkpointer.conn

            assert not pool.closed

        assert pool.closed

    asyncio.run(test())
