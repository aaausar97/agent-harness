import argparse
import asyncio
import uuid

from agent_harness.agents import AgentDefinition
from agent_harness.config import DatabaseSettings
from agent_harness.langgraph_runner import LangGraphRunner
from agent_harness.persistence import postgres_checkpointer
from agent_harness.runtime import RunContext


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an agent with persistent session state."
    )

    parser.add_argument("--session-id", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--model", default="openrouter:openrouter/free")

    args = parser.parse_args()

    settings = DatabaseSettings()

    agent = AgentDefinition(
        name="Music Nerd",
        instructions="Music expert that remembers conversation details.",
        model=args.model,
        allowed_tools=("lookup_artist",),
    )

    context = RunContext(
        run_id=str(uuid.uuid4()),
        session_id=args.session_id,
    )

    async with postgres_checkpointer(settings) as checkpointer:
        runner = LangGraphRunner(checkpointer=checkpointer)

        result = await runner.run(
            agent=agent,
            message=args.message,
            context=context,
        )

        print(f"Response: {result.output}")


if __name__ == "__main__":
    asyncio.run(main())
