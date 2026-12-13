import asyncio
import uuid

from dotenv import load_dotenv

from agent_harness.agents import AgentDefinition
from agent_harness.langgraph_runner import LangGraphRunner
from agent_harness.runtime import RunContext
from agent_harness.telemetry import configure_telemetry

load_dotenv()


async def main():
    agent = AgentDefinition(
        name="hip-hop nerd",
        instructions=(
            "You are a hip-hop super nerd and historian."
            "Answer hip-hop lore questions as you can. If its not hip-hop related question/prompt, deflect"
        ),
        # model="openai:gpt-4.1-mini",
        model="openrouter:openrouter/free",
        allowed_tools=("lookup_artist",),
    )

    session_id = str(uuid.uuid4())

    runner = LangGraphRunner()

    result = await runner.run(
        agent=agent,
        message="When was the golden era of Hip-Hop? What rappers would be from the silver age? My favorite genre tho is probably techno.",
        context=RunContext(
            run_id=str(uuid.uuid4()),
            session_id=session_id,
        ),
    )

    print(f"\nAgent: {agent.name}")
    print(f"Status: {result.status}")
    print(f"Response: {result.output}")

    result = await runner.run(
        agent=agent,
        message="Who is a rapper from Detroit? And do you remember my favorite genre? Can you suggest me some artists?",
        context=RunContext(
            run_id=str(uuid.uuid4()),
            session_id=session_id,
        ),
    )
    print(f"\nAgent: {agent.name}")
    print(f"Status: {result.status}")
    print(f"Response: {result.output}")

    graph = runner.build_graph(agent)

    snapshot = await graph.aget_state(
        {
            "configurable": {
                "thread_id": session_id,
            }
        }
    )

    print(f"Messages: {len(snapshot.values['messages'])}")
    print(f"LLM calls: {snapshot.values['llm_calls']}")

    result = await runner.run(
        agent=agent,
        message="What is my favorite music genre?",
        context=RunContext(
            run_id=str(uuid.uuid4()),
            session_id="new-session",
        ),
    )
    print(f"\nAgent: {agent.name}")
    print(f"Status: {result.status}")
    print(f"Response: {result.output}")


if __name__ == "__main__":
    configure_telemetry()
    asyncio.run(main())
