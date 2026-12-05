import asyncio
import uuid
from dotenv import load_dotenv
from agent_harness.agents import AgentDefinition
from agent_harness.runtime import RunContext
from agent_harness.langgraph_runner import LangGraphRunner

load_dotenv()

async def main():
	agent = AgentDefinition(
		name="hip-hop nerd",
		instructions=(
			"You are a hip-hop super nerd and historian."
			"Answer hip-hop lore questions as you can. If its not hip-hop related question/prompt, deflect"
		),
		# model="openai:gpt-4.1-mini",
		model="openrouter:openai/gpt-4.1-mini",
		allowed_tools=("lookup_artist",)
	)

	context = RunContext(
		run_id=str(uuid.uuid4()),
		session_id="test-session",
	)

	runner = LangGraphRunner()

	result = await runner.run(
		agent=agent,
		message="When was the golden era of Hip-Hop? What rappers would be from the silver age?",
		context=context,
	)

	print(f"\nAgent: {agent.name}")
	print(f"Status: {result.status}")
	print(f"Response: {result.output}")
	
	result = await runner.run(
                agent=agent,
                message="Who is a rapper from Detroit? Who is a techno artist from Chicago?",
                context=context,
	)
	print(f"\nAgent: {agent.name}")
	print(f"Status: {result.status}")
	print(f"Response: {result.output}")

if __name__ == '__main__':
	asyncio.run(main())
