from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage, SystemMessage, HumanMessage
from langchain_openai.chat_models.base import OpenAIRateLimitError
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated

from agent_harness.agents import AgentDefinition
from agent_harness.models import create_model
from agent_harness.runtime import RunContext, RunResult

import logging


logger = logging.getLogger(__name__)


class AgentState(TypedDict):
	messages: Annotated[list[AnyMessage], add_messages]
	llm_calls: int



class LangGraphRunner:

	def build_graph(self, agent:AgentDefinition):
		model = create_model(agent.model)

		async def call_model(state: AgentState):
			response = await model.ainvoke(
				[
					SystemMessage(content=agent.instructions),
					*state["messages"],
				]
			)

			return {
				"messages": [response],
				"llm_calls": state["llm_calls"] + 1,
			}

		builder = StateGraph(AgentState)
		builder.add_node(call_model)
		builder.add_edge(START, "call_model")
		builder.add_edge("call_model", END)
		return builder.compile()

	async def run(self,
		      agent: AgentDefinition,
		      message: str,
		      context: RunContext,
		  ) -> RunResult:

			try:
				graph = self.build_graph(agent)

				result = await graph.ainvoke({
					"messages": [HumanMessage(content=message)],
					"llm_calls": 0,
				})

				return RunResult(
					output=str(result["messages"][-1].content),
					status="completed"
				)
			except OpenAIRateLimitError as exc:
				logger.warning(F"Model provider rate limit/quote error: {exc}")
				return RunResult(
					output="Model provider temporarily unavailable",
					status="failed",
				)


