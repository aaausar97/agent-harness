import logging
from time import perf_counter
from typing import Annotated

from langchain.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai.chat_models.base import OpenAIRateLimitError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from typing_extensions import TypedDict

from agent_harness import metrics as agent_metrics
from agent_harness.agents import AgentDefinition
from agent_harness.models import create_model
from agent_harness.runtime import RunContext, RunResult, ToolCallRecord
from agent_harness.tools import TOOL_REGISTRY

tracer = trace.get_tracer(__name__)
logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_calls: int


class LangGraphRunner:
    def __init__(self):
        self.checkpointer = InMemorySaver()

    def build_graph(self, agent: AgentDefinition):
        allowed_tools = {name: TOOL_REGISTRY[name] for name in agent.allowed_tools}
        tools = list(allowed_tools.values())

        model = create_model(agent.model)

        if tools:
            model = model.bind_tools(tools)

        def should_continue(state: AgentState):
            last_message = state["messages"][-1]
            if last_message.tool_calls:
                return "tool_node"
            return END

        async def call_model(state: AgentState):
            with tracer.start_as_current_span("agent.model") as span:
                span.set_attribute("agent.model_id", agent.model)
                span.set_attribute(
                    "agent.message_count",
                    len(state["messages"]),
                )

                agent_metrics.model_counter.add(
                    1,
                    {"agent.name": agent.name},
                )  # track all attempted LLM calls

                response = await model.ainvoke(
                    [
                        SystemMessage(content=agent.instructions),
                        *state["messages"],
                    ]
                )

                span.set_attribute(
                    "agent.tool_call_count",
                    len(response.tool_calls),
                )

                return {
                    "messages": [response],
                    "llm_calls": state.get("llm_calls", 0) + 1,  # succesful calls
                }

        async def tool_node(state: AgentState):
            """Perform tool calls"""
            result = []
            for tool_call in state["messages"][-1].tool_calls:
                tool = allowed_tools[tool_call["name"]]
                with tracer.start_as_current_span("agent.tool") as span:
                    span.set_attribute("tool.name", tool_call["name"])
                    observation = await tool.ainvoke(tool_call["args"])
                    agent_metrics.tool_counter.add(
                        1,
                        {"agent.name": agent.name, "tool.name": tool_call["name"]},
                    )  # count attempted tool call
                    result.append(
                        ToolMessage(
                            content=str(observation), tool_call_id=tool_call["id"]
                        )
                    )
            return {"messages": result}

        builder = StateGraph(AgentState)

        builder.add_node(call_model)
        builder.add_edge(START, "call_model")

        if tools:
            builder.add_node(tool_node)
            builder.add_conditional_edges(
                "call_model",
                should_continue,
            )
            builder.add_edge("tool_node", "call_model")
        else:
            builder.add_edge("call_model", END)

        return builder.compile(checkpointer=self.checkpointer)

    async def run(
        self,
        agent: AgentDefinition,
        message: str,
        context: RunContext,
    ) -> RunResult:

        with tracer.start_as_current_span("agent.run") as span:
            span.set_attribute("agent.name", agent.name)
            span.set_attribute("agent.run_id", context.run_id)

            started = perf_counter()
            run_status = "failed"  # default until successful execution
            try:
                graph = self.build_graph(agent)

                config = {
                    "configurable": {
                        "thread_id": context.session_id,
                    }
                }

                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content=message)]},
                    config=config,
                )

                tool_calls = [
                    ToolCallRecord(
                        name=tool_call["name"],
                        args=tool_call["args"],
                    )
                    for message in result["messages"]
                    if isinstance(message, AIMessage)
                    for tool_call in message.tool_calls
                ]

                run_status = "completed"

                return RunResult(
                    output=str(result["messages"][-1].content),
                    status="completed",
                    tool_calls=tool_calls,
                )

            except OpenAIRateLimitError as err:
                logger.warning(f"Model provider rate limit/quote error: {err}")
                span.record_exception(err)
                span.set_status(Status(StatusCode.ERROR, "Model provider rate limit"))
                return RunResult(
                    output="Model provider temporarily unavailable",
                    status="failed",
                )
            except Exception as err:
                logger.exception(f"Unexpected error during run: {err}")
                # span.record_exception(err)
                span.set_status(
                    Status(StatusCode.ERROR, "Unexpected error during run.")
                )
                raise

            finally:
                attributes = {
                    "agent.name": agent.name,
                    "status": run_status,
                }

                agent_metrics.run_counter.add(
                    1,
                    attributes,
                )

                agent_metrics.run_duration.record(
                    perf_counter() - started,
                    attributes,
                )
