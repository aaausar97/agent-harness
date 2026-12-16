import asyncio
import logging
from time import perf_counter
from typing import Annotated

from langchain.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai.chat_models.base import OpenAIRateLimitError
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from typing_extensions import TypedDict

from agent_harness import metrics as agent_metrics
from agent_harness.agents import AgentDefinition
from agent_harness.models import create_model
from agent_harness.runtime import (
    ExecutionLimitExceeded,
    ExecutionPolicy,
    RunContext,
    RunResult,
    ToolCallRecord,
)
from agent_harness.tools import TOOL_REGISTRY

tracer = trace.get_tracer(__name__)
logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_calls: int


class LangGraphRunner:
    def __init__(
        self,
        policy: ExecutionPolicy | None = None,
        *,
        checkpointer: BaseCheckpointSaver | None = None,
    ):
        self.checkpointer = (
            checkpointer if checkpointer is not None else InMemorySaver()
        )
        self.policy = policy or ExecutionPolicy()

    def build_graph(
        self,
        agent: AgentDefinition,
        requested_tools: list[ToolCallRecord] | None = None,
    ):
        if requested_tools is None:
            requested_tools = []

        model_call_count = 0
        tool_call_count = 0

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
            nonlocal model_call_count

            if model_call_count >= self.policy.max_model_calls:
                raise ExecutionLimitExceeded("Maximum model calls exeeded")

            model_call_count += 1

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

                requested_tools.extend(
                    ToolCallRecord(
                        name=tool_call["name"],
                        args=tool_call["args"],
                    )
                    for tool_call in response.tool_calls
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
            nonlocal tool_call_count
            tool_calls = state["messages"][-1].tool_calls
            if tool_call_count + len(tool_calls) > self.policy.max_tool_calls:
                raise ExecutionLimitExceeded("Maximum tool calls exceeded")

            tool_call_count += len(tool_calls)

            result = []
            for tool_call in tool_calls:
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
                requested_tools: list[ToolCallRecord] = []

                graph = self.build_graph(
                    agent,
                    requested_tools=requested_tools,
                )

                config = {
                    "configurable": {
                        "thread_id": context.session_id,
                    }
                }

                async with asyncio.timeout(self.policy.timeout_seconds):
                    result = await graph.ainvoke(
                        {"messages": [HumanMessage(content=message)]},
                        config=config,
                    )

                run_status = "completed"

                return RunResult(
                    output=str(result["messages"][-1].content),
                    status="completed",
                    tool_calls=requested_tools,
                )

            except OpenAIRateLimitError as err:
                logger.warning(f"Model provider rate limit/quote error: {err}")
                span.record_exception(err)
                span.set_status(Status(StatusCode.ERROR, "Model provider rate limit"))
                return RunResult(
                    output="Model provider temporarily unavailable",
                    status="failed",
                    tool_calls=requested_tools,
                )
            except ExecutionLimitExceeded as err:
                logger.warning(
                    "Execution limit exceeded | agent=%s | run_id=%s | reason=%s",
                    agent.name,
                    context.run_id,
                    err,
                )

                span.record_exception(err)
                span.set_status(Status(StatusCode.ERROR, str(err)))

                return RunResult(
                    output=str(err),
                    status="failed",
                    tool_calls=requested_tools,
                )
            except TimeoutError as err:
                logger.warning(
                    "Execution timeout | agent=%s | run_id=%s | timeout=%s",
                    agent.name,
                    context.run_id,
                    self.policy.timeout_seconds,
                )

                span.record_exception(err)
                span.set_status(Status(StatusCode.ERROR, "Execution timeout"))

                return RunResult(
                    output="Agent execution timed out.",
                    status="failed",
                    tool_calls=requested_tools,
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
