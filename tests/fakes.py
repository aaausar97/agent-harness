import asyncio
import uuid

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from agent_harness.agents import AgentDefinition
from agent_harness.judges import JudgeResult
from agent_harness.runtime import RunContext, RunResult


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


class FakeRunner:
    def __init__(
        self,
        responses: dict[str, RunResult | Exception],
    ):
        self.responses = responses
        self.contexts: list[RunContext] = []

    async def run(
        self,
        agent: AgentDefinition,
        message: str,
        context: RunContext,
    ) -> RunResult:
        self.contexts.append(context)
        response = self.responses[message]
        if isinstance(response, Exception):
            raise response
        return response


class FakeJudge:
    def __init__(self, score: int = 5):
        self.score = score
        self.calls = []

    async def judge(
        self,
        question: str,
        answer: str,
        rubric: str,
    ) -> JudgeResult:

        self.calls.append(
            {
                "question": question,
                "answer": answer,
                "rubric": rubric,
            }
        )

        return JudgeResult(score=self.score, reasoning="Simulated eval result.")


class FailingJudge:
    async def judge(
        self,
        question: str,
        answer: str,
        rubric: str,
    ) -> JudgeResult:
        raise RuntimeError("Simulated judge failure")


class FailingModel(FakeModel):
    async def ainvoke(self, messages):
        raise RuntimeError("Simulated provider failure")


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
