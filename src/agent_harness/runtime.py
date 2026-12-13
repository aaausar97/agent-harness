from dataclasses import dataclass, field
from typing import Any, Protocol

from agent_harness.agents import AgentDefinition


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    args: dict[str, Any]


@dataclass
class RunContext:
    run_id: str
    session_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionPolicy:
    timeout_seconds: float = 60.0
    max_model_calls: int = 8
    max_tool_calls: int = 10

    def __post_init__(self):
        if self.timeout_seconds <= 0:
            raise ValueError("Timeout must be postitive")

        if self.max_model_calls < 1:
            raise ValueError("At least one model call is required")

        if self.max_tool_calls < 0:
            raise ValueError("Tool call limit cannot be negative:")


class ExecutionLimitExceeded(Exception):
    """Raised when an agent exceeds and execution budget."""


@dataclass
class RunResult:
    output: str
    status: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


class AgentRunner(Protocol):
    async def run(
        self,
        agent: AgentDefinition,
        message: str,
        context: RunContext,
    ) -> RunResult: ...
