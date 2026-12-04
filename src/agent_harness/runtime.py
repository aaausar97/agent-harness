from dataclasses import dataclass, field
from typing import Any, Protocol
from agent_harness.agents import AgentDefinition


@dataclass
class RunContext:
	run_id: str
	session_id: str
	metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
	output: str
	status: str


class AgentRunner(Protocol):
	async def run(self,
		      agent: AgentDefinition,
		      message: str,
		      context: RunContext,
		  ) -> RunResult:
			...
