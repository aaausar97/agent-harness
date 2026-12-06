from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class AgentDefinition:
	name: str
	instructions: str
	model: str
	allowed_tools: list[str] = field(default_factory=list)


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
			#agent run code here



# so far this enables calling different agents and running them with messages. but agent context is seperate
#AgentDefintion - what agent is being executed and what capabilities it has
#RunContext - information identifing and describing this execution
#message - the new input being processed
#RunResult - what happened during the excution
#AgentRunner - how the applicaiton requests agent execution


12/6

### Tool authorization

Agents can only execute tools listed in `AgentDefinition.allowed_tools`.

The runtime filters available tools before binding them to the model
and uses the same allowlist during tool execution.

Current limitation: If a model requests a tool when none are
authorized, the graph may terminate with an unresolved tool call
and report a successful run.

Future improvement: Explicitly reject unauthorized tool requests
and return a structured failure.



