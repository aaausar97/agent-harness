from dataclasses import dataclass


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    instructions: str
    model: str
    allowed_tools: tuple[str, ...] = ()
    context_source: str | None = None
