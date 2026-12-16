# Agent Harness

A reusable Python runtime and evaluation framework for building,
observing, and evaluating tool-using AI agents.

Agent Harness separates agent configuration, execution, and evaluation
to support interchangeable runtimes, controlled tool execution,
and measurable agent behavior.

Built with Python, LangGraph, LangChain, Pydantic, and OpenTelemetry.

## Features

### Agent Runtime

- Configurable agent definitions.
- OpenAI and OpenRouter model providers.
- Asynchronous agent execution.
- Agent-specific tool authorization.
- Multi-turn session memory.
- Configurable execution timeouts and call budgets.

### Evaluation Framework

- Versioned JSONL evaluation datasets.
- Deterministic tool selection and argument grading.
- Ordered and unordered trajectory matching.
- Rubric-based LLM-as-a-judge evaluation.
- Execution failure tracking.
- Experiment reports and regression comparisons.

### Observability and Reliability

- OpenTelemetry tracing and metrics.
- Model and tool invocation instrumentation.
- Execution duration tracking.
- Configurable runtime execution policies.
- Automated testing and GitHub Actions CI.

## Architecture

```mermaid
flowchart TD
    App[Application] --> Runner[AgentRunner Protocol]
    Eval[Evaluation Harness] --> Runner

    Runner -. implemented by .-> Runtime[LangGraph Runner]

    Runtime --> Models[Model Providers]
    Runtime --> Tools[Authorized Tools]
    Runtime --> Memory[Session Memory]
    Runtime --> Policy[Execution Policy]
    Runtime --> Telemetry[OpenTelemetry]

    Eval --> Grading[Deterministic Grading]
    Eval --> Judge[LLM Judge]

    Grading --> Reports[Evaluation Reports]
    Judge --> Reports

    Reports --> Comparison[Experiment Comparison]
```

The runtime exposes a common execution interface through the
`AgentRunner` protocol. Evaluation workflows depend on this
interface rather than a specific orchestration framework.

See the [architecture documentation](docs/ARCHITECTURE.md)
for implementation details and design constraints.

## Getting Started

### Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- API credentials for live model execution

### Installation

```bash
git clone https://github.com/aaausar97/agent-harness.git
cd agent-harness

uv sync --locked
```

### Configuration

```bash
cp .env.example .env
```

Configure credentials for the provider you intend to use.

```dotenv
OPENAI_API_KEY=
OPENROUTER_API_KEY=
```

The current examples use OpenRouter by default.

Do not commit API credentials.

## Running an Agent

```bash
uv run --env-file .env python examples/run_agent.py
```

### Defining an Agent

```python
from agent_harness.agents import AgentDefinition

agent = AgentDefinition(
    name="music-researcher",
    instructions="Help users discover music and artists.",
    model="openrouter:openrouter/free",
    allowed_tools=("lookup_artist",),
)
```

### Executing an Agent

```python
import asyncio
import uuid

from agent_harness.langgraph_runner import LangGraphRunner
from agent_harness.runtime import RunContext


async def main():
    runner = LangGraphRunner()

    result = await runner.run(
        agent=agent,
        message="Find a techno artist from Detroit.",
        context=RunContext(
            run_id=str(uuid.uuid4()),
            session_id=str(uuid.uuid4()),
        ),
    )

    print(result.status)
    print(result.output)
    print(result.tool_calls)


asyncio.run(main())
```

Use the agent definition from the preceding example and ensure
provider credentials are available in the environment.

Reusing a runner instance and session identifier preserves
conversation history across invocations.

## Defining Tools

Tools are registered centrally and explicitly authorized
through individual agent definitions.

```python
from langchain_core.tools import tool

from agent_harness.tools import TOOL_REGISTRY


@tool
def add_numbers(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b


TOOL_REGISTRY["add_numbers"] = add_numbers
```

Grant an agent access by including the registered tool name
in its configuration:

```python
allowed_tools = ("add_numbers",)
```

Registering a tool does not automatically authorize its use.

## Execution Policies

Execution policies bound the amount of work an agent can perform
during an individual invocation.

```python
from agent_harness.runtime import ExecutionPolicy
from agent_harness.langgraph_runner import LangGraphRunner

runner = LangGraphRunner(
    policy=ExecutionPolicy(
        timeout_seconds=60,
        max_model_calls=8,
        max_tool_calls=10,
    )
)
```

Execution budgets reset between runs independently of
conversation history.

## Evaluating Agents

The evaluation framework measures both agent behavior and
response quality against structured datasets.

```bash
uv run --env-file .env python examples/run_evaluation.py
```

The included evaluation datasets use artist discovery as a
controlled domain for testing tool selection, argument accuracy,
multi-step execution, and response quality.

| Evaluation dimension | Purpose |
|---|---|
| Tool selection | Did the agent request the correct tools? |
| Tool arguments | Did it supply the expected arguments? |
| Trajectory | Did it follow the expected execution path? |
| Tool budget | Did it stay within the expected call limit? |
| Answer matching | Did the response contain required text? |
| Semantic judging | Did the response satisfy the rubric? |
| Execution reliability | Did the agent complete successfully? |

Evaluation reports are saved as JSON under `evals/reports/`.

### Comparing Experiments

```bash
uv run python examples/compare_evaluations.py \
    evals/reports/baseline.json \
    evals/reports/candidate.json
```

Replace the filenames with existing evaluation reports.

The comparison identifies metric deltas, improved cases,
regressions, and changes in execution duration.

See the [evaluation documentation](docs/EVALUATION.md) for
dataset schemas, grading strategies, and report interpretation.

## Observability

The runtime uses OpenTelemetry to instrument agent execution.

### Traces

| Span | Description |
|---|---|
| `agent.run` | Complete agent invocation |
| `agent.model` | Individual model request |
| `agent.tool` | Individual tool execution |

### Metrics

| Metric | Description |
|---|---|
| `agent.runs` | Agent invocations by outcome |
| `agent.run.duration` | Execution duration histogram |
| `agent.model.calls` | Model invocation attempts |
| `agent.tool.calls` | Successful tool executions |

Telemetry configuration is independent of runtime instrumentation,
allowing alternative exporters to be configured.

## Testing and Development

The automated test suite uses fake models, runners, and judges
to test behavior without requiring live model credentials.

Run the test suite:

```bash
uv run pytest -q
```

Run linting and formatting checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

Apply formatting:

```bash
uv run ruff format .
```

Continuous integration validates code quality and automated tests
through GitHub Actions.

## Persistent Session State

Agent Harness supports optional PostgreSQL-backed checkpointing
for durable conversation state.

### Setup

Configure PostgreSQL credentials in `.env` using `.env.example`
as a reference.

Start PostgreSQL:

```bash
docker compose up -d --wait
```

Initialize the checkpoint schema:

```bash
uv run python scripts/setup_database.py
```

### Run a Persistent Agent

```bash
uv run --env-file .env python examples/run_persistent_agent.py \
  --session-id music-001 \
  --message "My favorite genre is techno."
```

Start another process using the same session identifier:

```bash
uv run --env-file .env python examples/run_persistent_agent.py \
  --session-id music-001 \
  --message "What is my favorite genre?"
```

The agent can recover conversation state from PostgreSQL
even after the original Python process terminates.

### Integration Tests

PostgreSQL integration tests are opt-in and require an
initialized database.

```bash
RUN_POSTGRES_TESTS=1 uv run pytest -m integration -v
```

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Evaluation Framework](docs/EVALUATION.md)

### Architecture Decision Records

- [ADR 001: Protocol-Based Agent Runner](docs/decisions/001-agent-runner-protocol.md)
- [ADR 002: LangGraph Orchestration](docs/decisions/002-langgraph-orchestration.md)
- [ADR 003: Hybrid Agent Evaluation](docs/decisions/003-hybrid-evaluation.md)

## Current Limitations

- Session memory is not persisted across process restarts.
- Tool registration is static.
- Evaluation datasets are executed sequentially.
- External side effects do not have idempotency guarantees.
- Production deployment and distributed execution are not included.

See [Known Limitations](docs/ARCHITECTURE.md#known-limitations)
for additional details.

## Roadmap

- [ ] Durable PostgreSQL checkpointing
- [ ] Long-term memory and retrieval
- [ ] External API and web search tools
- [ ] Retry policies and idempotency
- [ ] Human-in-the-loop approvals
- [ ] Dynamic skill loading
- [ ] FastAPI service
- [ ] Streaming and concurrent execution
- [ ] Containerized deployment
- [ ] Prometheus and Grafana integration
- [ ] Token usage and cost accounting
- [ ] Automated evaluation regression gates

## License

[MIT](LICENSE)

---

Built and maintained by [Sp!ke Studios](https://www.spikestudios.xyz).
