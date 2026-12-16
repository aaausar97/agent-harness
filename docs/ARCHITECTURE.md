# Architecture

## Overview

Agent Harness is a Python runtime and evaluation framework for
building, executing, observing, and evaluating tool-using AI agents.

The system separates agent configuration, execution, and evaluation
so that each can evolve independently.

The architecture consists of three primary subsystems:

- Runtime: Executes agents and enforces execution policies.
- Evaluation: Measures agent behavior against structured datasets.
- Observability: Captures execution traces, metrics, and failures.

## System Architecture

```mermaid
flowchart TD
    Application --> Runner[AgentRunner Protocol]
    Evaluation[Evaluation Harness] --> Runner

    Runner -. implemented by .-> LangGraphRunner

    LangGraphRunner --> Policy[Execution Policy]
    LangGraphRunner --> Graph[Agent Graph]

    Graph --> Models[Model Factory]
    Graph --> Tools[Tool Registry]
    
    Runner[LangGraphRunner] --> Graph[Agent Graph]
    Graph --> Checkpointer[Checkpoint Backend]
    Checkpointer --> Memory[InMemorySaver]
    Checkpointer --> Postgres[AsyncPostgresSaver]
    Postgres --> Pool[Async Connection Pool]
    Pool --> DB[(PostgreSQL)]

    Models --> OpenAI
    Models --> OpenRouter

    LangGraphRunner --> Telemetry[OpenTelemetry]

    Evaluation --> Grader[Deterministic Grader]
    Evaluation --> Judge[Optional LLM Judge]

    Grader --> Report[Evaluation Report]
    Judge --> Report

    Report --> Comparison[Experiment Comparison]
```

## Runtime Contracts

The runtime defines a small set of contracts that decouple agent
configuration from execution.

| Component | Responsibility |
|-----------|----------------|
| AgentDefinition | Defines agent identity, instructions, model, and permitted tools. |
| RunContext | Identifies an individual execution and its associated session. |
| RunResult | Represents execution output, status, and recorded tool calls. |
| ToolCallRecord | Represents a requested tool and its arguments. |
| ExecutionPolicy | Defines runtime execution limits. |
| AgentRunner | Defines the asynchronous agent execution interface. |

Applications and evaluators can depend on the AgentRunner protocol
without depending on a specific orchestration framework.

## Agent Execution Lifecycle

Each invocation creates a graph configured with the agent's model,
instructions, authorized tools, and execution limits.

```mermaid
flowchart TD
    Start([Start]) --> Model[Call Model]
    Model --> Decision{Tool calls requested?}

    Decision -->|No| Finish([End])
    Decision -->|Yes, tools enabled| Budget{Within tool budget?}

    Budget -->|No| Failed[Execution failure]
    Budget -->|Yes| Execute[Execute authorized tools]

    Execute --> Results[Append tool results]
    Results --> Model
```

A typical tool-assisted execution consists of:

1. Receive the user message and execution context.
2. Build the graph and bind authorized tools.
3. Restore session state through the checkpointer.
4. Invoke the model with instructions and conversation history.
5. Execute requested tools, subject to authorization and execution limits.
6. Append tool results to the conversation.
7. Invoke the model again until it returns a final response.
8. Return a RunResult to the caller.

Execution policies bound the number of model calls, tool calls,
and the time available for graph execution.

## Tool-Assisted Execution Example

```mermaid
sequenceDiagram
    participant App as Application
    participant Runner as LangGraphRunner
    participant Graph as Agent Graph
    participant Model as Language Model
    participant Tool as lookup_artist

    App->>Runner: run(agent, message, context)
    Runner->>Graph: Invoke with session configuration
    Graph->>Model: Instructions and messages
    Model-->>Graph: Tool request
    Graph->>Tool: Detroit, techno
    Tool-->>Graph: Juan Atkins
    Graph->>Model: Messages and tool result
    Model-->>Graph: Final answer
    Graph-->>Runner: Updated state
    Runner-->>App: RunResult
```
## State and Session Management

Session state is maintained through an injectable LangGraph
checkpoint backend.

Two persistence backends are supported:

- InMemorySaver: Default, process-local checkpoint storage.
- AsyncPostgresSaver: Durable PostgreSQL-backed checkpoint storage.

Each execution receives a RunContext containing two identifiers:

- run_id: Identifies an individual agent invocation.
- session_id: Identifies a conversation across invocations.

The runner maps session_id to LangGraph's checkpoint thread ID.

When PostgreSQL persistence is enabled, independent runner
instances can restore conversation state using the same
session identifier.

The application owns the database connection pool lifecycle.
The runner consumes the supplied checkpointer without managing
database credentials or connections.

Evaluation cases receive unique session identifiers to prevent
conversation history from influencing independent cases.

## Tool Authorization

The `TOOL_REGISTRY` maps tool names to executable tool implementations.

Agents can only execute tools listed in `AgentDefinition.allowed_tools`.

The runtime filters available tools before binding them to the model
and uses the same allowlist during tool execution.

Current limitation: If a model requests a tool when none are
authorized, the graph may terminate with an unresolved tool call
and report a successful run.

Future improvement: Explicitly reject unauthorized tool requests
and return a structured failure.

## Execution Policies

### Current Execution Policy Defaults

| Policy | Default |
|---|---:|
| Timeout | 60 seconds |
| Maximum model calls | 8 |
| Maximum tool calls | 10 |

Execution policies bound the amount of work an agent can perform
during a single invocation, reducing the risk of unbounded tool
loops and excessive model requests.

Policies are configured when initializing `LangGraphRunner`.
Execution budgets reset between invocations, even when conversation
state is shared across runs.

Tool call batches are checked against the remaining budget before
execution to prevent partially executing an over-budget batch.

## Error Handling

The runtime distinguishes between handled execution failures and
unexpected exceptions.

| Failure | Behavior |
|---------|----------|
| Handled OpenAI rate limit | Return a failed RunResult |
| Execution timeout | Return a failed RunResult |
| Model call limit exceeded | Return a failed RunResult |
| Tool call limit exceeded | Return a failed RunResult |
| Unexpected runtime exception | Log and propagate the exception |
| Evaluation execution failure | Record a failed case and continue |
| Judge exception | Record the judge error separately |

The evaluation harness distinguishes between an agent producing
an incorrect answer and an agent failing to execute.

This separation allows behavioral quality and execution reliability
to be measured independently.

## Observability

OpenTelemetry instruments agent execution with three span types:
- `agent.run`: Complete invocation
- `agent.model`: Individual LLM request
- `agent.tool`: Individual tool execution

Application entry points configure the tracer provider.
The reusable runner uses the OpenTelemetry tracing API.

Prompts, API keys, and raw tool outputs are excluded from span attributes.

The runtime also records the following metrics:

| Metric | Description |
|--------|-------------|
| `agent.runs` | Agent invocations grouped by outcome |
| `agent.run.duration` | Distribution of execution durations |
| `agent.model.calls` | Attempted model invocations |
| `agent.tool.calls` | Successful tool executions |

### Provisional Service Level Objectives

The following objectives represent initial engineering targets,
not measured production performance or contractual guarantees.

Measurement window: rolling 28 days.

| Indicator | Target |
|-----------|--------|
| Successful runs / valid run attempts | >= 99% |
| Successful runs within 10 seconds / valid run attempts | >= 95% |

These objectives require persistent telemetry collection and
representative workloads before compliance can be assessed.

## Evaluation Architecture

The evaluation harness supports deterministic grading, optional
LLM-based semantic evaluation, and experiment comparison.

Evaluation datasets are stored as JSONL files in `evals/datasets/`,
with each line representing an independent evaluation case.

Deterministic grading evaluates:

- Tool selection.
- Tool arguments.
- Ordered and unordered tool trajectories.
- Tool execution budgets.
- Expected answer substrings.

Optional LLM-based judging evaluates responses against
case-specific rubrics, providing a score, reasoning, and
pass/fail decision.

Deterministic grades and semantic judgments are reported
separately to preserve the distinction between rule-based
and model-based evaluation.

Evaluation reports are saved in `evals/reports/` by the
evaluation example script. Reports can be compared to identify
behavioral regressions, improvements, and changes in execution
performance.

## Extension Points

The harness separates agent configuration, execution, and evaluation
to allow individual components to be extended without requiring
changes to the entire system.

### Agent Definitions

New agents can be created by instantiating `AgentDefinition` with
agent-specific instructions, a model identifier, and an allowlist
of tools.

Agents share the same execution infrastructure while maintaining
independent configurations.

### Model Providers

Model initialization is centralized in `models.py`.

Additional providers can be supported by extending `create_model()`
to resolve provider-specific model identifiers and initialize the
appropriate chat model.

Compatible models must support asynchronous invocation and, where
required, tool binding. Models used for LLM-based evaluation must
also support structured output.

### Tools

New tools can be implemented as LangChain-compatible tools and
registered in `TOOL_REGISTRY`.

Registering a tool makes it available to the runtime but does not
automatically authorize agents to use it. Access must be explicitly
granted through `AgentDefinition.allowed_tools`.

### Execution Runtimes

Alternative execution runtimes can implement the `AgentRunner`
protocol and return a compatible `RunResult`.

This allows applications and evaluation workflows to interact with
different orchestration implementations without depending directly
on LangGraph.

### Evaluation Datasets

New evaluation datasets can be created using JSONL files that
conform to the `EvalCase` schema.

Each case defines an input, expected behavior, tool usage constraints,
and optional semantic evaluation criteria.

Datasets can be extended independently of the agent implementation.

### Answer Judges

Custom answer judges can implement the `AnswerJudge` protocol.

This allows different evaluation models or judging strategies to
be introduced without modifying the agent execution runtime.

### Observability

Telemetry configuration is separated from runtime instrumentation.

Additional OpenTelemetry exporters and metric readers can be
configured to integrate with external observability platforms
without rewriting the instrumented execution logic.

## Known Limitations

### State Persistence

PostgreSQL-backed checkpointing supports durable session state
across application restarts.

The runtime does not yet provide:

- Long-term memory across sessions.
- Checkpoint retention or automatic pruning.
- Conversation summarization or context compaction.
- Coordination of concurrent writes to the same session.
- Authentication or tenant-level session authorization.

### Tool Execution

Tools are registered through a static, in-process registry.

The runtime does not currently provide dynamic tool discovery,
external tool service management, or standardized handling of
third-party API failures.

Tool permissions are enforced through agent-specific allowlists.
However, unauthorized tool requests are not consistently converted
into structured execution failures.

The runtime does not currently provide human approval workflows
for sensitive or irreversible tool operations.

### Execution Reliability

Execution policies enforce timeouts and model and tool call limits
to bound agent execution.

The runtime does not provide application-level retry policies,
exponential backoff, circuit breakers, or idempotency guarantees.

Tools with external side effects may require additional safeguards
to prevent duplicate operations during retries or repeated requests.

Execution timeouts do not guarantee cancellation of work already
dispatched to external services.

### Tool Execution Tracking

Tool call records are scoped to individual agent invocations
and capture requests generated by the model.

A recorded tool request does not necessarily indicate successful
execution. The current implementation does not expose structured
per-tool execution outcomes, retry counts, or failure details
through RunResult.

### Context Management

Conversation history is retained without an explicit context
compaction or summarization strategy.

Long-running sessions may increase token consumption, latency,
and the likelihood of exceeding model context limits.

The runtime does not currently support dynamic skill loading
or retrieval-based context selection.

### Evaluation

Dataset evaluation is currently sequential, which increases
experiment duration as dataset size grows.

Deterministic answer grading relies on substring matching and
cannot reliably assess semantic correctness, completeness, or
factual accuracy.

LLM-based judging introduces additional latency, cost, and
nondeterminism. Judge results should be interpreted alongside
deterministic metrics rather than as definitive measures of quality.

Experiment comparisons identify changes between evaluation reports
but do not establish statistical significance or guarantee that
changes are attributable to a particular implementation.

### Observability

The runtime provides OpenTelemetry instrumentation for agent runs,
model invocations, and tool execution.

The current example configuration uses console exporters and
does not provide persistent telemetry storage, centralized
dashboards, or automated alerting.

Token consumption and monetary cost are not currently tracked
as first-class runtime metrics.

### Deployment and Scalability

Agent Harness is currently designed as an embedded Python runtime
rather than a standalone application service.

It does not provide an HTTP API, authentication, tenant isolation,
streaming responses, distributed execution, or application-level
concurrency management.

Concurrent execution against shared sessions has not been validated
for production workloads.

### Security

Agent-specific tool allowlists restrict available capabilities
but do not provide process isolation or a security sandbox.

The runtime does not currently implement comprehensive prompt
injection defenses, secrets management, or input and output
redaction policies.

Applications integrating external tools or processing sensitive
data must implement appropriate security controls.
