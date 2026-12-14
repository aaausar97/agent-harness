# ADR 002: Use LangGraph for Agent Orchestration

## Status

Accepted

## Context

After building a sales agent using the OpenAI Agents SDK,
I wanted to explore alternative approaches to agent orchestration
and develop a deeper understanding of graph-based execution.

The runtime required support for iterative model invocation,
conditional tool execution, session memory, and execution limits.

As agent workflows become more complex, explicitly representing
execution paths and state transitions becomes increasingly useful.

## Decision

Use LangGraph as the initial orchestration framework for the
agent harness.

Represent model invocation and tool execution as separate nodes
within a state graph. Use conditional edges to determine whether
execution should continue or terminate.

Use LangGraph's checkpointing capabilities to maintain conversation
state across invocations within the same session.

Keep LangGraph-specific implementation details within
`LangGraphRunner` to limit framework coupling.

## Alternatives Considered

### OpenAI Agents SDK

The OpenAI Agents SDK provides higher-level abstractions for
agent execution and tool orchestration.

While familiar from previous development, it was not selected
because the project aimed to explore explicit graph-based
orchestration and alternative runtime implementations.

### Custom Python Execution Loop

A custom Python loop would reduce framework dependencies and
provide direct control over execution.

However, it would require implementing and maintaining additional
infrastructure for checkpointing, state transitions, and increasingly
complex execution paths.

### Higher-Level LangChain Agent

A prebuilt agent abstraction would simplify initial implementation
but provide less direct control over the structure of the agent
execution graph.

## Consequences

### Benefits

- Explicit representation of agent execution paths.
- Built-in support for state management and checkpointing.
- Fine-grained control over model and tool execution.
- Clear instrumentation points for tracing and metrics.
- Support for extending workflows with additional nodes and branches.

### Tradeoffs

- Introduces framework-specific dependencies and abstractions.
- Requires familiarity with graph state, reducers, and checkpointing.
- Increases debugging complexity compared to a simple execution loop.
- Requires maintenance as framework APIs evolve.
- Adds graph construction and compilation overhead to each invocation.
