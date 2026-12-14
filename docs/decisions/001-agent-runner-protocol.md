# ADR 001: Use a Protocol-Based Agent Runner

## Status

Accepted

## Context

This project originated from experience building a sales agent
using the OpenAI Agents SDK.

While exploring LangGraph, I wanted to develop a reusable agent
harness without coupling the surrounding application and evaluation
infrastructure to a specific orchestration framework.

The harness needed to support alternative execution runtimes,
including implementations developed independently of this project.

## Decision

Define an `AgentRunner` protocol that specifies the asynchronous
execution interface shared by compatible runtimes.

Implementations must accept an `AgentDefinition`, a message, and
a `RunContext`, and return a compatible `RunResult`.

Python's structural typing allows implementations to satisfy this
contract without explicitly inheriting from a shared base class.

`LangGraphRunner` serves as the initial implementation.

Applications and evaluators receive runner implementations through
dependency injection rather than constructing a specific runtime
internally.

## Alternatives Considered

### Direct Framework Integration

Depending directly on LangGraph or the OpenAI Agents SDK would
simplify initial development but introduce framework-specific
dependencies into application and evaluation logic.

### Abstract Base Class

An abstract base class could enforce the implementation of required
abstract methods but would introduce an inheritance requirement
for conventional implementations.

A protocol was preferred because the harness requires a shared
interface rather than shared implementation.

## Consequences

### Benefits

- Decouples application and evaluation logic from orchestration frameworks.
- Supports interchangeable runtime implementations.
- Enables deterministic testing through fake runners.
- Establishes a consistent execution interface.

### Tradeoffs

- Introduces an additional abstraction for developers to understand.
- Requires runtime-specific adapters to normalize execution results.
- Does not automatically enforce interface compatibility at runtime.
- Changes to the protocol may require updates across multiple implementations.
