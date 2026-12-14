# ADR 003: Use Hybrid Agent Evaluation

## Status

Accepted

## Context

Agent behavior is nondeterministic, making traditional unit tests
insufficient for measuring overall agent performance.

An agent may produce a correct answer while selecting an incorrect
tool, supplying invalid arguments, or making unnecessary model
and tool calls.

Conversely, an agent may execute the expected workflow and produce
a semantically correct answer that fails an exact or substring-based
comparison.

The evaluation harness requires a strategy that measures both
execution behavior and response quality.

## Decision

Implement a hybrid evaluation strategy combining deterministic
grading with optional LLM-based semantic evaluation.

Deterministic grading evaluates tool selection, arguments, execution
trajectories, tool budgets, and expected answer substrings.

LLM-based judges evaluate responses against case-specific rubrics
and return structured scores, reasoning, and pass/fail decisions.

Deterministic and semantic results are reported independently
to preserve visibility into different dimensions of agent behavior.

Agent execution failures and judge failures are tracked separately
to distinguish infrastructure failures from behavioral regressions.

## Alternatives Considered

### Deterministic Evaluation Only

Provides reproducible, inexpensive grading but cannot reliably
assess semantic equivalence, factual correctness, or response quality.

### LLM-Based Evaluation Only

Provides greater flexibility when evaluating natural language
responses but introduces additional cost, latency, and nondeterminism.

A judge evaluating only the final response may also overlook
incorrect or inefficient tool usage.

### Manual Human Evaluation

Provides contextual understanding and nuanced feedback but requires
significant time and is difficult to scale across repeated experiments.

## Consequences

### Benefits

- Evaluates both agent behavior and response quality.
- Supports reproducible checks for structured execution criteria.
- Accommodates semantically equivalent responses.
- Identifies regressions across multiple evaluation dimensions.
- Allows evaluation without requiring an additional model provider.
- Distinguishes agent failures from judge failures.

### Tradeoffs

- Increases evaluation infrastructure and maintenance complexity.
- Requires ongoing dataset and rubric development.
- Introduces additional inference costs and latency when judging.
- LLM judges may introduce bias and inconsistent scoring.
- Multiple evaluation dimensions require interpretation rather
  than reliance on a single performance score.
