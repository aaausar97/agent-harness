# ADR 004: PostgreSQL-Backed Checkpoint Persistence

## Status

Accepted

## Context

Agent Harness originally used LangGraph's InMemorySaver
to maintain conversation state. This prevented sessions
from surviving process restarts or being restored by
independent application instances.

Durable session state is required for deploying the
harness as a persistent application service.

## Decision

Support PostgreSQL-backed checkpoint persistence using
LangGraph's AsyncPostgresSaver and psycopg connection pooling.

Inject the checkpointer into LangGraphRunner rather than
coupling the runner to a specific persistence implementation.

Retain InMemorySaver as the default backend for lightweight
development, unit testing, and evaluation.

The application owns the database connection lifecycle.
Database schema initialization is performed separately
from agent execution.

## Alternatives Considered

### In-memory persistence only

Simple and fast, but cannot survive process restarts.

### SQLite checkpointing

Provides local durability with minimal infrastructure,
but is less suitable for concurrent, distributed workloads.

### Custom PostgreSQL persistence implementation

Provides greater control but introduces unnecessary
serialization, migration, and workflow recovery complexity.

## Consequences

### Positive

- Conversation state survives process restarts.
- Independent runner instances can restore session state.
- Persistence backends are interchangeable.
- Connection pooling reduces connection establishment overhead.
- Existing unit tests do not require PostgreSQL.

### Negative

- PostgreSQL introduces an external infrastructure dependency.
- Checkpoint storage grows over time.
- Database failures can affect agent availability.
- Persistent conversation data requires security and
  retention policies.

## Limitations

- Long-term memory across sessions is not supported.
- Concurrent writes to the same session are not coordinated.
- Checkpoint retention and pruning are not implemented.
- Database integration tests require opt-in execution.
- Durable checkpointing does not guarantee exactly-once
  execution of external tool operations.
