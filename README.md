# Agent Harness

Agent Harness is a reusable Python runtime for building tool-using agents
with LangGraph and tracing their execution with OpenTelemetry.

It's in early development. Start with the example to see how an agent runs
and calls tools. The test suite covers the runner, tools, telemetry, and metrics.

## Quickstart

Requires Python 3.13 or later, [uv](https://docs.astral.sh/uv/), and an API
key for the model provider you use.

```sh
uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` or `OPENROUTER_API_KEY` in `.env`, depending on your
provider. Don't commit `.env`.

```sh
uv run python examples/run_agent.py
```

## Tests

```sh
uv run pytest
```

## License

[MIT](LICENSE)

Agent Harness is built and maintained by [Sp!ke Studios](https://www.spikestudios.xyz).
