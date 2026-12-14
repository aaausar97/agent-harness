# Evaluation

Agent Harness provides an evaluation framework for measuring agent
behavior, response quality, and execution reliability across
structured datasets.

The framework supports deterministic grading, optional LLM-based
semantic judging, and experiment comparison.

## Evaluation Lifecycle

```mermaid
flowchart TD
    Dataset[JSONL Dataset] --> Validation[Schema Validation]
    Validation --> Case[Evaluation Case]
    Case --> Runner[Agent Runner]
    Runner --> Status{Execution successful?}

    Status -->|No| Failure[Record Execution Failure]
    Status -->|Yes| Grade[Deterministic Grading]

    Grade --> Judge{Semantic Judge Enabled?}
    Judge -->|Yes, with rubric| Semantic[Semantic Evaluation]
    Judge -->|No| Result[Grade Result]

    Semantic --> Result
    Failure --> Result
    Result --> Report[Evaluation Report]
    Report --> Comparison[Experiment Comparison]
```

## Running an Evaluation

Install dependencies and configure the required provider credentials.

```bash
uv sync --locked
uv run --env-file .env python examples/run_evaluation.py
```

The example evaluates the configured agent against the
`artist_lookup_v2.jsonl` dataset.

Each case receives an independent run identifier and session
identifier to prevent conversation history from influencing
subsequent cases.

Reports are serialized as JSON and saved under
`evals/reports/<experiment_id>.json`.

## Datasets

Evaluation datasets are stored in `evals/datasets/` using JSONL.
Each line contains an independent JSON object conforming to
the `EvalCase` schema.

| Dataset | Purpose |
|---------|---------|
| `artist_lookup_v1.jsonl` | Deterministic evaluation |
| `artist_lookup_v2.jsonl` | Deterministic and rubric-based evaluation |

### Example Evaluation Case

The following example is formatted for readability. Store each
case on a single line in the dataset.

```json
{
  "id": "artist-001",
  "input": "Find a techno artist from Detroit.",
  "expected": {
    "tool_calls": [
      {
        "name": "lookup_artist",
        "args": {
          "city": "Detroit",
          "genre": "techno"
        }
      }
    ],
    "answer_contains": ["Juan Atkins"],
    "max_tool_calls": 1,
    "trajectory": "exact"
  },
  "tags": ["tool_selection", "tool_arguments"]
}
```

### Dataset Validation

Datasets are validated before execution using Pydantic.

Validation detects:

- Malformed JSON.
- Missing required fields.
- Duplicate case identifiers.
- Invalid trajectory modes.
- Negative tool call budgets.

Validation errors include the dataset path and line number.

## Deterministic Grading

Each completed execution is evaluated against independent
behavioral criteria.

| Criterion | Description |
|-----------|-------------|
| Tool selection | Whether the expected tools were requested |
| Tool arguments | Whether tool arguments match expected values |
| Trajectory | Whether tool requests satisfy the configured matching strategy |
| Tool budget | Whether tool usage remains within the expected maximum |
| Answer | Whether all required substrings appear in the response |

A deterministic evaluation passes when the trajectory, tool
budget, and answer checks all pass.

### Argument Normalization

Tool arguments are normalized recursively before comparison.

- String values are compared case-insensitively.
- Dictionary key order is ignored.
- List ordering is preserved.
- Dictionary keys remain case-sensitive.

For example, the following arguments are considered equivalent:

```json
{"city": "Detroit", "genre": "techno"}
```

```json
{"genre": "TECHNO", "city": "DETROIT"}
```

### Trajectory Matching

The dataset determines whether tool call ordering is significant.

#### Exact

```json
"trajectory": "exact"
```

The actual tool calls must match the expected sequence,
including tool names and arguments.

Use this mode when execution order is part of the expected behavior.

#### Unordered

```json
"trajectory": "unordered"
```

Tool calls may occur in any order, provided that the expected
names, arguments, and occurrence counts match.

Use this mode for independent operations where ordering does
not affect correctness.

Duplicate and unexpected calls are not ignored.

### Tool Budgets

Each evaluation case defines a maximum expected number of tool
calls through `max_tool_calls`.

Evaluation budgets measure behavior after execution. They are
distinct from runtime execution policies, which actively prevent
an agent from exceeding configured execution limits.

### Answer Matching

Answer matching uses case-insensitive substring comparisons.

All configured substrings must be present for the answer check
to pass. An empty list imposes no substring requirements.

Substring matching does not establish semantic correctness.

## LLM-as-a-Judge

Optional semantic evaluation uses an implementation of the
`AnswerJudge` protocol to evaluate an agent response against
a case-specific rubric.

The judge receives:

- The original question.
- The candidate answer.
- The evaluation rubric.

The judge returns a structured result containing:

| Field | Description |
|-------|-------------|
| `score` | Integer score from 1 to 5 |
| `reasoning` | Explanation of the assigned score |
| `passed` | Whether the score meets the passing threshold of 4 |

For example, a response containing the word "four" may fail
a deterministic check requiring the substring "4" while
passing a semantic evaluation.

Semantic judgments are reported separately from deterministic
grades and do not override them.

## Execution Failures

Evaluation distinguishes between execution reliability and
behavioral correctness.

| Status | Meaning |
|--------|---------|
| `completed` | Agent execution completed and was graded |
| `failed` | Runner returned an unsuccessful execution result |
| `error` | Runner raised an exception |

An execution failure is recorded without terminating the
remaining dataset evaluation.

Judge errors are tracked separately and do not invalidate
an existing deterministic grade.

## Evaluation Reports

Each experiment generates an evaluation report containing
experiment metadata, aggregate metrics, execution duration,
and individual case results.

### Aggregate Metrics

| Metric | Description |
|--------|-------------|
| `pass_rate` | Fraction of cases passing deterministic evaluation |
| `tool_selection_rate` | Fraction passing tool selection checks |
| `tool_arguments_rate` | Fraction passing tool argument checks |
| `trajectory_pass_rate` | Fraction passing trajectory checks |
| `tool_budget_pass_rate` | Fraction passing tool budget checks |
| `answer_pass_rate` | Fraction passing substring checks |
| `execution_success_rate` | Fraction of successfully completed executions |
| `judge_pass_rate` | Fraction of successfully judged cases passing semantic evaluation |
| `judge_average_score` | Mean score across successfully judged cases |
| `duration_seconds` | Total experiment duration |

Rates are represented as fractions between zero and one.

## Comparing Experiments

Compare two saved evaluation reports:

```bash
uv run python examples/compare_evaluations.py \
    evals/reports/baseline.json \
    evals/reports/candidate.json
```

Replace the example filenames with actual experiment reports.

Comparisons identify:

- Changes in aggregate evaluation metrics.
- Changes in execution duration.
- Improved cases.
- Regressed cases.
- Unchanged cases.

Metric deltas are calculated relative to the baseline.

```text
delta = candidate - baseline
```

A positive pass-rate delta indicates improvement. A negative
duration delta indicates a faster experiment.

## Interpreting Results

Evaluation results should be interpreted within the context
of the dataset, model configuration, and execution environment.

For meaningful comparisons:

- Keep dataset versions consistent.
- Change one experimental variable at a time.
- Use fixed model identifiers when possible.
- Keep judge models and rubrics consistent.
- Repeat experiments to assess variability.
- Inspect individual failures alongside aggregate metrics.

Dynamic model routing, provider availability, and model
nondeterminism may influence results.

A single experiment does not establish statistical significance
or production readiness.
