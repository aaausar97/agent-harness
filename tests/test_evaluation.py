import asyncio
import json
from pathlib import Path

import pytest

from agent_harness.agents import AgentDefinition
from agent_harness.evaluation import (
    EvalCase,
    evaluate_dataset,
    grade_case,
    load_dataset,
)
from agent_harness.judges import JudgeResult
from agent_harness.runtime import (
    RunContext,
    RunResult,
    ToolCallRecord,
)


class FakeRunner:
    def __init__(
        self,
        responses: dict[str, RunResult | Exception],
    ):
        self.responses = responses
        self.contexts: list[RunContext] = []

    async def run(
        self,
        agent: AgentDefinition,
        message: str,
        context: RunContext,
    ) -> RunResult:
        self.contexts.append(context)
        response = self.responses[message]
        if isinstance(response, Exception):
            raise response
        return response


class FakeJudge:
    def __init__(self, score: int = 5):
        self.score = score
        self.calls = []

    async def judge(
        self,
        question: str,
        answer: str,
        rubric: str,
    ) -> JudgeResult:

        self.calls.append(
            {
                "question": question,
                "answer": answer,
                "rubric": rubric,
            }
        )

        return JudgeResult(score=self.score, reasoning="Simulated eval result.")


@pytest.fixture
def case():
    return EvalCase(
        id="artist-001",
        input="Find a techno artist from Detroit.",
        expected={
            "tool_calls": [
                {
                    "name": "lookup_artist",
                    "args": {
                        "city": "Detroit",
                        "genre": "techno",
                    },
                }
            ],
            "answer_contains": ["Juan Atkins"],
            "trajectory": "exact",
            "max_tool_calls": 1,
        },
        tags=["tool_selection"],
    )


@pytest.fixture
def valid_case():
    valid_case = {
        "id": "test-001",
        "input": "hello",
        "expected": {
            "tool_calls": [],
            "answer_contains": [],
            "max_tool_calls": 0,
        },
        "tags": [],
    }
    return valid_case


@pytest.fixture
def multi_tool_case():
    return EvalCase(
        id="multi-tool-test",
        input="Find Detroit techno and Chicago hip-hop artists.",
        expected={
            "tool_calls": [
                {
                    "name": "lookup_artist",
                    "args": {"city": "Detroit", "genre": "techno"},
                },
                {
                    "name": "lookup_artist",
                    "args": {"city": "Chicago", "genre": "hip-hop"},
                },
            ],
            "answer_contains": ["Juan Atkins", "Kanye West"],
            "max_tool_calls": 2,
            "trajectory": "unordered",
        },
        tags=["trajectory"],
    )


@pytest.fixture
def eval_agent():
    return AgentDefinition(
        name="evaluation-test-agent",
        instructions="you are a test agent.",
        model="test-model",
        allowed_tools=("lookup_artist",),
    )


@pytest.fixture
def eval_cases():
    return [
        EvalCase(
            id="case-001",
            input="Find a Detroit techno artist.",
            expected={
                "tool_calls": [
                    {
                        "name": "lookup_artist",
                        "args": {
                            "city": "Detroit",
                            "genre": "techno",
                        },
                    }
                ],
                "answer_contains": ["Juan Atkins"],
                "max_tool_calls": 1,
            },
            tags=["tool_selection"],
        ),
        EvalCase(
            id="case-002",
            input="What is 2 + 2?",
            expected={
                "tool_calls": [],
                "answer_contains": ["4"],
                "max_tool_calls": 0,
            },
            tags=["no_tool_needed"],
        ),
    ]


@pytest.fixture
def successful_responses():
    return {
        "Find a Detroit techno artist.": RunResult(
            output="Juan Atkins",
            status="completed",
            tool_calls=[
                ToolCallRecord(
                    name="lookup_artist",
                    args={
                        "city": "Detroit",
                        "genre": "techno",
                    },
                )
            ],
        ),
        "What is 2 + 2?": RunResult(
            output="4",
            status="completed",
            tool_calls=[],
        ),
    }


def test_load_valid_dataset():
    path = Path("evals/datasets/artist_lookup_v1.jsonl")
    cases = load_dataset(path)

    assert len(cases) == 15
    assert cases[0].id == "artist-001"
    assert cases[-1].id == "artist-015"


def test_invalid_json(tmp_path, valid_case):
    path = tmp_path / "invalid.jsonl"

    path.write_text(json.dumps(valid_case) + '\n{"id":"test-002","input":\n')

    with pytest.raises(ValueError, match=":2:"):
        load_dataset(path)


def test_duplicate_ids(tmp_path, valid_case):
    path = tmp_path / "duplicate.jsonl"

    path.write_text(json.dumps(valid_case) + "\n" + json.dumps(valid_case) + "\n")

    with pytest.raises(ValueError, match="Duplicate ID"):
        load_dataset(path)


def test_missing_required_field(tmp_path, valid_case):
    path = tmp_path / "missing.jsonl"

    path.write_text(
        json.dumps(valid_case) + '\n{"id":"test-002","expected":{},"tags":[]}\n'
    )

    with pytest.raises(ValueError, match="Invalid evaluation case"):
        load_dataset(path)


def test_grade_case_success(case):

    result = grade_case(
        case=case,
        actual_tool_calls=[
            ToolCallRecord(
                name="lookup_artist",
                args={"city": "DETROIT", "genre": "TECHNO"},
            )
        ],
        actual_answer="Juan Atkins is a Detroit techno pioneer.",
    )

    assert result.passed is True
    assert result.tool_selection_passed is True
    assert result.tool_arguments_passed is True
    assert result.answer_passed is True


def test_grade_case_wrong_tool(case):

    result = grade_case(
        case=case,
        actual_tool_calls=[
            ToolCallRecord(
                name="incorrect_tool",
                args={"city": "Detroit", "genre": "Techno"},
            )
        ],
        actual_answer="Juan Atkins is a Detroit techno pioneer.",
    )

    assert result.passed is False
    assert result.tool_selection_passed is False
    assert result.tool_arguments_passed is True
    assert result.answer_passed is True


def test_grade_case_wrong_answer(case):

    result = grade_case(
        case=case,
        actual_tool_calls=[
            ToolCallRecord(
                name="lookup_artist",
                args={"city": "detroit", "genre": "techno"},
            )
        ],
        actual_answer="the wrong answer >:)",
    )

    assert result.passed is False
    assert result.tool_selection_passed is True
    assert result.tool_arguments_passed is True
    assert result.answer_passed is False


def test_unordered_trajectory_passes(multi_tool_case):
    actual_calls = [
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Chicago", "genre": "hip-hop"},
        ),
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Detroit", "genre": "techno"},
        ),
    ]

    result = grade_case(
        case=multi_tool_case,
        actual_tool_calls=actual_calls,
        actual_answer="Juan Atkins and Kanye West",
    )

    assert result.trajectory_passed is True
    assert result.tool_selection_passed is True
    assert result.tool_arguments_passed is True
    assert result.passed is True


def test_tool_wrong_arguemnts(multi_tool_case):
    actual_calls = [
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Atlanta", "genre": "hip-hop"},
        ),
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Detroit", "genre": "rare groove"},
        ),
    ]

    result = grade_case(
        case=multi_tool_case,
        actual_tool_calls=actual_calls,
        actual_answer="Juan Atkins and Kanye West",
    )

    assert result.trajectory_passed is False
    assert result.tool_selection_passed is True
    assert result.tool_arguments_passed is False
    assert result.passed is False


def test_duplicate_tool_calls(multi_tool_case):
    actual_calls = [
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Chicago", "genre": "hip-hop"},
        ),
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Chicago", "genre": "techno"},
        ),
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Chicago", "genre": "techno"},
        ),
    ]

    result = grade_case(
        case=multi_tool_case,
        actual_tool_calls=actual_calls,
        actual_answer="Juan Atkins and Kanye West",
    )

    assert result.trajectory_passed is False
    assert result.tool_selection_passed is False
    assert result.tool_arguments_passed is False
    assert result.tool_budget_passed is False
    assert result.tool_call_count == 3
    assert result.passed is False


def test_redorded_argument_keys(multi_tool_case):
    actual_calls = [
        ToolCallRecord(
            name="lookup_artist",
            args={"genre": "hip-hop", "city": "Chicago"},
        ),
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Detroit", "genre": "techno"},
        ),
    ]

    result = grade_case(
        case=multi_tool_case,
        actual_tool_calls=actual_calls,
        actual_answer="Juan Atkins and Kanye West",
    )

    assert result.trajectory_passed is True
    assert result.tool_selection_passed is True
    assert result.tool_arguments_passed is True
    assert result.passed is True


def test_redorded_test_calls(multi_tool_case):
    actual_calls = [
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Chicago", "genre": "hip-hop"},
        ),
        ToolCallRecord(
            name="lookup_artist",
            args={"city": "Detroit", "genre": "techno"},
        ),
    ]
    multi_tool_case.expected.trajectory = "exact"
    result = grade_case(
        case=multi_tool_case,
        actual_tool_calls=actual_calls,
        actual_answer="Juan Atkins and Kanye West",
    )

    assert result.trajectory_passed is False
    assert result.tool_selection_passed is True
    assert result.tool_arguments_passed is False
    assert result.passed is False


@pytest.mark.parametrize(
    "genres,should_pass",
    [
        (["Techno", "House"], True),
        (["House", "Techno"], False),
    ],
)
def test_nested_argument_normalization(genres, should_pass):
    case = EvalCase(
        id="nested-args-test",
        input="Search the Detroit music catalog.",
        expected={
            "tool_calls": [
                {
                    "name": "search_catalog",
                    "args": {
                        "filters": {
                            "city": "Detroit",
                            "genre": ["techno", "house"],
                        },
                        "limit": 10,
                    },
                }
            ],
            "answer_contains": ["results"],
            "max_tool_calls": 1,
            "trajectory": "exact",
        },
        tags=["nested_arguments"],
    )

    actual_calls = [
        ToolCallRecord(
            name="search_catalog",
            args={
                "limit": 10,
                "filters": {
                    "genre": genres,
                    "city": "DETROIT",
                },
            },
        )
    ]

    result = grade_case(
        case=case,
        actual_tool_calls=actual_calls,
        actual_answer="Found catalog results.",
    )

    assert result.tool_selection_passed is True
    assert result.tool_arguments_passed is should_pass
    assert result.trajectory_passed is should_pass
    assert result.passed is should_pass


def test_evaluate_dataset_all_pass(
    eval_agent,
    eval_cases,
    successful_responses,
):
    runner = FakeRunner(successful_responses)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
        )
    )

    assert report.total_cases == 2
    assert report.passed_cases == 2
    assert report.failed_cases == 0
    assert report.execution_error_cases == 0

    assert report.pass_rate == 1.0
    assert report.tool_selection_rate == 1.0
    assert report.tool_arguments_rate == 1.0
    assert report.trajectory_pass_rate == 1.0
    assert report.tool_budget_pass_rate == 1.0
    assert report.answer_pass_rate == 1.0
    assert report.execution_success_rate == 1.0

    assert len(report.results) == 2
    assert report.duration_seconds > 0

    assert report.agent_name == eval_agent.name
    assert report.model == eval_agent.model
    assert report.dataset_name == "test-dataset"


def test_evaluate_dataset_partial_failure(
    eval_agent,
    eval_cases,
    successful_responses,
):
    successful_responses["What is 2 + 2?"] = RunResult(
        output="5",
        status="completed",
        tool_calls=[],
    )

    runner = FakeRunner(successful_responses)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
        )
    )

    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.failed_cases == 1

    assert report.pass_rate == 0.5
    assert report.answer_pass_rate == 0.5
    assert report.tool_selection_rate == 1.0
    assert report.tool_arguments_rate == 1.0
    assert report.trajectory_pass_rate == 1.0
    assert report.tool_budget_pass_rate == 1.0

    assert report.execution_error_cases == 0
    assert report.execution_success_rate == 1.0

    assert report.results[0].passed is True
    assert report.results[1].passed is False
    assert report.results[1].execution_status == "completed"


def test_evaluate_dataset_empty(eval_agent):
    runner = FakeRunner({})

    with pytest.raises(ValueError, match="empty dataset"):
        asyncio.run(
            evaluate_dataset(
                runner=runner,
                agent=eval_agent,
                cases=[],
                dataset_name="empty-dataset",
            )
        )

    assert len(runner.contexts) == 0


def test_evaluate_dataset_session_isolation(
    eval_agent,
    eval_cases,
    successful_responses,
):
    runner = FakeRunner(successful_responses)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
        )
    )

    assert report.passed_cases == 2
    assert len(runner.contexts) == 2

    session_ids = {context.session_id for context in runner.contexts}

    run_ids = {context.run_id for context in runner.contexts}

    assert len(session_ids) == 2
    assert len(run_ids) == 2


def test_evaluate_dataset_failed_run(
    eval_agent,
    eval_cases,
    successful_responses,
):
    successful_responses["Find a Detroit techno artist."] = RunResult(
        output="Provider unavailable",
        status="failed",
        tool_calls=[],
    )

    runner = FakeRunner(successful_responses)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
        )
    )

    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.failed_cases == 1
    assert report.pass_rate == 0.5

    assert report.execution_error_cases == 1
    assert report.execution_success_rate == 0.5

    failed_result = report.results[0]

    assert failed_result.passed is False
    assert failed_result.execution_status == "failed"
    assert failed_result.error == "Agent execution unsuccessful"

    assert report.results[1].passed is True
    assert len(runner.contexts) == 2


def test_evaluate_dataset_execution_error(
    eval_agent,
    eval_cases,
    successful_responses,
    caplog,
):
    successful_responses["Find a Detroit techno artist."] = RuntimeError(
        "Simulated provider failure"
    )

    runner = FakeRunner(successful_responses)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
        )
    )

    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.failed_cases == 1
    assert report.pass_rate == 0.5

    assert report.execution_error_cases == 1
    assert report.execution_success_rate == 0.5

    failed_result = report.results[0]

    assert failed_result.execution_status == "error"
    assert failed_result.error == "RuntimeError"
    assert failed_result.passed is False

    assert report.results[1].passed is True
    assert len(runner.contexts) == 2

    assert "Simulated provider failure" in caplog.text
    assert "case-001" in caplog.text


def test_evaluation_with_judge(
    eval_agent,
    eval_cases,
    successful_responses,
):
    eval_cases[
        1
    ].expected.judge_rubric = "The answer must correctly identify the sum as four."

    runner = FakeRunner(successful_responses)
    judge = FakeJudge(score=5)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
            judge=judge,
        )
    )

    assert report.passed_cases == 2
    assert report.judge_requested_cases == 1
    assert report.judged_cases == 1
    assert report.judge_passed_cases == 1
    assert report.judge_pass_rate == 1.0
    assert report.judge_average_score == 5.0

    assert report.results[0].judge_result is None
    assert report.results[1].judge_result.passed is True

    assert len(judge.calls) == 1


def test_evaluation_without_judge(
    eval_agent,
    eval_cases,
    successful_responses,
):
    eval_cases[
        1
    ].expected.judge_rubric = "The answer must correctly identify the sum as four."

    runner = FakeRunner(successful_responses)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
        )
    )

    assert report.judged_cases == 0
    assert report.judge_requested_cases == 0
    assert report.judge_error_cases == 0
    assert report.judge_pass_rate is None
    assert report.pass_rate == 1.0


def test_semantic_deterministic_grading_differs(
    eval_agent,
    eval_cases,
    successful_responses,
):
    successful_responses["What is 2 + 2?"] = RunResult(
        output="The answer is four.",
        status="completed",
        tool_calls=[],
    )

    eval_cases[
        1
    ].expected.judge_rubric = "The answer must correctly identify the sum as four."

    runner = FakeRunner(successful_responses)
    judge = FakeJudge(score=5)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
            judge=judge,
        )
    )

    assert report.pass_rate == 0.5
    assert report.answer_pass_rate == 0.5
    assert report.judge_pass_rate == 1.0

    assert report.results[1].answer_passed is False
    assert report.results[1].judge_result.passed is True


def test_judge_executon_error(
    eval_agent,
    eval_cases,
    successful_responses,
):
    class FailingJudge:
        async def judge(
            self,
            question: str,
            answer: str,
            rubric: str,
        ) -> JudgeResult:
            raise RuntimeError("Simulated judge failure")

    eval_cases[1].expected.judge_rubric = "The answer must directly answer as four."

    runner = FakeRunner(successful_responses)
    judge = FailingJudge()

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
            judge=judge,
        )
    )

    assert report.pass_rate == 1.0
    assert report.execution_success_rate == 1.0
    assert report.execution_error_cases == 0

    assert report.judge_requested_cases == 1
    assert report.judged_cases == 0
    assert report.judge_error_cases == 1
    assert report.judge_pass_rate is None
    assert report.judge_average_score is None

    assert report.results[1].judge_error == "RuntimeError"
    assert report.results[1].judge_result is None


def test_multiple_judge_scores(
    eval_agent,
    eval_cases,
    successful_responses,
):

    eval_cases[0].expected.judge_rubric = "The answer must be music related."
    eval_cases[1].expected.judge_rubric = "The answer must directly answer as four."

    runner = FakeRunner(successful_responses)
    judge = FakeJudge(score=3)

    report = asyncio.run(
        evaluate_dataset(
            runner=runner,
            agent=eval_agent,
            cases=eval_cases,
            dataset_name="test-dataset",
            judge=judge,
        )
    )

    assert report.judged_cases == 2
    assert report.judge_passed_cases == 0
    assert report.judge_pass_rate == 0.0
    assert report.judge_average_score == 3.0
    assert report.pass_rate == 1.0
