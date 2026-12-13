import json
import logging
import uuid
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from agent_harness.agents import AgentDefinition
from agent_harness.judges import (
    AnswerJudge,
    JudgeResult,
)
from agent_harness.runtime import (
    AgentRunner,
    RunContext,
    ToolCallRecord,
)

logger = logging.getLogger(__name__)


class ExpectedToolCall(BaseModel):
    name: str
    args: dict


class ExpectedResult(BaseModel):
    tool_calls: list[ExpectedToolCall]
    answer_contains: list[str]
    max_tool_calls: int = Field(ge=0)
    trajectory: Literal["exact", "unordered"] = "exact"
    judge_rubric: str | None = None


class EvalCase(BaseModel):
    id: str = Field(min_length=1)
    input: str = Field(min_length=1)
    expected: ExpectedResult
    tags: list[str]


class GradeResult(BaseModel):
    case_id: str
    passed: bool
    tool_selection_passed: bool
    tool_arguments_passed: bool
    trajectory_passed: bool
    tool_budget_passed: bool = True
    tool_call_count: int = 0
    answer_passed: bool

    actual_answer: str | None = None
    actual_tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    run_id: str | None = None

    judge_result: JudgeResult | None = None
    judge_error: str | None = None

    execution_status: Literal[
        "completed",
        "failed",
        "error",
    ] = "completed"

    error: str | None = None


class EvaluationReport(BaseModel):
    experiment_id: str
    agent_name: str
    model: str
    dataset_name: str

    total_cases: int
    passed_cases: int
    failed_cases: int

    pass_rate: float
    tool_selection_rate: float
    tool_arguments_rate: float
    trajectory_pass_rate: float
    tool_budget_pass_rate: float
    answer_pass_rate: float

    judge_requested_cases: int = 0
    judged_cases: int = 0
    judge_passed_cases: int = 0
    judge_error_cases: int = 0
    judge_pass_rate: float | None = None
    judge_average_score: float | None = None

    duration_seconds: float

    results: list[GradeResult]

    execution_error_cases: int
    execution_success_rate: float


def normalize_args(value):
    if isinstance(value, str):
        return value.casefold()

    if isinstance(value, dict):
        return {key: normalize_args(item) for key, item in value.items()}

    if isinstance(value, list):
        return [normalize_args(item) for item in value]

    return value


def tool_call_key(call: ExpectedToolCall | ToolCallRecord) -> tuple:
    return (
        call.name,
        json.dumps(
            normalize_args(call.args),
            sort_keys=True,
            separators=(",", ":"),
        ),
    )


def load_dataset(path: Path) -> list[EvalCase]:
    cases = []
    seen_ids = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{line_number}: Invalid JSON: {err}") from err

            try:
                case = EvalCase.model_validate(data)
            except ValidationError as err:
                raise ValueError(
                    f"{path}:{line_number}: Invalid evaluation case - {err}"
                ) from err

            if case.id in seen_ids:
                raise ValueError(f"{path}:{line_number}: Duplicate ID - {case.id}")

            seen_ids.add(case.id)
            cases.append(case)

    return cases


def grade_case(
    case: EvalCase,
    actual_tool_calls: list[ToolCallRecord],
    actual_answer: str,
) -> GradeResult:

    expected_calls = case.expected.tool_calls
    actual_calls = actual_tool_calls

    if case.expected.trajectory == "exact":
        tool_selection_passed = [call.name for call in expected_calls] == [
            call.name for call in actual_calls
        ]

        tool_arguments_passed = len(expected_calls) == len(actual_calls) and all(
            normalize_args(expected.args) == normalize_args(actual.args)
            for expected, actual in zip(expected_calls, actual_calls, strict=False)
        )
    elif case.expected.trajectory == "unordered":
        tool_selection_passed = Counter(
            call.name for call in expected_calls
        ) == Counter(call.name for call in actual_calls)

        tool_arguments_passed = Counter(
            tool_call_key(call) for call in expected_calls
        ) == Counter(tool_call_key(call) for call in actual_calls)

    tool_call_count = len(actual_tool_calls)

    tool_budget_passed = tool_call_count <= case.expected.max_tool_calls

    trajectory_passed = tool_selection_passed and tool_arguments_passed

    answer_passed = all(
        expected_answer.lower() in actual_answer.lower()
        for expected_answer in case.expected.answer_contains
    )

    passed = answer_passed and trajectory_passed and tool_budget_passed

    return GradeResult(
        case_id=case.id,
        passed=passed,
        trajectory_passed=trajectory_passed,
        tool_selection_passed=tool_selection_passed,
        tool_arguments_passed=tool_arguments_passed,
        tool_budget_passed=tool_budget_passed,
        tool_call_count=tool_call_count,
        answer_passed=answer_passed,
        actual_answer=actual_answer,
        actual_tool_calls=actual_tool_calls,
    )


async def evaluate_case(
    runner: AgentRunner,
    agent: AgentDefinition,
    case: EvalCase,
    judge: AnswerJudge | None = None,
) -> GradeResult:
    context = RunContext(
        run_id=str(uuid.uuid4()),
        session_id=str(uuid.uuid4()),
    )
    try:
        result = await runner.run(
            agent=agent,
            message=case.input,
            context=context,
        )
    except Exception as err:
        logger.exception(
            f"Execution error | case_id={case.id} | run_id={context.run_id}"
        )
        return GradeResult(
            case_id=case.id,
            passed=False,
            tool_selection_passed=False,
            tool_arguments_passed=False,
            trajectory_passed=False,
            tool_budget_passed=False,
            tool_call_count=0,
            answer_passed=False,
            actual_ansswer=None,
            actual_tool_calls=[],
            run_id=context.run_id,
            execution_status="error",
            error=type(err).__name__,
        )

    if result.status != "completed":
        logger.warning(
            f"Execution unsuccessful | case_id={case.id} | run_id={context.run_id}"
        )
        tool_call_count = len(result.tool_calls)
        return GradeResult(
            case_id=case.id,
            passed=False,
            tool_selection_passed=False,
            tool_arguments_passed=False,
            trajectory_passed=False,
            tool_budget_passed=False,
            tool_call_count=tool_call_count,
            answer_passed=False,
            actual_answer=None,
            actual_tool_calls=[],
            run_id=context.run_id,
            execution_status="failed",
            error="Agent execution unsuccessful",
        )

    grade = grade_case(
        case=case,
        actual_tool_calls=result.tool_calls,
        actual_answer=result.output,
    )

    grade.run_id = context.run_id

    if judge is not None and case.expected.judge_rubric:
        try:
            grade.judge_result = await judge.judge(
                question=case.input,
                answer=result.output,
                rubric=case.expected.judge_rubric,
            )
        except Exception as err:
            logger.exception("Judge failed | case_id=%s", case.id)

            grade.judge_error = type(err).__name__

    return grade


async def evaluate_dataset(
    runner: AgentRunner,
    agent: AgentDefinition,
    cases: list[EvalCase],
    dataset_name: str,
    judge: AnswerJudge | None = None,
) -> EvaluationReport:

    if not cases:
        raise ValueError("Cannot evaluate an empty dataset")

    experiment_id = str(uuid.uuid4())
    grade_results = []
    total_cases = len(cases)

    logger.info(
        "Experiment started: | id=%s | agent=%s | model=%s | cases=%d",
        experiment_id,
        agent.name,
        agent.model,
        total_cases,
    )

    start_time = perf_counter()

    for index, case in enumerate(cases, start=1):
        logger.info(
            "Evaluating case %d/%d | case_id=%s",
            index,
            total_cases,
            case.id,
        )

        grade = await evaluate_case(
            runner=runner,
            agent=agent,
            case=case,
            judge=judge,
        )

        grade_results.append(grade)

        logger.info(
            "Case evaluated | case_id=%s | passed=%s | status=%s",
            case.id,
            grade.passed,
            grade.execution_status,
        )

    passed_cases = sum(grade.passed for grade in grade_results)

    pass_rate = passed_cases / total_cases

    tool_selection_rate = (
        sum(grade.tool_selection_passed for grade in grade_results) / total_cases
    )

    tool_arguments_rate = (
        sum(grade.tool_arguments_passed for grade in grade_results) / total_cases
    )

    trajectory_pass_rate = (
        sum(grade.trajectory_passed for grade in grade_results) / total_cases
    )

    tool_budget_pass_rate = (
        sum(grade.tool_budget_passed for grade in grade_results) / total_cases
    )

    answer_pass_rate = sum(grade.answer_passed for grade in grade_results) / total_cases

    failed_cases = total_cases - passed_cases

    judge_results = [
        grade.judge_result for grade in grade_results if grade.judge_result is not None
    ]

    judged_cases = len(judge_results)

    judge_passed_cases = sum(judge_grade.passed for judge_grade in judge_results)

    judge_error_cases = sum(grade.judge_error is not None for grade in grade_results)

    judge_requested_cases = sum(
        judge is not None and bool(case.expected.judge_rubric) for case in cases
    )

    judge_pass_rate = judge_passed_cases / judged_cases if judged_cases else None

    judge_average_score = (
        sum(judge_grade.score for judge_grade in judge_results) / judged_cases
        if judged_cases
        else None
    )

    execution_error_cases = sum(
        grade.execution_status != "completed" for grade in grade_results
    )

    execution_success_rate = (total_cases - execution_error_cases) / total_cases

    duration_seconds = perf_counter() - start_time

    logger.info(
        "Experiment completed | id=%s | pass_rate=%.2f%% | duraation=%.2fs",
        experiment_id,
        pass_rate * 100,
        duration_seconds,
    )

    return EvaluationReport(
        experiment_id=experiment_id,
        agent_name=agent.name,
        model=agent.model,
        dataset_name=dataset_name,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=pass_rate,
        tool_selection_rate=tool_selection_rate,
        tool_arguments_rate=tool_arguments_rate,
        trajectory_pass_rate=trajectory_pass_rate,
        tool_budget_pass_rate=tool_budget_pass_rate,
        answer_pass_rate=answer_pass_rate,
        judge_requested_cases=judge_requested_cases,
        judged_cases=judged_cases,
        judge_passed_cases=judge_passed_cases,
        judge_error_cases=judge_error_cases,
        judge_pass_rate=judge_pass_rate,
        judge_average_score=judge_average_score,
        duration_seconds=duration_seconds,
        results=grade_results,
        execution_error_cases=execution_error_cases,
        execution_success_rate=execution_success_rate,
    )
