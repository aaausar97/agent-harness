from pydantic import BaseModel

from agent_harness.evaluation import EvaluationReport


class ExperimentComparison(BaseModel):
    baseline_id: str
    candidate_id: str
    dataset_name: str

    baseline_model: str
    candidate_model: str

    pass_rate_delta: float
    tool_selection_rate_delta: float
    tool_arguments_rate_delta: float
    trajectory_pass_rate_delta: float
    tool_budget_pass_rate_delta: float
    answer_pass_rate_delta: float
    execution_success_rate_delta: float

    judge_pass_rate_delta: float | None = None
    judge_average_score_delta: float | None = None

    duration_delta_seconds: float

    improved_cases: list[str]
    regressed_cases: list[str]
    unchanged_cases: list[str]


def optional_delta(
    baseline: float | None,
    candidate: float | None,
) -> float | None:
    if baseline is None or candidate is None:
        return None

    return candidate - baseline


def compare_reports(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
) -> ExperimentComparison:

    if baseline.dataset_name != candidate.dataset_name:
        raise ValueError("Cannot compare different datasets")

    baseline_results = {grade.case_id: grade for grade in baseline.results}

    candidate_results = {grade.case_id: grade for grade in candidate.results}

    if len(baseline_results) != len(baseline.results):
        raise ValueError("Duplicate case IDs in baseline report")

    if len(candidate_results) != len(candidate.results):
        raise ValueError("Duplicate case IDs in candidate report")

    if baseline_results.keys() != candidate_results.keys():
        raise ValueError("Reports contain different case IDs")

    improved_cases = []
    regressed_cases = []
    unchanged_cases = []

    for case_id in sorted(baseline_results):
        before = baseline_results[case_id]
        after = candidate_results[case_id]

        if not before.passed and after.passed:
            improved_cases.append(case_id)
        elif before.passed and not after.passed:
            regressed_cases.append(case_id)
        else:
            unchanged_cases.append(case_id)

    return ExperimentComparison(
        baseline_id=baseline.experiment_id,
        candidate_id=candidate.experiment_id,
        dataset_name=baseline.dataset_name,
        baseline_model=baseline.model,
        candidate_model=candidate.model,
        pass_rate_delta=(candidate.pass_rate - baseline.pass_rate),
        tool_selection_rate_delta=(
            candidate.tool_selection_rate - baseline.tool_selection_rate
        ),
        tool_arguments_rate_delta=(
            candidate.tool_arguments_rate - baseline.tool_arguments_rate
        ),
        trajectory_pass_rate_delta=(
            candidate.trajectory_pass_rate - baseline.trajectory_pass_rate
        ),
        tool_budget_pass_rate_delta=(
            candidate.tool_budget_pass_rate - baseline.tool_budget_pass_rate
        ),
        answer_pass_rate_delta=(candidate.answer_pass_rate - baseline.answer_pass_rate),
        execution_success_rate_delta=(
            candidate.execution_success_rate - baseline.execution_success_rate
        ),
        judge_pass_rate_delta=optional_delta(
            baseline.judge_pass_rate,
            candidate.judge_pass_rate,
        ),
        judge_average_score_delta=optional_delta(
            baseline.judge_average_score,
            candidate.judge_average_score,
        ),
        duration_delta_seconds=(candidate.duration_seconds - baseline.duration_seconds),
        improved_cases=improved_cases,
        regressed_cases=regressed_cases,
        unchanged_cases=unchanged_cases,
    )
