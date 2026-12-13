import pytest

from agent_harness.comparison import compare_reports
from agent_harness.evaluation import (
    EvaluationReport,
    GradeResult,
)


def make_grade(
    case_id: str,
    passed: bool,
) -> GradeResult:
    return GradeResult(
        case_id=case_id,
        passed=passed,
        tool_selection_passed=True,
        tool_arguments_passed=True,
        trajectory_passed=True,
        tool_budget_passed=True,
        tool_call_count=1,
        answer_passed=passed,
        execution_status="completed",
    )


def make_report(
    experiment_id: str,
    results: list[GradeResult],
    dataset_name: str = "test-dataset",
    model: str = "test-model",
    duration_seconds: float = 10.0,
) -> EvaluationReport:

    total = len(results)
    passed = sum(grade.passed for grade in results)

    return EvaluationReport(
        experiment_id=experiment_id,
        agent_name="test-agent",
        model=model,
        dataset_name=dataset_name,
        total_cases=total,
        passed_cases=passed,
        failed_cases=total - passed,

        pass_rate=passed / total,
        tool_selection_rate=1.0,
        tool_arguments_rate=1.0,
        trajectory_pass_rate=1.0,
        tool_budget_pass_rate=1.0,
        answer_pass_rate=passed / total,

        duration_seconds=duration_seconds,

        execution_error_cases=0,
        execution_success_rate=1.0,

        judge_requested_cases=0,
        judged_cases=0,
        judge_passed_cases=0,
        judge_error_cases=0,
        judge_pass_rate=None,
        judge_average_score=None,

        results=results,
    )


@pytest.fixture
def baseline():
    return make_report(
        experiment_id="baseline-001",
        model="model-a",
        results=[
            make_grade("case-001", True),
            make_grade("case-002", False),
            make_grade("case-003", True),
        ],
    )


def test_compare_reports_improvement(baseline):
    candidate = make_report(
        experiment_id="candidate-001",
        model="model-b",
        duration_seconds=8.0,
        results=[
            make_grade("case-001", True),
            make_grade("case-002", True),
            make_grade("case-003", True),
        ],
    )

    comparison = compare_reports(baseline, candidate)

    assert comparison.baseline_id == "baseline-001"
    assert comparison.candidate_id == "candidate-001"

    assert comparison.baseline_model == "model-a"
    assert comparison.candidate_model == "model-b"

    assert comparison.pass_rate_delta == pytest.approx(1 / 3)
    assert comparison.answer_pass_rate_delta == pytest.approx(1 / 3)
    assert comparison.trajectory_pass_rate_delta == 0.0
    assert comparison.duration_delta_seconds == -2.0

    assert comparison.improved_cases == ["case-002"]
    assert comparison.regressed_cases == []

    assert comparison.unchanged_cases == [
        "case-001",
        "case-003",
    ]


def test_compare_reports_regression(baseline):
    candidate = make_report(
        experiment_id="candidate-002",
        results=[
            make_grade("case-001", False),
            make_grade("case-002", False),
            make_grade("case-003", True),
        ],
    )

    comparison = compare_reports(baseline, candidate)

    assert comparison.pass_rate_delta == pytest.approx(-1 / 3)
    assert comparison.improved_cases == []
    assert comparison.regressed_cases == ["case-001"]

    assert comparison.unchanged_cases == [
        "case-002",
        "case-003",
    ]


def test_compare_reports_different_datasets(baseline):
    candidate = baseline.model_copy(
        update={"dataset_name": "different-dataset"}
    )

    with pytest.raises(ValueError, match="different datasets"):
        compare_reports(baseline, candidate)


def test_compare_reports_different_case_ids(baseline):
    candidate = make_report(
        experiment_id="candidate-003",
        results=[
            make_grade("case-001", True),
            make_grade("case-002", False),
            make_grade("case-004", True),
        ],
    )

    with pytest.raises(ValueError, match="different case IDs"):
        compare_reports(baseline, candidate)


def test_compare_reports_missing_judge(baseline):
    candidate = baseline.model_copy(
        update={
            "judge_pass_rate": 1.0,
            "judge_average_score": 5.0,
        }
    )

    comparison = compare_reports(baseline, candidate)

    assert comparison.judge_pass_rate_delta is None
    assert comparison.judge_average_score_delta is None


def test_compare_reports_judge_metrics(baseline):
    baseline = baseline.model_copy(
        update={
            "judge_pass_rate": 2 / 3,
            "judge_average_score": 3.5,
        }
    )

    candidate = baseline.model_copy(
        update={
            "judge_pass_rate": 1.0,
            "judge_average_score": 4.5,
        }
    )

    comparison = compare_reports(baseline, candidate)

    assert comparison.judge_pass_rate_delta == pytest.approx(1 / 3)
    assert comparison.judge_average_score_delta == 1.0


@pytest.mark.parametrize(
    "duplicate_side",
    ["baseline", "candidate"],
)
def test_compare_reports_duplicate_ids(
    baseline,
    duplicate_side,
):
    duplicate_report = make_report(
        experiment_id="duplicate-report",
        results=[
            make_grade("case-001", True),
            make_grade("case-001", False),
            make_grade("case-003", True),
        ],
    )

    if duplicate_side == "baseline":
        before, after = duplicate_report, baseline
    else:
        before, after = baseline, duplicate_report

    with pytest.raises(
        ValueError,
        match=f"Duplicate case IDs in {duplicate_side} report",
    ):
        compare_reports(before, after)


def test_compare_reports_reordered_cases(baseline):
    candidate = baseline.model_copy(
        update={
            "results": list(reversed(baseline.results)),
        }
    )

    comparison = compare_reports(baseline, candidate)

    assert comparison.pass_rate_delta == 0.0
    assert comparison.improved_cases == []
    assert comparison.regressed_cases == []

    assert comparison.unchanged_cases == [
        "case-001",
        "case-002",
        "case-003",
    ]
