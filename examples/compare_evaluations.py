import argparse
from pathlib import Path

from agent_harness.comparison import compare_reports
from agent_harness.evaluation import EvaluationReport


def load_report(path: Path) -> EvaluationReport:
    return EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Compare two evaluation experiments.")

    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)

    args = parser.parse_args()

    baseline = load_report(args.baseline)
    candidate = load_report(args.candidate)

    comparison = compare_reports(
        baseline=baseline,
        candidate=candidate,
    )

    print(comparison.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
