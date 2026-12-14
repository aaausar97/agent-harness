import logging
from pathlib import Path

from dotenv import load_dotenv

from agent_harness.agents import AgentDefinition
from agent_harness.evaluation import (
    evaluate_dataset,
    load_dataset,
)
from agent_harness.judges import LLMJudge
from agent_harness.langgraph_runner import LangGraphRunner

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


async def main():
    agent = AgentDefinition(
        name="Hip-Hop Nerd",
        instructions=(
            "You are a knowledgeable music historian specializing in hip-hop. "
            "Answer questions about music history, artists, and genres. "
            "Use the artist lookup tool when appropriate. "
            "Ask clarifying questions when required information is missing. "
            "Answer simple general knowledge questions directly. "
            "Do not invent tool results."
        ),
        model="openrouter:openrouter/free",
        allowed_tools=("lookup_artist",),
    )

    runner = LangGraphRunner()

    dataset_path = Path("evals/datasets/artist_lookup_v2.jsonl")
    eval_cases = load_dataset(dataset_path)

    judge = LLMJudge(model_id="openrouter:openrouter/free")

    report = await evaluate_dataset(
        runner=runner,
        agent=agent,
        cases=eval_cases,
        dataset_name=dataset_path.stem,
        judge=judge,
    )

    json_report = report.model_dump_json(indent=2)
    print("Evaluation Completed\n" + "------------------\n" + json_report)

    failed_result_ids = [
        failed_result.case_id
        for failed_result in report.results
        if not failed_result.passed
    ]
    print("Failed cases:\n" + "\n".join(failed_result_ids))

    reports_dir = Path("evals/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / f"{report.experiment_id}.json"

    report_path.write_text(json_report, encoding="utf-8")

    print(f"Report saved to:\n{report_path}")
