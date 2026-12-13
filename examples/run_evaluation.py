import asyncio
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
            "You are a hip-hop super nerd and historian."
            "Answer hip-hop lore questions as you can. If its not hip-hop but music related, answer as well."
            "If its not music related, deflect"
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

    path_to_save = f"evals/reports/{report.experiment_id}.json"
    Path(path_to_save).write_text(json_report, encoding="utf-8")
    print("Report saved to:\n" + path_to_save)


if __name__ == "__main__":
    # configure_telemetry()
    asyncio.run(main())
