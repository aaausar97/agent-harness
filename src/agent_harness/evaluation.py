import json
import uuid
from collections import Counter
from pathlib import Path
from pydantic import BaseModel, ValidationError, Field
from typing import Literal

from agent_harness.agents import AgentDefinition
from agent_harness.runtime import (
	AgentRunner, 
	RunContext, 
	ToolCallRecord,
)


class ExpectedToolCall(BaseModel):
	name: str
	args: dict


class ExpectedResult(BaseModel):
	tool_calls: list[ExpectedToolCall]
	answer_contains: list[str]
	max_tool_calls: int = Field(ge=0)
	trajectory: Literal["exact", "unordered"] = "exact"
	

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


def normalize_args(value):
	if isinstance(value, str):
		return value.casefold()
	
	if isinstance(value, dict):
		return {
			key: normalize_args(item)
			for key, item in value.items()
		}
	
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
				data=json.loads(line)
			except json.JSONDecodeError as err:
				raise ValueError(
					f"{path}:{line_number}: Invalid JSON: {err}"
				) from err
			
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
		tool_selection_passed = (
			[call.name for call in expected_calls]
			== [call.name for call in actual_calls]
		)

		tool_arguments_passed = (
			len(expected_calls) == len(actual_calls)
			and all(
				normalize_args(expected.args) == normalize_args(actual.args)
				for expected, actual in zip(expected_calls, actual_calls)
			)
		)
	elif case.expected.trajectory == "unordered":
		tool_selection_passed = (
			Counter(call.name for call in expected_calls)
			== Counter(call.name for call in actual_calls)
		)
		
		tool_arguments_passed = (
			Counter(tool_call_key(call) for call in expected_calls)
			== Counter(tool_call_key(call) for call in actual_calls)
		)
	
	tool_call_count=len(actual_tool_calls)

	tool_budget_passed = (
		tool_call_count <= case.expected.max_tool_calls
	)
	
	trajectory_passed = (
		tool_selection_passed
		and tool_arguments_passed
	)
	
	answer_passed = all(
		expected_answer.lower() in actual_answer.lower()
		for expected_answer in case.expected.answer_contains
	)

	passed = (
		answer_passed 
		and trajectory_passed
		and tool_budget_passed
	)

	return GradeResult(
		case_id=case.id,
		passed=passed,
		trajectory_passed=trajectory_passed,
		tool_selection_passed=tool_selection_passed,
		tool_arguments_passed=tool_arguments_passed,
		tool_budget_passed=tool_budget_passed,
		tool_call_count=tool_call_count,
		answer_passed=answer_passed,
	)


async def evaluate_case(
	runner: AgentRunner,
	agent: AgentDefinition,
	case: EvalCase,
) -> GradeResult:
	context = RunContext(
		run_id=str(uuid.uuid4()),
		session_id=str(uuid.uuid4()),
	)

	result = await runner.run(
		agent=agent,
		message=case.input,
		context=context,
	)

	if result.status != "completed":
		tool_call_count = len(result.tool_calls)
		return GradeResult(
			case_id=case.id,
			passed=False,
			tool_selection_passed=False,
			tool_arguments_passed=False,
			trajectory_passed=False,
			tool_budget_passed=(
				tool_call_count <= case.expected.max_tool_calls
			),
			tool_call_count=tool_call_count,
			answer_passed=False,
		)
	
	tool_call_count = len(result.tool_calls)
	
	return grade_case(
		case=case,
		actual_tool_calls=result.tool_calls,
		actual_answer=result.output,
	)
