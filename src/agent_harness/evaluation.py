import json
import uuid
from pathlib import Path
from pydantic import BaseModel, ValidationError, Field


class EvalCase(BaseModel):
	id: str = Field(min_length=1)
	input: str = Field(min_length=1)
	expected: dict
	tags: list[str]

class GradeResult(BaseModel):
	case_id: str
	passed: bool
	tool_selection_passed: bool
	tool_arguments_passed: bool
	answer_passed: bool


def normalize_args(args: dict | None) -> dict | None:
	if args is None:
		return None
	
	return {
		key: value.casefold() if isinstance(value, str) else value
		for key, value in args.items()
	}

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
	actual_tool_name: str | None,
	actual_tool_args: dict | None,
	actual_answer: str,
) -> GradeResult:
	
	tool_selection_passed = (
		case.expected["tool_name"] == actual_tool_name
	)

	tool_arguments_passed = (
		normalize_args(case.expected["tool_args"]) 
		== normalize_args(actual_tool_args)
	)

	answer_passed = all(
		answer.lower() in actual_answer.lower()
		for answer in case.expected["answer_contains"]
	)

	passed = (
		answer_passed 
		and tool_selection_passed 
		and tool_arguments_passed
	)

	return GradeResult(
		case_id=case.id,
		passed=passed,
		tool_selection_passed=tool_selection_passed,
		tool_arguments_passed=tool_arguments_passed,
		answer_passed=answer_passed,
	)
