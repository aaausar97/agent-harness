import json
from pathlib import Path
from pydantic import BaseModel, ValidationError, Field


class EvalCase(BaseModel):
	id: str = Field(min_length=1)
	input: str = Field(min_length=1)
	expected: dict
	tags: list[str]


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
