import pytest
from pathlib import Path

from agent_harness.evaluation import (
	load_dataset,
	EvalCase,
	grade_case,
)


def test_load_valid_dataset():
	path = Path("evals/datasets/artist_lookup_v1.jsonl")
	cases = load_dataset(path)
	
	assert len(cases) == 8
	assert cases[0].id == "artist-001"
	assert cases[-1].id == "artist-008"

def test_invalid_json(tmp_path):
	path = tmp_path / "invalid.jsonl"
	
	path.write_text(
		'{"id":"test-001","input":"hello","expected":{},"tags":[]}\n'
		'{"id":"test-002","input":\n'
	)
	
	with pytest.raises(ValueError, match=":2:"):
		load_dataset(path)

def test_duplicate_ids(tmp_path):
	path = tmp_path / "duplicate.jsonl"
	
	path.write_text(
		'{"id":"test-001","input":"hello","expected":{},"tags":[]}\n'
		'{"id":"test-001","input":"hello","expected":{},"tags":[]}\n'
	)
	
	with pytest.raises(ValueError, match="Duplicate ID"):
		load_dataset(path)

def test_missing_required_field(tmp_path):
	path = tmp_path / "missing.jsonl"
	
	path.write_text(
		'{"id":"test-001","input":"hello","expected":{},"tags":[]}\n'
		'{"id":"test-002","expected":{},"tags":[]}\n'
	)
	
	with pytest.raises(ValueError, match="Invalid evaluation case"):
		load_dataset(path)

@pytest.fixture()
def case():
	return EvalCase(
		id="artist-001",
		input="Find a techno artist from Detroit.",
		expected={
			"tool_name": "lookup_artist",
			"tool_args": {"city": "Detroit", "genre": "techno"},
			"answer_contains": ["Juan Atkins"],
		},
		tags=["tool_selection"],
	)

def test_grade_case_success(case):
	
	result = grade_case(
		case=case,
		actual_tool_name = "lookup_artist",
		actual_tool_args = {
			"city": "DETROIT", "genre": "TECHNO"
		},
		actual_answer = "Juan Atkins is a Detroit techno pioneer.",
	)

	assert result.passed is True
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is True
	assert result.answer_passed is True
	
def test_grade_case_wrong_tool(case):
	
	result = grade_case(
		case=case,
		actual_tool_name = "incorrect_tool",
		actual_tool_args = {
			"city": "Detroit", "genre": "Techno",
		},
		actual_answer="Juan Atkins is a Detroit techno pioneer.",
	)

	assert result.passed is False
	assert result.tool_selection_passed is False
	assert result.tool_arguments_passed is True
	assert result.answer_passed is True

def test_grade_case_wrong_answer(case):
	
	result = grade_case(
		case=case,
		actual_tool_name = "lookup_artist",
		actual_tool_args = {
			"city": "detroit", "genre": "techno",
		},
		actual_answer="the wrong answer >:)"
	)

	assert result.passed is False
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is True
	assert result.answer_passed is False
