import json
import pytest
from pathlib import Path

from agent_harness.evaluation import (
	load_dataset,
	EvalCase,
	grade_case,
)
from agent_harness.runtime import ToolCallRecord


@pytest.fixture()
def case():
	return EvalCase(
		id="artist-001",
		input="Find a techno artist from Detroit.",
		expected = { 
			"tool_calls": [
				{
					"name":"lookup_artist",
					"args": {
						"city": "Detroit",
						"genre": "techno",
					},
				}
			],
			"answer_contains": ["Juan Atkins"],
			"trajectory": "exact",
			"max_tool_calls": 1,
		},
		tags=["tool_selection"],
	)

@pytest.fixture()
def valid_case():
	valid_case = {
		"id": "test-001",
		"input": "hello",
		"expected": {
			"tool_calls": [],
			"answer_contains": [],
			"max_tool_calls": 0,
		},
		"tags": [],
	}
	return valid_case

@pytest.fixture()
def multi_tool_case():
	return EvalCase(
		id="multi-tool-test",
		input="Find Detroit techno and Chicago hip-hop artists.",
		expected={
			"tool_calls": [
				{
					"name": "lookup_artist",
					"args": {"city": "Detroit", "genre": "techno"},
				},
				{
					"name": "lookup_artist",
					"args": {"city": "Chicago", "genre": "hip-hop"},
				},
			],
			"answer_contains": ["Juan Atkins", "Kanye West"],
			"max_tool_calls": 2,
			"trajectory": "unordered",
		},
		tags=["trajectory"]
	)


def test_load_valid_dataset():
	path = Path("evals/datasets/artist_lookup_v1.jsonl")
	cases = load_dataset(path)
	
	assert len(cases) == 15
	assert cases[0].id == "artist-001"
	assert cases[-1].id == "artist-015"

def test_invalid_json(tmp_path, valid_case):
	path = tmp_path / "invalid.jsonl"
	
	path.write_text(
		json.dumps(valid_case) + "\n"
		'{"id":"test-002","input":\n'
	)
	
	with pytest.raises(ValueError, match=":2:"):
		load_dataset(path)

def test_duplicate_ids(tmp_path, valid_case):
	path = tmp_path / "duplicate.jsonl"
	
	path.write_text(
		json.dumps(valid_case) + "\n"
		+ json.dumps(valid_case) + "\n"
	)
	
	with pytest.raises(ValueError, match="Duplicate ID"):
		load_dataset(path)

def test_missing_required_field(tmp_path, valid_case):
	path = tmp_path / "missing.jsonl"
	
	path.write_text(
		json.dumps(valid_case) + "\n"
		'{"id":"test-002","expected":{},"tags":[]}\n'
	)
	
	with pytest.raises(ValueError, match="Invalid evaluation case"):
		load_dataset(path)


def test_grade_case_success(case):
	
	result = grade_case(
		case=case,
		actual_tool_calls = [
			ToolCallRecord(
				name="lookup_artist",
				args={"city": "DETROIT", "genre": "TECHNO"},
			)
		],
		actual_answer = "Juan Atkins is a Detroit techno pioneer.",
	)

	assert result.passed is True
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is True
	assert result.answer_passed is True
	
def test_grade_case_wrong_tool(case):
	
	result = grade_case(
		case=case,
		actual_tool_calls = [
			ToolCallRecord(
				name="incorrect_tool",
				args={"city": "Detroit", "genre": "Techno"},
			)
		],
		actual_answer="Juan Atkins is a Detroit techno pioneer.",
	)

	assert result.passed is False
	assert result.tool_selection_passed is False
	assert result.tool_arguments_passed is True
	assert result.answer_passed is True

def test_grade_case_wrong_answer(case):
	
	result = grade_case(
		case=case,
		actual_tool_calls = [
			ToolCallRecord(
				name="lookup_artist",
				args={"city": "detroit", "genre": "techno"},
			)
		],
		actual_answer="the wrong answer >:)"
	)

	assert result.passed is False
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is True
	assert result.answer_passed is False

def test_unordered_trajectory_passes(multi_tool_case):
	actual_calls = [
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Chicago", "genre": "hip-hop"},
		),
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Detroit", "genre": "techno"},
		),
	]

	result = grade_case(
		case=multi_tool_case,
		actual_tool_calls=actual_calls,
		actual_answer="Juan Atkins and Kanye West",
	)
	
	assert result.trajectory_passed is True
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is True
	assert result.passed is True

def test_tool_wrong_arguemnts(multi_tool_case):
	actual_calls = [
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Atlanta", "genre": "hip-hop"},
		),
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Detroit", "genre": "rare groove"},
		),
	]

	result = grade_case(
		case=multi_tool_case,
		actual_tool_calls=actual_calls,
		actual_answer="Juan Atkins and Kanye West",
	)
	
	assert result.trajectory_passed is False
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is False
	assert result.passed is False

def test_duplicate_tool_calls(multi_tool_case):
	actual_calls = [
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Chicago", "genre": "hip-hop"},
		),
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Chicago", "genre": "techno"},
		),
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Chicago", "genre": "techno"},
		),
	]

	result = grade_case(
		case=multi_tool_case,
		actual_tool_calls=actual_calls,
		actual_answer="Juan Atkins and Kanye West",
	)
	
	assert result.trajectory_passed is False
	assert result.tool_selection_passed is False
	assert result.tool_arguments_passed is False
	assert result.tool_budget_passed is False
	assert result.tool_call_count == 3
	assert result.passed is False


def test_redorded_argument_keys(multi_tool_case):
	actual_calls = [
		ToolCallRecord(
			name="lookup_artist",
			args={"genre": "hip-hop", "city": "Chicago"},
		),
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Detroit", "genre": "techno"},
		),
	]

	result = grade_case(
		case=multi_tool_case,
		actual_tool_calls=actual_calls,
		actual_answer="Juan Atkins and Kanye West",
	)
	
	assert result.trajectory_passed is True
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is True
	assert result.passed is True

def test_redorded_test_calls(multi_tool_case):
	actual_calls = [
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Chicago", "genre": "hip-hop"},
		),
		ToolCallRecord(
			name="lookup_artist",
			args={"city": "Detroit", "genre": "techno"},
		),
	]
	multi_tool_case.expected.trajectory = "exact"
	result = grade_case(
		case=multi_tool_case,
		actual_tool_calls=actual_calls,
		actual_answer="Juan Atkins and Kanye West",
	)
	
	assert result.trajectory_passed is False
	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is False
	assert result.passed is False


@pytest.mark.parametrize(
	"genres,should_pass",
	[
		(["Techno", "House"], True),
		(["House", "Techno"], False),
	],
)
def test_nested_argument_normalization(genres, should_pass):
	case= EvalCase(
		id="nested-args-test",
		input="Search the Detroit music catalog.",
		expected={
			"tool_calls": [
				{
					"name": "search_catalog",
					"args": {
						"filters": {
							"city": "Detroit",
							"genre": ["techno", "house"],
						},
						"limit": 10,
					},
				}
			],
			"answer_contains": ["results"],
			"max_tool_calls": 1,
			"trajectory": "exact",
		},
		tags=["nested_arguments"],
	)

	actual_calls = [
		ToolCallRecord(
			name="search_catalog",
			args={
				"limit": 10,
				"filters": {
					"genre": genres,
					"city": "DETROIT",
				},
			},
		)
	]
	
	result = grade_case(
		case=case,
		actual_tool_calls=actual_calls,
		actual_answer="Found catalog results.",
	)

	assert result.tool_selection_passed is True
	assert result.tool_arguments_passed is should_pass
	assert result.trajectory_passed is should_pass
	assert result.passed is should_pass
