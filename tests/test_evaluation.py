import pytest
from pathlib import Path

from agent_harness.evaluation import load_dataset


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
