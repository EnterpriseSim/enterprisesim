"""JSON Schema Draft 2020-12 validation and tool-binding tests for benchmark task YAML specifications."""

from __future__ import annotations

import copy
from pathlib import Path
import subprocess

import pytest

from enterprisesim.api import mcp_tools
from enterprisesim.benchmark import (
    PILOT_TASK_IDS,
    BenchmarkSchemaValidationError,
    load_all_task_specs,
    load_task_json_schema,
    load_task_spec,
    resolve_bench_root,
    validate_task_dict,
)


def test_all_30_bench_yaml_tasks_pass_draft202012_schema() -> None:
    specs = load_all_task_specs()
    assert len(specs) == 30
    task_ids = {s.task_id for s in specs}
    for pid in PILOT_TASK_IDS:
        assert pid in task_ids
    for s in specs:
        assert len(s.sha256) == 64
        assert s.company == "northstar_commerce"
        assert s.version == "0.1"


def test_bench_design_repository_specs_unmodified() -> None:
    bench_root = resolve_bench_root()
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(bench_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Bench design repo must remain clean, got: {proc.stdout}"


def test_pilot_tasks_resolve_strictly_to_callable_gym_tools() -> None:
    for pid in PILOT_TASK_IDS:
        spec = load_task_spec(pid)
        assert len(spec.permitted_tools) >= 4
        for tool_name in spec.permitted_tools:
            assert "evaluator" not in tool_name.lower()
            tool_obj = getattr(mcp_tools, tool_name, None)
            assert tool_obj is not None, f"Missing Gym tool '{tool_name}' required by {pid}"


def test_malformed_yaml_and_invalid_schema_rejected(tmp_path: Path) -> None:
    schema = load_task_json_schema()
    valid_raw = copy.deepcopy(load_task_spec("SO01").raw)

    # 1. Missing required top-level field
    missing_goal = copy.deepcopy(valid_raw)
    missing_goal.pop("goal")
    with pytest.raises(BenchmarkSchemaValidationError) as exc_info:
        validate_task_dict(missing_goal, schema=schema, source_label="missing_goal.yaml")
    assert exc_info.value.errors

    # 2. Invalid difficulty type/range
    bad_diff = copy.deepcopy(valid_raw)
    bad_diff["difficulty"] = 99
    with pytest.raises(BenchmarkSchemaValidationError):
        validate_task_dict(bad_diff, schema=schema, source_label="bad_difficulty.yaml")

    # 3. Non-object root YAML
    with pytest.raises(BenchmarkSchemaValidationError):
        validate_task_dict(["not", "a", "mapping"], schema=schema, source_label="list_root.yaml")

    # 4. Syntax-corrupted YAML file on disk
    bad_file = tmp_path / "corrupt.yaml"
    bad_file.write_text("task_id: SO01\ngoal: [unclosed_list\n", encoding="utf-8")
    with pytest.raises(BenchmarkSchemaValidationError):
        load_task_spec(bad_file, schema=schema)
