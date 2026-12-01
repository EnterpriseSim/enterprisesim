"""
Regression tests for thin OpenEnv and Harbor adapters (`examples/adapters/`).

Verifies on live PostgreSQL 16 (zero GPU spend):
1. OpenEnv adapter (`EnterpriseSimOpenEnv` + FastAPI app + `EnterpriseSimOpenEnvClient`)
   executes `/reset`, `/step`, `/state`, preserves non-empty prompts & tool status, and
   fails closed with HTTP 403 on protected task `CS04`.
2. Harbor adapter (`generate_harbor_tasks.py`) emits valid `task.toml`, oracle-free
   `instruction.md`, `environment/docker-compose.yaml`, executable `tests/test.sh`,
   verified `reward.txt` / `reward.json`, and refuses protected splits (`CS04`, `MA10`).
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import pytest

from enterprisesim import SplitProtectionError

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_openenv_thin_adapter_smoke_and_split_protection_pg16() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        mod = importlib.import_module("examples.adapters.openenv_enterprisesim.client")
        report = mod.run_smoke_check(task_id="CS01", seed=42)
        assert report["adapter"] == "openenv_enterprisesim"
        assert report["task_id"] == "CS01"
        assert report["prompt_len"] > 50
        assert report["permitted_tools_count"] == 10
        assert report["step1_status"] == 200
        assert report["done"] is True
        assert report["state_step_count"] == 2
        assert report["evaluation_split"] == "dev_public"
        assert report["protected_split_blocked_http_403"] is True
    finally:
        sys.path.remove(str(REPO_ROOT))


def test_harbor_thin_adapter_generation_verification_and_split_guard_pg16(tmp_path: Path) -> None:
    harbor_dir = str(REPO_ROOT / "examples" / "adapters" / "harbor_enterprisesim")
    sys.path.insert(0, harbor_dir)
    try:
        mod = importlib.import_module("generate_harbor_tasks")

        for protected_tid in ("CS04", "MA10"):
            with pytest.raises(SplitProtectionError):
                mod.generate_harbor_task_bundle(task_id=protected_tid, output_root=tmp_path)

        report = mod.verify_harbor_bundle_locally(task_id="CS01", output_root=tmp_path, seed=42)
        assert report["adapter"] == "harbor_enterprisesim"
        assert report["task_id"] == "CS01"
        assert report["task_toml_valid"] is True
        assert report["docker_compose_valid"] is True
        assert report["test_sh_executable"] is True
        assert report["terminated"] is True
        assert isinstance(report["reward_txt_value"], float)
        assert all(isinstance(v, (int, float)) for v in report["reward_json"].values())
        assert report["reward_json"]["invariants_all_passed"] == 1
        assert report["diagnostics_json"]["task_id"] == "CS01"
        assert report["diagnostics_json"]["invariants_all_passed"] is True
        assert len(report["diagnostics_json"]["post_state_sha256"]) == 64
    finally:
        sys.path.remove(harbor_dir)
