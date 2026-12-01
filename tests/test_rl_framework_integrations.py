"""
Tests verifying framework-independent RL integrations (TRL & verl) and zero framework coupling
inside `enterprisesim.rl`.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest

from enterprisesim.rl.env import SplitProtectionError

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_PKG_DIR = REPO_ROOT / "src" / "enterprisesim" / "rl"
INTEGRATIONS_DIR = REPO_ROOT / "examples" / "rl_integrations"


def test_enterprisesim_rl_has_zero_trainer_framework_coupling() -> None:
    """Verify `src/enterprisesim/rl/*.py` never imports trl, verl, openrlhf, vllm, or torch."""
    forbidden = {"trl", "verl", "openrlhf", "vllm", "sglang", "ray", "deepspeed", "torch", "peft"}
    for py_file in sorted(RL_PKG_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in forbidden, f"{py_file.name} imports forbidden trainer dep: {root_mod}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in forbidden, f"{py_file.name} imports forbidden trainer dep: {root_mod}"


def test_trl_integration_cpu_smoke_and_split_protection() -> None:
    sys.path.insert(0, str(INTEGRATIONS_DIR))
    try:
        import trl_grpo_enterprisesim as trl_mod

        res = trl_mod.run_cpu_smoke_check()
        assert res["trl_reward_callback_match"] is True
        assert res["terminated"] is True
        assert res["trl_export_ok"] is True
        assert res["training_spec"]["model_id"] == "Qwen/Qwen3.5-9B"
        assert res["training_spec"]["fallback_model_id"] == "Qwen/Qwen3-8B"
        assert res["training_spec"]["training"]["allow_eval_split"] is False

        # Verify TRL adapter refuses protected held-out task CS04
        guarded = trl_mod.EnterpriseSimTRLEnvironment(task_id="CS01", worker_id="trl_guard_w0")
        try:
            with pytest.raises(SplitProtectionError):
                guarded.reset(options={"task_id": "CS04"})
        finally:
            guarded.close()
    finally:
        sys.path.remove(str(INTEGRATIONS_DIR))


def test_verl_agent_loop_cpu_smoke_and_loss_masking() -> None:
    sys.path.insert(0, str(INTEGRATIONS_DIR))
    try:
        import verl_agent_loop_enterprisesim as verl_mod

        res = verl_mod.run_cpu_smoke_check()
        assert res["verl_export_ok"] is True
        assert res["num_turns"] == 2
        # Verify environment observations & prompts are masked (0) while assistant actions are trained (1)
        assert res["turn_loss_masks"][0] == 0
        assert res["turn_loss_masks"][1] == 0
        assert res["turn_loss_masks"][2] == 1
        assert res["turn_loss_masks"][3] == 0
        assert res["metrics"]["assistant_turns_trained"] >= 2
        assert res["metrics"]["env_obs_turns_masked"] >= 3
    finally:
        sys.path.remove(str(INTEGRATIONS_DIR))
