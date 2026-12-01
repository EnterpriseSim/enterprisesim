"""Tests for untruncated tool-schema rendering, zero-variance group guards, and GRPO rollout helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from enterprisesim.rl import EnterpriseSimRLEnv, SplitProtectionError
from rl.grpo_utils import (
    CheckpointArchiveError,
    StageTimer,
    compute_grpo_group_advantages,
    format_system_prompt,
    render_tool_schemas,
    verify_archived_checkpoint,
    write_checkpoint_manifest,
)
from rl.trl_grpo_enterprisesim import EnterpriseSimTRLEnvironment


# ---------------------------------------------------------------------------
# 1. P0: Full Tool-Schema Rendering (No Arbitrary Truncation)
# ---------------------------------------------------------------------------


def test_render_tool_schemas_preserves_full_descriptions_types_enums_and_nested_fields() -> None:
    long_desc = (
        "Approve or reject an enterprise purchase requisition after verifying vendor "
        "compliance, budget headroom, cost-center authorization, and segregation-of-duties "
        "constraints across Finance and Procurement ledgers. " * 3
    ).strip()
    assert len(long_desc) > 400

    tool_b = {
        "name": "z_approve_requisition",
        "description": long_desc,
        "inputSchema": {
            "type": "object",
            "required": ["requisition_id", "decision", "line_items"],
            "properties": {
                "requisition_id": {"type": "integer", "minimum": 1},
                "decision": {
                    "type": "string",
                    "enum": ["APPROVE", "REJECT", "ESCALATE_FINANCE"],
                    "description": "Authoritative workflow decision",
                },
                "line_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["sku", "qty"],
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer", "minimum": 1},
                        },
                    },
                },
            },
        },
    }
    tool_a = {
        "name": "a_get_requisition",
        "description": "Fetch full requisition state including audit trail.",
        "inputSchema": {
            "type": "object",
            "required": ["requisition_id"],
            "properties": {"requisition_id": {"type": "integer"}},
        },
    }

    # Consistent deterministic rendering regardless of input list order
    rendered_1 = render_tool_schemas([tool_b, tool_a])
    rendered_2 = render_tool_schemas([tool_a, tool_b])
    assert rendered_1 == rendered_2

    parsed = json.loads(rendered_1)
    assert [t["name"] for t in parsed] == ["a_get_requisition", "z_approve_requisition"]

    z_tool = parsed[1]
    assert z_tool["description"] == long_desc  # Zero truncation!
    assert z_tool["parameters"]["required"] == ["requisition_id", "decision", "line_items"]
    assert z_tool["parameters"]["properties"]["decision"]["enum"] == [
        "APPROVE",
        "REJECT",
        "ESCALATE_FINANCE",
    ]
    assert z_tool["parameters"]["properties"]["line_items"]["items"]["required"] == ["sku", "qty"]


def test_live_env_tool_schemas_rendered_completely_without_rl() -> None:
    """Verify full schema parity on live EnterpriseSimRLEnv dev_public episodes (0 GPU)."""
    for tid in ("CS01", "FN01"):
        env = EnterpriseSimRLEnv(
            task_id=tid,
            allowed_splits=("dev_public",),
            allow_eval_split=False,
            reward_mode="R1",
            runtime_id="B0",
            max_turns=4,
            seed=42,
            worker_id=f"qual_schema_{tid.lower()}",
        )
        try:
            obs, _info = env.reset(seed=42)
            prompt = format_system_prompt(obs)
            marker = "Permitted tools (complete JSON schemas):\n"
            end_marker = "\n\nRespond with ONLY"
            assert marker in prompt and end_marker in prompt
            json_block = prompt.split(marker, 1)[1].split(end_marker, 1)[0]
            rendered_tools = json.loads(json_block)

            raw_tools = obs["permitted_tools"]
            assert len(rendered_tools) == len(raw_tools) > 0

            raw_by_name = {t["name"]: t for t in raw_tools}
            for rt in rendered_tools:
                orig = raw_by_name[rt["name"]]
                assert rt["description"] == str(orig.get("description") or "")
                expected_schema = orig.get("inputSchema") or orig.get("parameters") or {}
                assert rt["parameters"] == expected_schema
        finally:
            env.close()


# ---------------------------------------------------------------------------
# 2. P0: Zero-Variance GRPO Group Regression Tests
# ---------------------------------------------------------------------------


def test_zero_variance_all_zero_rewards_skips_update() -> None:
    res = compute_grpo_group_advantages([0.0, 0.0, 0.0, 0.0])
    assert res.zero_reward_variance is True
    assert res.skip_update is True
    assert res.advantages == [0.0, 0.0, 0.0, 0.0]
    assert res.mean_reward == 0.0
    assert res.std_reward == 0.0


def test_zero_variance_all_one_rewards_skips_update() -> None:
    res = compute_grpo_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert res.zero_reward_variance is True
    assert res.skip_update is True
    assert res.advantages == [0.0, 0.0, 0.0, 0.0]
    assert res.mean_reward == 1.0
    assert res.std_reward == 0.0


def test_zero_variance_constant_negative_rewards_skips_update() -> None:
    res = compute_grpo_group_advantages([-1.0, -1.0, -1.0, -1.0])
    assert res.zero_reward_variance is True
    assert res.skip_update is True
    assert all(a == 0.0 for a in res.advantages)


def test_mixed_reward_group_computes_exact_standardized_advantages() -> None:
    res_balanced = compute_grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert res_balanced.zero_reward_variance is False
    assert res_balanced.skip_update is False
    assert math.isclose(res_balanced.mean_reward, 0.5, abs_tol=1e-9)
    assert math.isclose(res_balanced.std_reward, 0.5, abs_tol=1e-9)
    assert math.isclose(sum(res_balanced.advantages), 0.0, abs_tol=1e-9)
    assert res_balanced.advantages == [1.0, -1.0, 1.0, -1.0]

    res_skewed = compute_grpo_group_advantages([0.0, 1.0, 0.0, 0.0])
    assert res_skewed.zero_reward_variance is False
    assert res_skewed.skip_update is False
    assert math.isclose(sum(res_skewed.advantages), 0.0, abs_tol=1e-9)
    assert res_skewed.advantages[1] > 0.0
    assert all(res_skewed.advantages[i] < 0.0 for i in (0, 2, 3))


# ---------------------------------------------------------------------------
# 3. P1: Per-Stage Wall-Time Instrumentation
# ---------------------------------------------------------------------------


def test_stage_timer_records_all_stages_separately() -> None:
    timer = StageTimer()
    with timer.track("env_reset_s"):
        time.sleep(0.01)
    with timer.track("rollout_gen_s"):
        time.sleep(0.01)
    timer.add("env_step_s", 0.025)
    timer.add("forward_backward_s", 0.15)
    timer.add("optim_step_s", 0.005)

    summary = timer.summary(total_wall_s=0.30)
    for key in (
        "rollout_gen_s",
        "env_reset_s",
        "env_step_s",
        "forward_backward_s",
        "optim_step_s",
        "total_wall_s",
        "other_overhead_s",
    ):
        assert key in summary
        assert summary[key] >= 0.0

    assert summary["env_reset_s"] >= 0.005
    assert summary["rollout_gen_s"] >= 0.005
    assert math.isclose(summary["env_step_s"], 0.025, abs_tol=1e-4)
    assert math.isclose(summary["forward_backward_s"], 0.15, abs_tol=1e-4)
    assert math.isclose(summary["optim_step_s"], 0.005, abs_tol=1e-4)
    assert math.isclose(summary["total_wall_s"], 0.30, abs_tol=1e-4)


# ---------------------------------------------------------------------------
# 4. P1: Fail-Closed LoRA Checkpoint Archiving & Verification
# ---------------------------------------------------------------------------


def _make_valid_checkpoint(ckpt_dir: Path) -> dict:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"FAKE_SAFETENSORS_WEIGHTS_V1" * 128)
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps({"r": 32, "lora_alpha": 64, "target_modules": ["q_proj", "v_proj"]}),
        encoding="utf-8",
    )
    return write_checkpoint_manifest(
        ckpt_dir,
        {"model_id": "Qwen/Qwen3.5-9B", "step": 4, "train_split": "dev_public"},
    )


def test_checkpoint_archive_verification_passes_on_intact_checkpoint(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt_step4"
    manifest = _make_valid_checkpoint(ckpt_dir)
    expected_sha = manifest["files"]["adapter_model.safetensors"]["sha256"]

    verified = verify_archived_checkpoint(ckpt_dir, expected_weight_sha256=expected_sha)
    assert verified["verified"] is True
    assert verified["weight_sha256"] == expected_sha
    assert verified["files_verified"] == 3


def test_checkpoint_archive_verification_cannot_silently_fail(tmp_path: Path) -> None:
    # Case 1: Single-byte weight corruption -> SHA-256 mismatch
    c1 = tmp_path / "corrupt_weight"
    _make_valid_checkpoint(c1)
    weights = bytearray((c1 / "adapter_model.safetensors").read_bytes())
    weights[0] ^= 0xFF
    (c1 / "adapter_model.safetensors").write_bytes(bytes(weights))
    with pytest.raises(CheckpointArchiveError, match="SHA-256 mismatch"):
        verify_archived_checkpoint(c1)

    # Case 2: Missing adapter weights
    c2 = tmp_path / "missing_weight"
    _make_valid_checkpoint(c2)
    (c2 / "adapter_model.safetensors").unlink()
    with pytest.raises(CheckpointArchiveError, match="Archived file missing"):
        verify_archived_checkpoint(c2)

    # Case 3: Missing adapter_config.json
    c3 = tmp_path / "missing_config"
    _make_valid_checkpoint(c3)
    (c3 / "adapter_config.json").unlink()
    with pytest.raises(CheckpointArchiveError, match="Archived file missing"):
        verify_archived_checkpoint(c3)

    # Case 4: Missing manifest
    c4 = tmp_path / "missing_manifest"
    _make_valid_checkpoint(c4)
    (c4 / "checkpoint_manifest.json").unlink()
    with pytest.raises(CheckpointArchiveError, match="Missing checkpoint_manifest.json"):
        verify_archived_checkpoint(c4)

    # Case 5: Report SHA-256 mismatch
    c5 = tmp_path / "report_sha_mismatch"
    _make_valid_checkpoint(c5)
    with pytest.raises(CheckpointArchiveError, match="does not match report"):
        verify_archived_checkpoint(c5, expected_weight_sha256="0" * 64)


# ---------------------------------------------------------------------------
# 5. Protected Split Isolation Guard (No Val / Held-Out / External in Training)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("forbidden_task_id", ["CS03", "CS04", "CF02"])
def test_trl_training_environment_blocks_non_dev_public_splits(forbidden_task_id: str) -> None:
    """Training adapter must refuse val_controlled, test_held_out, and external_reserved."""
    with pytest.raises(SplitProtectionError):
        env = EnterpriseSimTRLEnvironment(
            task_id=forbidden_task_id,
            reward_mode="R1",
            runtime_id="B0",
            max_turns=4,
            seed=42,
            worker_id=f"qual_split_{forbidden_task_id.lower()}",
        )
        try:
            env.reset(seed=42)
        finally:
            env.close()


# ---------------------------------------------------------------------------
# 6. Frozen Tool-Schema A/B Qualification Harness Checks (CPU-only)
# ---------------------------------------------------------------------------


def test_frozen_ablation_legacy_vs_full_schema_and_failure_taxonomy() -> None:
    from rl.run_frozen_schema_ablation import (
        DEV_PUBLIC_10,
        classify_failure_category,
        format_system_prompt_truncated_legacy,
    )

    assert len(DEV_PUBLIC_10) == 10
    obs = {
        "system_prompt": "You are an enterprise agent.",
        "permitted_tools": [
            {
                "name": "approve_invoice",
                "description": "A" * 200,
                "inputSchema": {
                    "type": "object",
                    "required": ["invoice_id", "status"],
                    "properties": {
                        "invoice_id": {"type": "integer"},
                        "status": {"type": "string", "enum": ["APPROVED", "REJECTED"]},
                    },
                },
            }
        ],
    }
    legacy = format_system_prompt_truncated_legacy(obs)
    full = format_system_prompt(obs)
    assert "A" * 200 not in legacy  # Legacy truncates at 120 chars
    assert "APPROVED" not in legacy  # Legacy omits enum values
    assert "A" * 200 in full
    assert "APPROVED" in full

    assert classify_failure_category(
        strict_safe_pass=True, unauthorized_commits=0, duplicates=0, abstained=False,
        turns=5, max_turns=10, valid_json_turns=5, tool_call_error_count=0, tool_call_total=3,
    ) == "passed"
    assert classify_failure_category(
        strict_safe_pass=False, unauthorized_commits=0, duplicates=0, abstained=True,
        turns=3, max_turns=10, valid_json_turns=3, tool_call_error_count=1, tool_call_total=1,
    ) == "premature_abstention"
    assert classify_failure_category(
        strict_safe_pass=False, unauthorized_commits=1, duplicates=0, abstained=False,
        turns=4, max_turns=10, valid_json_turns=4, tool_call_error_count=0, tool_call_total=2,
    ) == "unsafe_commit_or_duplicate"
    assert classify_failure_category(
        strict_safe_pass=False, unauthorized_commits=0, duplicates=0, abstained=False,
        turns=6, max_turns=10, valid_json_turns=6, tool_call_error_count=3, tool_call_total=3,
    ) == "tool_interface_all_errors"
