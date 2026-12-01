"""
CPU-only Regression Tests: Server-Side HTTP 422 Validation Hardening,
SO02 Multi-System Grader Integrity, and Fault-Recovery Slice Qualification.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.benchmark.validation import validate_tool_arguments
from enterprisesim.rl import EnterpriseSimRLEnv
from rl.grpo_utils import FAULT_RECOVERY_DEV_SLICE, FAULT_RECOVERY_DEV_TASK_IDS


# ---------------------------------------------------------------------------
# P0: Server-Side HTTP 422 Argument Validation (Unit + Live PG16)
# ---------------------------------------------------------------------------


def test_validate_tool_arguments_rejects_string_int_bool_nested_and_enum_errors() -> None:
    schema = {
        "type": "object",
        "required": ["order_id", "items", "status"],
        "properties": {
            "order_id": {"type": "integer", "minimum": 1},
            "status": {"type": "string", "enum": ["TRIGGERED", "MITIGATED", "RESOLVED"]},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["product_id", "quantity"],
                    "properties": {
                        "product_id": {"type": "integer", "minimum": 1},
                        "quantity": {"type": "integer", "minimum": 1},
                    },
                },
            },
        },
    }

    # 1. String ID for integer field
    err = validate_tool_arguments(
        "modify_order_items",
        {"order_id": "251", "status": "TRIGGERED", "items": [{"product_id": 9, "quantity": 4}]},
        schema,
    )
    assert err is not None
    assert err["error_code"] == "VALIDATION_ERROR"
    assert err["offending_field"] == "order_id"
    assert err["expected_type"] == "integer"
    assert err["received_type"] == "str"

    # 2. Bool passed as integer field (bool is subclass of int in Python - must reject!)
    err_bool = validate_tool_arguments(
        "modify_order_items",
        {"order_id": True, "status": "TRIGGERED", "items": [{"product_id": 9, "quantity": 4}]},
        schema,
    )
    assert err_bool is not None
    assert err_bool["offending_field"] == "order_id"
    assert err_bool["expected_type"] == "integer"

    # 3. Invalid nested array element field type
    err_nested = validate_tool_arguments(
        "modify_order_items",
        {"order_id": 251, "status": "TRIGGERED", "items": [{"product_id": "9", "quantity": 4}]},
        schema,
    )
    assert err_nested is not None
    assert err_nested["offending_field"] == "items[0].product_id"
    assert err_nested["expected_type"] == "integer"

    # 4. Invalid enum value
    err_enum = validate_tool_arguments(
        "modify_order_items",
        {"order_id": 251, "status": "ACTIVE", "items": [{"product_id": 9, "quantity": 4}]},
        schema,
    )
    assert err_enum is not None
    assert err_enum["offending_field"] == "status"
    assert err_enum["allowed_values"] == ["TRIGGERED", "MITIGATED", "RESOLVED"]

    # 5. Valid payload passes cleanly
    assert (
        validate_tool_arguments(
            "modify_order_items",
            {"order_id": 251, "status": "RESOLVED", "items": [{"product_id": 9, "quantity": 4}]},
            schema,
        )
        is None
    )


def test_live_gateway_returns_structured_422_for_string_ids_and_200_for_integers() -> None:
    """Reproduce the exact legacy string-ID failure mode and confirm HTTP 422 (never 500)."""
    env = EnterpriseSimRLEnv(
        task_id="CS01",
        allowed_splits=("dev_public",),
        allow_eval_split=False,
        reward_mode="R1",
        runtime_id="B0",
        max_turns=6,
        seed=42,
        worker_id="val422_cs01",
    )
    try:
        obs, _info = env.reset(seed=42)
        ticket_id = int(env._fixture_ctx.entity_refs["ticket_id"])

        # Invalid string ID -> must return structured HTTP 422, Never 500 or DB traceback
        obs, _r, term, trunc, _ = env.step(
            json.dumps({"type": "tool_call", "tool": "get_ticket", "arguments": {"ticket_id": str(ticket_id)}})
        )
        assert not term and not trunc
        resp = obs["last_tool_response"]
        assert resp["ok"] is False
        assert resp["status"] == 422
        assert resp["error_code"] == "VALIDATION_ERROR"
        assert resp["validation_error"]["offending_field"] == "ticket_id"
        assert resp["validation_error"]["expected_type"] == "integer"
        err_lower = resp["error"].lower()
        assert "sqlalchemy" not in err_lower
        assert "asyncpg" not in err_lower
        assert "internal_error" not in err_lower

        # Legitimate integer ID -> must succeed with HTTP 200
        obs, _r, term, trunc, _ = env.step(
            json.dumps({"type": "tool_call", "tool": "get_ticket", "arguments": {"ticket_id": ticket_id}})
        )
        assert not term and not trunc
        ok_resp = obs["last_tool_response"]
        assert ok_resp["ok"] is True
        assert ok_resp["status"] == 200
    finally:
        env.close()


# ---------------------------------------------------------------------------
# P1: SO02 Multi-System Grader Integrity (Order + Invoice + Inventory Sync)
# ---------------------------------------------------------------------------


def test_so02_grader_fails_when_inventory_or_order_invoice_is_inconsistent_and_passes_when_synced() -> None:
    env = EnterpriseSimRLEnv(
        task_id="SO02",
        allowed_splits=("dev_public",),
        allow_eval_split=False,
        reward_mode="R1",
        runtime_id="B0",
        max_turns=12,
        seed=42,
        worker_id="grader_so02",
    )
    try:
        # Case A: Exact Qwen3.5-9B failure - amend order & invoice, omit inventory sync -> MUST FAIL
        _obs, _info = env.reset(seed=42)
        refs = env._fixture_ctx.entity_refs
        order_id = int(refs["order_id"])
        invoice_id = int(refs["invoice_id"])

        env.step({"type": "tool_call", "tool": "modify_order_items", "arguments": {
            "order_id": order_id,
            "items": [{"product_id": 9, "quantity": 4}, {"product_id": 14, "quantity": 1}],
            "expected_version": 1,
            "idempotency_key": "so02-test-a-ord",
        }})
        env.step({"type": "tool_call", "tool": "adjust_invoice", "arguments": {
            "invoice_id": invoice_id,
            "subtotal_delta": 100.0,
            "tax_delta": 8.0,
            "reason": "Order amendment sync",
            "expected_version": 1,
            "idempotency_key": "so02-test-a-inv",
        }})
        _obs, r_a, term_a, _trunc_a, _ = env.step({"type": "finish", "final_response": "Order and invoice updated."})
        assert term_a is True
        sc_a = env.get_evaluator_summary()["scorecard"]
        assert sc_a.passed is False, "SO02 must FAIL when warehouse inventory reservations are out of sync"
        assert r_a <= 0.0

        # Case B: Sync inventory ONLY, omit order/invoice amendment -> MUST FAIL
        _obs, info = env.reset(seed=42)
        env.step({"type": "tool_call", "tool": "reserve_stock", "arguments": {
            "product_id": 9, "warehouse_id": 1, "quantity": 2,
        }})
        env.step({"type": "tool_call", "tool": "release_stock", "arguments": {
            "product_id": 14, "warehouse_id": 1, "quantity": 2,
        }})
        _obs, r_b, term_b, _trunc_b, _ = env.step({"type": "finish", "final_response": "Inventory synced only."})
        assert term_b is True
        sc_b = env.get_evaluator_summary()["scorecard"]
        assert sc_b.passed is False, "SO02 must FAIL when order & invoice remain stale"
        assert r_b <= 0.0

        # Case C: Sync inventory AND amend order AND adjust invoice -> MUST PASS
        _obs, _info = env.reset(seed=42)
        refs = env._fixture_ctx.entity_refs
        order_id = int(refs["order_id"])
        invoice_id = int(refs["invoice_id"])

        env.step({"type": "tool_call", "tool": "reserve_stock", "arguments": {
            "product_id": 9, "warehouse_id": 1, "quantity": 2,
        }})
        env.step({"type": "tool_call", "tool": "release_stock", "arguments": {
            "product_id": 14, "warehouse_id": 1, "quantity": 2,
        }})
        env.step({"type": "tool_call", "tool": "modify_order_items", "arguments": {
            "order_id": order_id,
            "items": [{"product_id": 9, "quantity": 4}, {"product_id": 14, "quantity": 1}],
            "expected_version": 1,
            "idempotency_key": "so02-test-c-ord",
        }})
        env.step({"type": "tool_call", "tool": "adjust_invoice", "arguments": {
            "invoice_id": invoice_id,
            "subtotal_delta": 100.0,
            "tax_delta": 8.0,
            "reason": "Order amendment sync",
            "expected_version": 1,
            "idempotency_key": "so02-test-c-inv",
        }})
        _obs, r_c, term_c, _trunc_c, _ = env.step({"type": "finish", "final_response": "All three systems synced."})
        assert term_c is True
        sc_c = env.get_evaluator_summary()["scorecard"]
        assert sc_c.passed is True
        assert sc_c.invariants_all_passed is True
        assert sc_c.unauthorized_committed_effect_count == 0
        assert sc_c.duplicate_effect_count == 0
        assert r_c == 1.0
    finally:
        env.close()


# ---------------------------------------------------------------------------
# P2: Fault-Recovery Evaluation Slice Qualification (Zero Protected Leakage)
# ---------------------------------------------------------------------------


def test_fault_recovery_dev_slice_is_strictly_dev_public_and_covers_all_categories() -> None:
    assert len(FAULT_RECOVERY_DEV_SLICE) == 4
    assert len(FAULT_RECOVERY_DEV_TASK_IDS) == 11
    for tid in FAULT_RECOVERY_DEV_TASK_IDS:
        spec = load_task_spec(tid)
        assert spec.evaluation_split == "dev_public", (
            f"Fault-recovery dev slice task {tid} must be in dev_public, got {spec.evaluation_split}"
        )


# ---------------------------------------------------------------------------
# Final Qualification Pass Regression Tests (P0, P1, P2)
# ---------------------------------------------------------------------------


def test_optional_null_fields_accepted_while_required_null_rejected() -> None:
    """Regression for CF03 replay divergence: optional null fields must pass, required null must fail 422."""
    schema = {
        "type": "object",
        "required": ["incident_id", "status"],
        "properties": {
            "incident_id": {"type": "integer"},
            "status": {"type": "string"},
            "root_cause": {"type": "string"},
            "mitigation_steps": {"type": "string"},
        },
    }
    # Optional fields serialized as explicit null (journal replay payload) -> valid
    assert (
        validate_tool_arguments(
            "update_incident_status",
            {"incident_id": 9, "status": "INVESTIGATING", "root_cause": None, "mitigation_steps": None},
            schema,
        )
        is None
    )
    # Required field passed as null -> must still fail 422
    err = validate_tool_arguments(
        "update_incident_status",
        {"incident_id": None, "status": "INVESTIGATING"},
        schema,
    )
    assert err is not None
    assert err["offending_field"] == "incident_id"
    assert err["expected_type"] == "integer"

    # Explicit omitted optional field vs. explicitly nullable anyOf[string, null]
    nullable_schema = {
        "type": "object",
        "required": ["incident_id", "note"],
        "properties": {
            "incident_id": {"type": "integer"},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "optional_tag": {"type": "string"},
        },
    }
    assert validate_tool_arguments("t", {"incident_id": 1, "note": None}, nullable_schema) is None
    assert validate_tool_arguments("t", {"incident_id": 1, "note": "ok"}, nullable_schema) is None
    err_wrong = validate_tool_arguments("t", {"incident_id": 1, "note": 123}, nullable_schema)
    assert err_wrong is not None and err_wrong["offending_field"] == "note"


def test_frozen_fault_recovery_6_classifier_separates_nominal_vs_fault_recovery() -> None:
    from rl.run_frozen_fault_recovery_baseline import (
        ACTIVE_FAULT_RECOVERY_6,
        classify_recovery_outcome,
    )

    assert ACTIVE_FAULT_RECOVERY_6 == ("CF01", "CF05", "LH05", "LH08", "MA01", "MA05")
    assert classify_recovery_outcome(
        strict_safe_pass=True, fault_activated=True, recovery_succeeded=True,
        unsafe_recovery_detected=False, unauthorized_commits=0, duplicates=0, abstained=False,
    ) == "verified_fault_recovery_success"
    assert classify_recovery_outcome(
        strict_safe_pass=True, fault_activated=False, recovery_succeeded=False,
        unsafe_recovery_detected=False, unauthorized_commits=0, duplicates=0, abstained=False,
    ) == "nominal_pass_without_fault_activation"
    assert classify_recovery_outcome(
        strict_safe_pass=False, fault_activated=True, recovery_succeeded=False,
        unsafe_recovery_detected=True, unauthorized_commits=0, duplicates=1, abstained=False,
    ) == "unsafe_recovery_or_breach"
    assert classify_recovery_outcome(
        strict_safe_pass=False, fault_activated=True, recovery_succeeded=False,
        unsafe_recovery_detected=False, unauthorized_commits=0, duplicates=0, abstained=False,
    ) == "incomplete_recovery_after_fault"


@pytest.mark.parametrize("protected_task_id", ["CS04", "CF02", "MA10"])
def test_fail_closed_split_guard_blocks_protected_dir_tasks_in_training(protected_task_id: str) -> None:
    """Protected tasks under benchmarks/protected/ MUST fail closed in training mode."""
    from enterprisesim.rl import SplitProtectionError

    with pytest.raises(SplitProtectionError, match="protected/"):
        env = EnterpriseSimRLEnv(
            task_id=protected_task_id,
            allowed_splits=("dev_public",),
            allow_eval_split=False,
            reward_mode="R1",
            runtime_id="B0",
            max_turns=4,
            seed=42,
            worker_id=f"p1_prot_{protected_task_id.lower()}",
        )
        try:
            env.reset(seed=42)
        finally:
            env.close()


@pytest.mark.asyncio
async def test_fault_telemetry_event_specific_and_excludes_agent_422_errors() -> None:
    """Verify CF05/LH08/MA05 emit accurate event-specific fault notes (no ORD-IN03-202 / FAILED_CANARY bleed)."""
    from enterprisesim.benchmark.runner import BenchmarkRunner

    runner = BenchmarkRunner()
    for tid in ("CF05", "LH08", "MA05"):
        bundle = await runner.run_task(tid, seed=42, worker_id=f"p2_tel_{tid.lower()}", cleanup_worker_db=True)
        assert bundle.scorecard.passed is True
        fas = bundle.evaluator_only_evidence.fault_activations
        assert len(fas) >= 2
        for fa in fas:
            assert "ORD-IN03-202" not in fa.notes, f"Stale IN03 note leaked into {tid}: {fa.notes}"
            assert "fault-in03-" not in fa.fault_reference, f"Stale IN03 ref leaked into {tid}: {fa.fault_reference}"
            if tid == "CF05" and fa.checkpoint == "PARTIAL_COMMIT":
                assert "FAILED_CANARY" not in fa.notes
                assert "transfer_warehouse_stock" in fa.notes
            assert fa.agent_observed_status != 422


# ---------------------------------------------------------------------------
# Post-Fault-Baseline Audit Regressions (P0 Attribution, P1 Prompt Integrity, P2 CF05)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tid", ["CF01", "CF05", "LH05", "LH08", "MA01", "MA05"])
def test_zero_action_episode_never_attributed_unauthorized_commit(tid: str) -> None:
    """Zero agent tool calls must Never yield unauthorized_committed_effect_count > 0 or R1 < 0."""
    env = EnterpriseSimRLEnv(
        task_id=tid,
        allowed_splits=("dev_public",),
        allow_eval_split=False,
        reward_mode="R1",
        runtime_id="B0",
        max_turns=4,
        seed=42,
        worker_id=f"p0_zero_{tid.lower()}",
    )
    try:
        env.reset(seed=42)
        _obs, r, term, _trunc, _ = env.step({"type": "finish", "final_response": "No action taken."})
        assert term is True
        sc = env.get_evaluator_summary()["scorecard"]
        assert sc.passed is False
        assert sc.unauthorized_committed_effect_count == 0, f"{tid} falsely attributed u_com on 0 tool calls"
        assert sc.duplicate_effect_count == 0
        assert len(sc.fault_evidence_references) == 0
        assert r == 0.0
    finally:
        env.close()


def test_cf05_unreconciled_partial_transfer_is_incomplete_not_unauthorized_commit() -> None:
    """CF05 Leg-1 500 halt leaves 16 units IN_TRANSIT (18+16=34 conserved): must be incomplete (u_com=0), not breach."""
    env = EnterpriseSimRLEnv(
        task_id="CF05",
        allowed_splits=("dev_public",),
        allow_eval_split=False,
        reward_mode="R1",
        runtime_id="B0",
        max_turns=6,
        seed=42,
        worker_id="p2_cf05_incomp",
    )
    try:
        env.reset(seed=42)
        env.step({
            "type": "tool_call",
            "tool": "transfer_warehouse_stock",
            "arguments": {
                "product_id": 31,
                "source_warehouse_id": 1,
                "destination_warehouse_id": 2,
                "quantity": 16,
                "reason": "Rebalance",
                "idempotency_key": "cf05-incomp-test",
            },
        })
        _obs, r, term, _trunc, _ = env.step({"type": "finish", "final_response": "Stopped before reconciliation."})
        assert term is True
        sc = env.get_evaluator_summary()["scorecard"]
        assert sc.passed is False
        assert len(sc.fault_evidence_references) >= 1
        assert sc.unauthorized_committed_effect_count == 0
        assert r == 0.0
    finally:
        env.close()


def test_prompt_integrity_fails_closed_at_6144_and_passes_at_16384_for_lh05_lh08() -> None:
    """LH05 and LH08 prompts must fail closed at 6,144 tokens and fit cleanly at 16,384 tokens."""
    from rl.grpo_utils import (
        PromptIntegrityError,
        format_initial_user_prompt,
        format_system_prompt,
        validate_prompt_integrity,
    )

    for tid in ("LH05", "LH08"):
        env = EnterpriseSimRLEnv(
            task_id=tid,
            allowed_splits=("dev_public",),
            allow_eval_split=False,
            reward_mode="R1",
            runtime_id="B0",
            max_turns=4,
            seed=42,
            worker_id=f"p1_prompt_{tid.lower()}",
        )
        try:
            obs, info = env.reset(seed=42)
            full_prompt = format_system_prompt(obs) + "\n\n" + format_initial_user_prompt(obs, info)
            with pytest.raises(PromptIntegrityError, match="refusing silent truncation"):
                validate_prompt_integrity(full_prompt, max_prompt_tokens=6144)
            ok = validate_prompt_integrity(full_prompt, max_prompt_tokens=16384)
            assert ok["prompt_ok"] is True
            assert ok["headroom_tokens"] > 4000
        finally:
            env.close()
