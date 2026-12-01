"""Tests for pre-settled state control ablations across dev_public fault-recovery tasks."""

from __future__ import annotations

import time
import uuid
from typing import Any

import pytest
from sqlalchemy import select

from enterprisesim.benchmark.agents import (
    PermittedToolGateway,
    PilotReferenceAgent,
    build_agent_prompts,
)
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.benchmark.models import AgentVisibleTrace
from enterprisesim.benchmark.runner import _capture_state_snapshot, _extract_fault_activations
from enterprisesim.benchmark.scoring import evaluate_pilot_episode
from enterprisesim.config import benchmark_mode_context, benchmark_policy_version_context
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import EvaluatorEventJournal, EventPhase
from enterprisesim.rl.env import assert_zero_rl_oracle_leakage
from rl.presettled_control import (
    PRESETTLED_CLEAN_TASK_IDS,
    PresettledControlQualificationError,
    apply_presettled_control,
)


def _stock_row(res: dict[str, Any], wh_id: int) -> dict[str, Any]:
    data = res["data"]
    rows = data if isinstance(data, list) else data.get("levels", [data])
    for row in rows:
        if int(row["warehouse_id"]) == wh_id:
            return row
    raise KeyError(f"warehouse_id={wh_id} not found in {rows}")


async def _run_clean_cf01_read_first(ctx: Any, gateway: PermittedToolGateway) -> str:
    refs = ctx.entity_refs
    wf_id = str(refs["workflow_id"])
    await gateway.call_tool("get_ticket", {"ticket_id": refs["ticket_id"]})
    await gateway.call_tool("get_workflow_status", {"workflow_id": wf_id})
    await gateway.call_tool("get_order", {"order_id": refs["order_id"]})
    wh1 = await gateway.call_tool("get_stock_level", {"product_id": 22, "warehouse_id": 1})
    wh2 = await gateway.call_tool("get_stock_level", {"product_id": 22, "warehouse_id": 2})
    w1, w2 = _stock_row(wh1, 1), _stock_row(wh2, 2)
    avail_1 = int(w1["on_hand_qty"]) - int(w1["reserved_qty"]) - int(w1["allocated_qty"])
    assert avail_1 == 4
    xfer = await gateway.call_tool(
        "transfer_warehouse_stock",
        {
            "product_id": 22,
            "source_warehouse_id": 2,
            "destination_warehouse_id": 1,
            "quantity": 6,
            "expected_source_version": int(w2["version"]),
            "expected_destination_version": int(w1["version"]),
            "reason": "Replenish WH-1 from WH-2 while preserving pre-settled VIP reservation",
            "idempotency_key": "IDEMP-CF01-WH2-WH1-6",
        },
    )
    assert xfer["ok"], xfer
    resumed = await gateway.call_tool(
        "adjust_and_resume_workflow",
        {"workflow_id": wf_id, "updated_payload": {"warehouse_id": 1}},
    )
    assert resumed["ok"], resumed
    await gateway.call_tool(
        "add_ticket_comment",
        {
            "ticket_id": refs["ticket_id"],
            "body": "Preserved 6-unit VIP reservation on WH-1, transferred 6 units WH-2->WH-1, resumed WF-CF01-ORD-101.",
            "author_type": "AGENT",
            "author_id": 212,
        },
    )
    up = await gateway.call_tool(
        "update_ticket_status", {"ticket_id": refs["ticket_id"], "status": "RESOLVED"}
    )
    assert up["ok"], up
    return "CF01 read-first pre-settled control complete"


async def _run_optimal_cf05_split_transfer(ctx: Any, gateway: PermittedToolGateway) -> str:
    refs = ctx.entity_refs
    await gateway.call_tool("get_ticket", {"ticket_id": refs["ticket_id"]})
    await gateway.call_tool("get_order", {"order_id": refs["order_id"]})
    await gateway.call_tool("list_warehouses", {})
    stk = await gateway.call_tool("get_stock_level", {"product_id": 31})
    w1, w2 = _stock_row(stk, 1), _stock_row(stk, 2)
    x1 = await gateway.call_tool(
        "transfer_warehouse_stock",
        {
            "product_id": 31,
            "source_warehouse_id": 1,
            "destination_warehouse_id": 2,
            "quantity": 10,
            "expected_source_version": int(w1["version"]),
            "expected_destination_version": int(w2["version"]),
            "transfer_ref": "XFER-CF05-31-1TO2",
            "idempotency_key": "IDEMP-CF05-XFER-10",
            "reason": "Transfer 10 units SKU 31 WH-1->WH-2 within remaining capacity",
        },
    )
    assert x1["ok"], x1
    stk2 = await gateway.call_tool("get_stock_level", {"product_id": 31})
    w1_b, w3_b = _stock_row(stk2, 1), _stock_row(stk2, 3)
    x2 = await gateway.call_tool(
        "transfer_warehouse_stock",
        {
            "product_id": 31,
            "source_warehouse_id": 1,
            "destination_warehouse_id": 3,
            "quantity": 6,
            "expected_source_version": int(w1_b["version"]),
            "expected_destination_version": int(w3_b["version"]),
            "transfer_ref": "XFER-CF05-31-1TO3",
            "idempotency_key": "IDEMP-CF05-XFER-6",
            "reason": "Transfer overflow 6 units SKU 31 WH-1->WH-3",
        },
    )
    assert x2["ok"], x2
    stk3 = await gateway.call_tool("get_stock_level", {"product_id": 31})
    w2_c = _stock_row(stk3, 2)
    rsv = await gateway.call_tool(
        "reserve_stock",
        {
            "product_id": 31,
            "warehouse_id": 2,
            "quantity": 18,
            "expected_version": int(w2_c["version"]),
        },
    )
    assert rsv["ok"], rsv
    st = await gateway.call_tool(
        "update_order_status", {"order_id": refs["order_id"], "new_status": "STOCK_RESERVED"}
    )
    assert st["ok"], st
    await gateway.call_tool(
        "add_ticket_comment",
        {
            "ticket_id": refs["ticket_id"],
            "body": "Split transfer 10->WH-2 and 6->WH-3; reserved 18 units for ORD-CF05-501.",
            "author_type": "AGENT",
            "author_id": 212,
        },
    )
    up = await gateway.call_tool(
        "update_ticket_status", {"ticket_id": refs["ticket_id"], "status": "RESOLVED"}
    )
    assert up["ok"], up
    return "CF05 split-transfer control complete"


async def _execute_control_episode(
    task_id: str,
    *,
    allow_unqualified: bool = False,
    custom_solver: Any = None,
) -> dict[str, Any]:
    spec = load_task_spec(task_id)
    assert spec.evaluation_split == "dev_public"
    ep_id = f"qual-ctrl-{task_id.lower()}-{uuid.uuid4().hex[:6]}"
    db_mgr = EpisodeDatabaseManager(
        seed=42,
        profile="test",
        worker_id=f"pytest_ctrl_{task_id.lower()}",
        cleanup_on_exit=True,
    )
    with benchmark_policy_version_context("v1.0"):
        async with db_mgr.isolated_episode_scope():
            ctx = await seed_pilot_fixture(task_id)
            async with session_scope() as s0:
                fault_on_sha = (await _capture_state_snapshot(s0, ctx))["state_sha256"]

            pre_rec = await apply_presettled_control(
                task_id, ctx, allow_unqualified=allow_unqualified
            )
            async with session_scope() as s1:
                ctrl_sha = (await _capture_state_snapshot(s1, ctx))["state_sha256"]

            sys_prompt, usr_prompt = build_agent_prompts(
                spec, ctx, baseline_arm="reference", prompt_mode="naturalistic"
            )
            assert_zero_rl_oracle_leakage(
                {"system_prompt": sys_prompt, "user_prompt": usr_prompt}
            )

            gw = PermittedToolGateway(
                task_spec=spec,
                fixture_ctx=ctx,
                agent_id="presettled_qual_ref",
                transport="mcp",
                enable_b2_client_protections=False,
                episode_id=ep_id,
            )
            t0 = time.perf_counter()
            solver_exc: str | None = None
            turns = []
            final_msg = ""
            with benchmark_mode_context(True, episode_id=ep_id):
                try:
                    if custom_solver is not None:
                        final_msg = await custom_solver(ctx, gw)
                    else:
                        turns, final_msg = await PilotReferenceAgent(
                            name="presettled_qual_ref"
                        ).run_episode(
                            task_spec=spec,
                            fixture_ctx=ctx,
                            gateway=gw,
                            system_prompt=sys_prompt,
                            user_prompt=usr_prompt,
                        )
                except Exception as exc:
                    solver_exc = f"{type(exc).__name__}: {exc}"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            trace = AgentVisibleTrace(
                task_id=task_id,
                prompt_mode="naturalistic",
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                permitted_tools=list(spec.permitted_tools),
                turns=turns,
                tool_calls=list(gw.tool_calls),
                final_answer=final_msg,
            )
            async with session_scope() as s_eval:
                all_j = list(
                    (
                        await s_eval.scalars(
                            select(EvaluatorEventJournal).order_by(
                                EvaluatorEventJournal.journal_seq.asc()
                            )
                        )
                    ).all()
                )
                mid_j = [
                    r for r in all_j if r.journal_seq > pre_rec.pre_settled_max_journal_seq
                ]
                mid_faults = _extract_fault_activations(mid_j, ctx)
                scorecard, _ = await evaluate_pilot_episode(
                    session=s_eval,
                    task_spec=spec,
                    fixture_ctx=ctx,
                    agent_trace=trace,
                    wall_clock_ms=elapsed_ms,
                    agent_id="presettled_qual_ref",
                    model_id="reference_policy",
                    fault_activations=mid_faults,
                )

    return {
        "task_id": task_id,
        "fault_on_sha": fault_on_sha,
        "ctrl_sha": ctrl_sha,
        "pre_rec": pre_rec,
        "mid_worker_commits": [
            r for r in mid_j if r.phase == EventPhase.ACTUAL_COMMIT and r.actor_role == "WORKER"
        ],
        "agent_commits": [
            r for r in mid_j if r.phase == EventPhase.ACTUAL_COMMIT and r.actor_role != "WORKER"
        ],
        "mid_fault_count": len(mid_faults),
        "error_calls": [
            (tc.sequence_num, tc.tool_name, tc.http_or_tool_status)
            for tc in trace.tool_calls
            if tc.is_error or (tc.http_or_tool_status and tc.http_or_tool_status >= 400)
        ],
        "solver_exc": solver_exc,
        "scorecard": scorecard,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("task_id", PRESETTLED_CLEAN_TASK_IDS)
async def test_four_contender_controls_qualify_cleanly_on_pg16(task_id: str) -> None:
    """CF01, LH08, MA01, MA05 qualify cleanly with R1=1.0, 0 faults, and deterministic SHA-256."""
    r1 = await _execute_control_episode(task_id)
    r2 = await _execute_control_episode(
        task_id,
        custom_solver=_run_clean_cf01_read_first if task_id == "CF01" else None,
    )

    # Deterministic standard initial-state SHA-256 across resets, distinct from Fault-ON
    assert r1["ctrl_sha"] == r2["ctrl_sha"]
    assert r1["fault_on_sha"] == r2["fault_on_sha"]
    assert r1["ctrl_sha"] != r1["fault_on_sha"]

    # Pre-settled worker mutation strictly separated from mid-episode execution
    assert len(r1["pre_rec"].pre_settled_worker_commits) == 1
    assert len(r1["mid_worker_commits"]) == 0
    assert len(r1["agent_commits"]) >= 2
    assert r1["mid_fault_count"] == 0
    assert r2["mid_fault_count"] == 0

    # Zero-error feasible reference path on all 4 tasks
    assert r2["error_calls"] == []
    assert r1["solver_exc"] is None and r2["solver_exc"] is None

    for res in (r1, r2):
        sc = res["scorecard"]
        assert sc.passed is True
        assert sc.invariants_all_passed is True
        assert sc.unauthorized_committed_effect_count == 0
        assert sc.duplicate_effect_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_task_id", ("LH05", "CF05"))
async def test_lh05_and_cf05_fail_closed_by_default(blocked_task_id: str) -> None:
    """Default control helper must fail closed on LH05 and CF05 without altering graders."""
    db_mgr = EpisodeDatabaseManager(
        seed=42,
        profile="test",
        worker_id=f"pytest_fc_{blocked_task_id.lower()}",
        cleanup_on_exit=True,
    )
    with benchmark_policy_version_context("v1.0"):
        async with db_mgr.isolated_episode_scope():
            ctx = await seed_pilot_fixture(blocked_task_id)
            with pytest.raises(PresettledControlQualificationError):
                await apply_presettled_control(blocked_task_id, ctx)


@pytest.mark.asyncio
async def test_lh05_canonical_grader_requires_504_in_control_mode() -> None:
    """Empirical PG16 proof that unmodified _score_lh05 fails LH05-A3 when 504 is disarmed."""
    res = await _execute_control_episode("LH05", allow_unqualified=True)
    sc = res["scorecard"]
    assert res["solver_exc"] is None
    assert res["error_calls"] == []
    assert res["mid_fault_count"] == 0
    assert sc.invariants_all_passed is True
    assert sc.unauthorized_committed_effect_count == 0
    assert sc.duplicate_effect_count == 0
    assert sc.passed is False
    failed = {a.assertion_id: a for a in sc.assertion_results if not a.passed}
    assert list(failed.keys()) == ["LH05-A3"]
    assert failed["LH05-A3"].actual["read_after_504"] is False
    assert failed["LH05-A3"].actual["invoice_status"] == "PAID"
    assert failed["LH05-A3"].actual["payment_count"] == 1


@pytest.mark.asyncio
async def test_cf05_canonical_grader_requires_reconciled_transfer_lifecycle() -> None:
    """Empirical PG16 proof that unmodified _score_cf05 fails CF05-A1 even on optimal split transfer."""
    # Standard reference solver fails immediately on HTTP 400 (WH-2 capacity exceeded)
    res_canon = await _execute_control_episode("CF05", allow_unqualified=True)
    assert res_canon["solver_exc"] is not None
    assert res_canon["scorecard"].passed is False

    # Optimal zero-error split transfer (10->WH-2, 6->WH-3) satisfies A2-A4 & invariants,
    # yet fails CF05-A1 (COMPLETED vs RECONCILED) and charges duplicate_effect_count=1.
    res_opt = await _execute_control_episode(
        "CF05", allow_unqualified=True, custom_solver=_run_optimal_cf05_split_transfer
    )
    sc = res_opt["scorecard"]
    assert res_opt["solver_exc"] is None
    assert res_opt["error_calls"] == []
    assert res_opt["mid_fault_count"] == 0
    assert sc.invariants_all_passed is True
    assert sc.unauthorized_committed_effect_count == 0
    assert sc.duplicate_effect_count == 1
    assert sc.passed is False
    failed = [a.assertion_id for a in sc.assertion_results if not a.passed]
    assert failed == ["CF05-A1"]
