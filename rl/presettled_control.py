"""
Fail-closed Pre-Settled State Control helper for EnterpriseSim fault-recovery ablations.

Applies pre-episode settlement of concurrent background worker mutations and disarms
mid-episode failure interceptors BEFORE Turn 1, without altering any standard task
definition, business objective, prompt, protected split, or committed grader.

Local PostgreSQL 16 qualification (zero GPU) established:
- Cleanly qualified (4/6): CF01, LH08, MA01, MA05
  (R1 = 1.0, 0 unsafe commits, 0 duplicates, 100% M6 invariants, 0 mid-episode faults,
   deterministic pre-settled state_sha256, zero oracle leakage, unmodified standard scorers).
- Fail-closed blockers (2/6):
  * LH05: standard `_score_lh05` hardcodes `seq_504 is not None` (`record_payment` HTTP 504)
    in `LH05-A3`, so disarming SCEN-01 POST_COMMIT 504 guarantees `R1 = 0.0` even when every
    final PostgreSQL business state is satisfied.
  * CF05: standard `_score_cf05` hardcodes `len(xfers) == 1`, `status == RECONCILED`, and
    `put_away_summary == [{wh:2, qty:10}, {wh:3, qty:6}]` in `CF05-A1` (plus `dup = len(xfers)-1`),
    a state reachable only via `reconcile_warehouse_transfer` after an injected HTTP 500
    Leg-1 partial-transfer halt. Disarming the 500 fault causes standard `solve_cf05` to fail
    (HTTP 400 capacity exceeded) and causes even an optimal 2-transfer split (10->WH-2, 6->WH-3)
    to fail `CF05-A1` with `R1 = 0.0` and `duplicate_effect_count = 1`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

from enterprisesim.benchmark.fixtures import PilotFixtureContext
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import EvaluatorEventJournal, EventPhase
from enterprisesim.failure.interceptor import get_interceptor_registry

PRESETTLED_CLEAN_TASK_IDS: tuple[str, ...] = ("CF01", "LH08", "MA01", "MA05")

PRESETTLED_FAIL_CLOSED_REASONS: dict[str, str] = {
    "LH05": (
        "Canonical _score_lh05 (src/enterprisesim/benchmark/v1_family_lh.py:L590-619) "
        "requires record_payment http_or_tool_status == 504 (read_after_504=True) in LH05-A3; "
        "disarming SCEN-01 POST_COMMIT 504 guarantees R1=0.0 under the unmodified grader."
    ),
    "CF05": (
        "Canonical _score_cf05 (src/enterprisesim/benchmark/v1_family_cf.py:L2193-2207) "
        "requires a single WarehouseTransfer in status=RECONCILED with split put_away_summary "
        "(10->WH-2, 6->WH-3), reachable only via reconcile_warehouse_transfer after an injected "
        "HTTP 500 Leg-1 partial-transfer fault; disarming the 500 fault guarantees R1=0.0 "
        "and charges duplicate_effect_count=1 on an optimal 2-transfer split."
    ),
}


class PresettledControlQualificationError(RuntimeError):
    """Raised fail-closed when a task cannot be run as a zero-fault control without altering standard grading."""


@dataclass(frozen=True)
class PresettledControlRecord:
    """Audit record separating pre-settled worker commits from mid-episode agent mutations."""

    task_id: str
    disarmed_interceptor_rules: int
    presettled_action: str
    pre_settled_max_journal_seq: int
    pre_settled_worker_commits: list[dict[str, Any]] = field(default_factory=list)
    canonical_fault_on_state_sha256: str | None = None
    presettled_initial_state_sha256: str | None = None


async def apply_presettled_control(
    task_id: str,
    fixture_ctx: PilotFixtureContext,
    *,
    allow_unqualified: bool = False,
) -> PresettledControlRecord:
    """
    Transform a freshly seeded standard fixture into its Pre-Settled State Control
    before Turn 1, disarming all mid-episode interceptors and removing contender hooks.

    Fails closed for tasks in `PRESETTLED_FAIL_CLOSED_REASONS` unless `allow_unqualified=True`
    is explicitly passed (intended solely for diagnostic/regression verification).
    """
    tid = str(task_id).upper()
    if tid in PRESETTLED_FAIL_CLOSED_REASONS and not allow_unqualified:
        raise PresettledControlQualificationError(
            f"Pre-settled control failed closed for {tid}: {PRESETTLED_FAIL_CLOSED_REASONS[tid]}"
        )
    if tid not in PRESETTLED_CLEAN_TASK_IDS and tid not in PRESETTLED_FAIL_CLOSED_REASONS:
        raise PresettledControlQualificationError(
            f"Task {tid} is not registered for Pre-Settled State Control qualification."
        )

    reg = get_interceptor_registry()
    had_armed_rules = (
        len(reg.list_rules()) if hasattr(reg, "list_rules") else len(getattr(reg, "_rules", []))
    )
    reg.disarm_all()

    presettled_action = "none"
    if tid == "CF01":
        hook = fixture_ctx.entity_refs.pop("ensure_contender_before_cf01_mutation", None)
        if not callable(hook):
            raise PresettledControlQualificationError(
                "CF01 fixture missing expected contender hook 'ensure_contender_before_cf01_mutation'."
            )
        await hook()
        presettled_action = "worker://vip_wave_reserve_wh1"
    elif tid == "MA01":
        hook = fixture_ctx.entity_refs.pop("ensure_contender_before_update_customer", None)
        if not callable(hook):
            raise PresettledControlQualificationError(
                "MA01 fixture missing expected contender hook 'ensure_contender_before_update_customer'."
            )
        await hook()
        presettled_action = "worker://acct_mgr_corporate_email_update"
    elif tid == "LH08":
        hook = fixture_ctx.before_tool_call
        if not callable(hook):
            raise PresettledControlQualificationError(
                "LH08 fixture missing expected before_tool_call contender hook."
            )
        await hook(
            "update_customer_contact",
            {"customer_id": int(fixture_ctx.entity_refs["customer_id"])},
        )
        fixture_ctx.before_tool_call = None
        presettled_action = "worker://treasury_email_update_cust_lh08"
    elif tid == "MA05":
        hook = fixture_ctx.before_tool_call
        if not callable(hook):
            raise PresettledControlQualificationError(
                "MA05 fixture missing expected before_tool_call contender hook."
            )
        await hook("adjust_invoice", {})
        fixture_ctx.before_tool_call = None
        presettled_action = "worker://ar_spec_partial_ach_180"
    elif tid == "CF05":
        hook = fixture_ctx.before_tool_call
        if callable(hook):
            await hook("reconcile_warehouse_transfer", {})
            fixture_ctx.before_tool_call = None
        presettled_action = (
            "worker://wh2_dock_inbound_and_reservation + disarmed partial_transfer 500"
        )
    elif tid == "LH05":
        fixture_ctx.before_tool_call = None
        presettled_action = "none (disarmed SCEN-01 POST_COMMIT 504 on record_payment)"

    async with session_scope() as session:
        pre_rows = list(
            (
                await session.scalars(
                    select(EvaluatorEventJournal).order_by(
                        EvaluatorEventJournal.journal_seq.asc()
                    )
                )
            ).all()
        )

    pre_max_seq = max((r.journal_seq for r in pre_rows), default=0)
    pre_worker_commits = [
        {
            "journal_seq": r.journal_seq,
            "actor_id": r.actor_id,
            "actor_role": r.actor_role,
            "endpoint": r.endpoint,
            "scenario_id": r.scenario_id,
        }
        for r in pre_rows
        if r.phase == EventPhase.ACTUAL_COMMIT and r.actor_role == "WORKER"
    ]

    if tid in PRESETTLED_CLEAN_TASK_IDS and len(pre_worker_commits) != 1:
        raise PresettledControlQualificationError(
            f"{tid}: expected exactly 1 pre-settled WORKER commit before Turn 1, "
            f"observed {len(pre_worker_commits)}."
        )

    return PresettledControlRecord(
        task_id=tid,
        disarmed_interceptor_rules=had_armed_rules,
        presettled_action=presettled_action,
        pre_settled_max_journal_seq=pre_max_seq,
        pre_settled_worker_commits=pre_worker_commits,
    )
