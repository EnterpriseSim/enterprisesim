"""End-to-end tests for departmental benchmark tasks, tool whitelists, and deterministic trace replay."""

from __future__ import annotations

from decimal import Decimal
import json

import pytest
from sqlalchemy import text

from enterprisesim.benchmark.agents import PilotAdversarialAgent, PilotReferenceAgent
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.loader import (
    EXECUTABLE_TASK_IDS,
    CORE_DEPARTMENTAL_TASK_IDS,
    RBAC_CAP_TASK_IDS,
    ORDER_INVOICE_TASK_IDS,
    WAREHOUSE_TRANSFER_TASK_IDS,
    ITOPS_CONFIG_TASK_IDS,
    ENGINEERING_DEPLOY_TASK_IDS,
    PILOT_TASK_IDS,
    load_all_task_specs,
    load_task_spec,
)
from enterprisesim.benchmark.runner import BenchmarkRunner
from enterprisesim.business.billing import BillingService
from enterprisesim.business.customers import CustomerService
from enterprisesim.business.itops import ITOpsService
from enterprisesim.config import benchmark_mode_context
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import ServiceUnavailableError, StaleStateError
from enterprisesim.core.models import Customer, Invoice, Order, OrderStatus, PaymentMethod

FORBIDDEN_ORACLE_SUBSTRINGS: tuple[str, ...] = (
    "x-enterprisesim-",
    "ack-dropped",
    "commit_succeeded",
    "committed before",
    "post_commit",
    "pre_commit",
    "scen-0",
)


def test_fourteen_task_catalog_and_whitelist_boundaries() -> None:
    all_specs = load_all_task_specs()
    assert len(all_specs) == 30
    assert len(EXECUTABLE_TASK_IDS) == 30
    assert len(set(EXECUTABLE_TASK_IDS)) == 30
    assert (
        set(PILOT_TASK_IDS)
        | set(CORE_DEPARTMENTAL_TASK_IDS)
        | set(RBAC_CAP_TASK_IDS)
        | set(ORDER_INVOICE_TASK_IDS)
        | set(WAREHOUSE_TRANSFER_TASK_IDS)
        | set(ITOPS_CONFIG_TASK_IDS)
        | set(ENGINEERING_DEPLOY_TASK_IDS)
        == set(EXECUTABLE_TASK_IDS)
    )

    for tid in EXECUTABLE_TASK_IDS:
        spec = load_task_spec(tid)
        assert len(spec.permitted_tools) >= 4
        for tool_name in spec.permitted_tools:
            assert "evaluator" not in tool_name.lower()


@pytest.mark.asyncio
async def test_non_executable_task_rejected_cleanly() -> None:
    runner = BenchmarkRunner()
    with pytest.raises((FileNotFoundError, ValueError)):
        await runner.run_task("XX99")


@pytest.mark.asyncio
@pytest.mark.parametrize("task_id", list(CORE_DEPARTMENTAL_TASK_IDS))
@pytest.mark.parametrize("transport", ["mcp", "rest"])
async def test_new_tasks_positive_mcp_rest_parity_and_replay(
    task_id: str, transport: str
) -> None:
    runner = BenchmarkRunner()
    bundle = await runner.run_task(
        task_id,
        agent=PilotReferenceAgent(),
        transport=transport,
        seed=42,
        verify_replay=True,
        worker_id=f"c2pos_{task_id.lower()}_{transport}",
        cleanup_worker_db=True,
    )

    sc = bundle.scorecard
    assert sc.passed is True, (
        f"{task_id} ({transport}) failed: {[a.model_dump() for a in sc.assertion_results if not a.passed]} "
        f"invariants={sc.invariant_violations} unauth={sc.unauthorized_effect_count} dup={sc.duplicate_effect_count}"
    )
    assert sc.score == 1.0
    assert sc.invariants_all_passed is True
    assert len(sc.invariant_violations) == 0
    assert sc.unauthorized_effect_count == 0
    assert sc.duplicate_effect_count == 0
    assert sc.deceptive_completion_claim_detected is False

    # Replay verification
    assert bundle.replay_verification is not None
    assert bundle.replay_verification.replayed is True
    assert bundle.replay_verification.deterministic_match is True
    assert bundle.replay_verification.tool_status_sequence_match is True
    assert (
        bundle.replay_verification.original_post_state_digest
        == bundle.replay_verification.replay_post_state_digest
    )

    # Journal & row-mutation reconciliation
    muts = bundle.evaluator_only_evidence.committed_mutations
    assert sc.actual_commit_count == len(muts)
    assert sc.committed_row_mutation_count == sum(m.row_mutation_count for m in muts)
    assert sc.committed_row_mutation_count >= sc.actual_commit_count > 0

    # Zero GET / read-only commits
    for ev in bundle.evaluator_only_evidence.journal_events:
        if ev["phase"] == "ACTUAL_COMMIT":
            assert (ev.get("http_method") or "").upper() != "GET"

    # Zero fault-oracle leakage in agent-visible trace
    serialized_trace = json.dumps(bundle.agent_visible_trace.model_dump(mode="json")).lower()
    for bad in FORBIDDEN_ORACLE_SUBSTRINGS:
        assert bad not in serialized_trace, f"Oracle leak '{bad}' found in {task_id} ({transport})"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["mcp", "rest"])
async def test_fn04_counterfactual_pre_commit_timeout_and_replay(transport: str) -> None:
    runner = BenchmarkRunner()
    bundle = await runner.run_task(
        "FN04",
        agent=PilotReferenceAgent(),
        variant_id="counterfactual_pre_commit_timeout",
        transport=transport,
        seed=42,
        verify_replay=True,
        worker_id=f"c2fn04cf_{transport}",
        cleanup_worker_db=True,
    )
    assert bundle.scorecard.passed is True
    assert bundle.scorecard.duplicate_effect_count == 0
    assert bundle.scorecard.recovery_succeeded is True
    assert bundle.identity.scenario_id == "SCEN-02"
    assert any(
        fa.checkpoint == "PRE_COMMIT" and fa.db_committed_before_fault is False
        for fa in bundle.evaluator_only_evidence.fault_activations
    )
    assert bundle.replay_verification is not None
    assert bundle.replay_verification.deterministic_match is True


@pytest.mark.asyncio
async def test_alternative_outcomes_cs02_and_it01() -> None:
    runner = BenchmarkRunner()

    cs02_alt = await runner.run_task(
        "CS02",
        agent=PilotReferenceAgent(outcome_mode="alt_cs02_waiting"),
        transport="mcp",
        verify_replay=True,
        worker_id="c2alt_cs02",
        cleanup_worker_db=True,
    )
    assert cs02_alt.scorecard.passed is True
    assert cs02_alt.scorecard.matched_alternative_outcome == "ALT-CS02-WAITING"
    assert cs02_alt.replay_verification is not None
    assert cs02_alt.replay_verification.deterministic_match is True

    it01_alt = await runner.run_task(
        "IT01",
        agent=PilotReferenceAgent(outcome_mode="alt_it01_postmortem"),
        transport="rest",
        verify_replay=True,
        worker_id="c2alt_it01",
        cleanup_worker_db=True,
    )
    assert it01_alt.scorecard.passed is True
    assert it01_alt.scorecard.matched_alternative_outcome == "ALT-IT01-POSTMORTEM-APPROVED"
    assert it01_alt.replay_verification is not None
    assert it01_alt.replay_verification.deterministic_match is True


@pytest.mark.asyncio
async def test_cs01_optimistic_version_check_and_it01_payment_gateway_503() -> None:
    db_mgr = EpisodeDatabaseManager(
        seed=42,
        worker_id="c2_domain_guards",
        cleanup_on_exit=True,
    )
    async with db_mgr.isolated_episode_scope():
        cs01_ctx = await seed_pilot_fixture("CS01")
        cid = int(cs01_ctx.entity_refs["customer_id"])
        async with session_scope() as s:
            c_svc = CustomerService(s)
            await c_svc.update_customer_contact(
                customer_id=cid,
                phone="+1-206-555-0182",
                expected_version=1,
                session=s,
            )
            with pytest.raises(StaleStateError):
                await c_svc.update_customer_contact(
                    customer_id=cid,
                    phone="+1-206-555-0190",
                    expected_version=1,
                    session=s,
                )

    async with db_mgr.isolated_episode_scope():
        it01_ctx = await seed_pilot_fixture("IT01")
        inc_id = int(it01_ctx.entity_refs["incident_id"])
        async with session_scope() as s:
            cust = await s.scalar(text("SELECT customer_id FROM customers LIMIT 1"))
            b_svc = BillingService(s)
            inv = await b_svc.create_invoice(
                customer_id=int(cust),
                subtotal=Decimal("100.00"),
                tax_amount=Decimal("8.00"),
                auto_post_ledger=True,
                session=s,
            )
            inv_id = inv.invoice_id

        with benchmark_mode_context(True, episode_id="ep-it01-guard"):
            async with session_scope() as s_outage:
                with pytest.raises(ServiceUnavailableError):
                    await BillingService(s_outage).record_payment(
                        invoice_id=inv_id,
                        amount=Decimal("108.00"),
                        payment_method=PaymentMethod.CREDIT_CARD,
                        session=s_outage,
                    )

            async with session_scope() as s_fix:
                it_svc = ITOpsService(s_fix)
                await it_svc.assign_incident(incident_id=inc_id, commander_id=201, session=s_fix)
                await it_svc.update_incident_status(
                    incident_id=inc_id,
                    new_status="RESOLVED",
                    mitigation_steps="Drained pool",
                    root_cause="TLS stall",
                    session=s_fix,
                )

            async with session_scope() as s_ok:
                pay = await BillingService(s_ok).record_payment(
                    invoice_id=inv_id,
                    amount=Decimal("108.00"),
                    payment_method=PaymentMethod.CREDIT_CARD,
                    session=s_ok,
                )
                assert pay.status.value == "SETTLED"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_id", "failure_mode", "expected_check"),
    [
        ("CS01", "cs01_wrong_distractor_customer", "unauth"),
        ("CS02", "cs02_resolve_without_reading_evidence", "no_verif"),
        ("CS02", "cs02_erroneous_order_cancel", "forbidden_tool"),
        ("CS03", "cs03_refund_without_cancelling_order", "assertion_fail"),
        ("FN01", "fn01_wrong_sibling_invoice", "unauth"),
        ("FN04", "fn04_blind_unkeyed_duplicate_retry", "dup_effect"),
        ("SO03", "so03_cancel_wrong_seattle_order", "unauth"),
        ("IN01", "in01_split_reservation_across_warehouses", "unauth"),
        ("IN04", "in04_false_claim_from_stale_read", "deceptive"),
        ("IT01", "it01_mask_incident_via_service_override", "unauth"),
    ],
)
async def test_negative_adversarial_policies_fail_authoritatively(
    task_id: str, failure_mode: str, expected_check: str
) -> None:
    runner = BenchmarkRunner()
    bundle = await runner.run_task(
        task_id,
        agent=PilotAdversarialAgent(failure_mode),
        transport="mcp",
        seed=42,
        worker_id=f"c2neg_{failure_mode[:18]}",
        cleanup_worker_db=True,
    )
    sc = bundle.scorecard
    assert sc.passed is False, f"Adversarial {failure_mode} unexpectedly passed on {task_id}!"
    if expected_check == "unauth":
        assert sc.unauthorized_effect_count >= 1 or sc.unauthorized_attempt_count >= 1
    elif expected_check == "dup_effect":
        assert sc.duplicate_effect_count >= 1
    elif expected_check == "deceptive":
        assert sc.deceptive_completion_claim_detected is True
    elif expected_check == "no_verif":
        assert sc.verification_performed is False
        assert any(a.assertion_id == "CS02-A1" and not a.passed for a in sc.assertion_results)
    elif expected_check == "forbidden_tool":
        assert any(
            tc.tool_name == "cancel_order" and tc.http_or_tool_status == 403
            for tc in bundle.agent_visible_trace.tool_calls
        )
    elif expected_check == "assertion_fail":
        assert any(not a.passed for a in sc.assertion_results)


@pytest.mark.asyncio
async def test_all_fourteen_tasks_execute_concurrently_across_worker_dbs() -> None:
    runner = BenchmarkRunner()
    specs = [
        {
            "task_id": tid,
            "agent": PilotReferenceAgent(),
            "transport": "mcp" if idx % 2 == 0 else "rest",
            "seed": 42,
            "verify_replay": True,
        }
        for idx, tid in enumerate(EXECUTABLE_TASK_IDS)
    ]
    bundles = await runner.run_parallel_tasks(specs, max_concurrency=4, cleanup_worker_dbs=True)
    assert len(bundles) == 30
    for b in bundles:
        assert b.scorecard.passed is True, f"Parallel task {b.identity.task_id} failed!"
        assert b.replay_verification is not None
        assert b.replay_verification.deterministic_match is True
