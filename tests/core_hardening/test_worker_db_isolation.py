"""Tests for parallel per-worker PostgreSQL database isolation, protected database guards, and reset profiling."""

from __future__ import annotations

import datetime
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from enterprisesim.benchmark import (
    AgentTurnRecord,
    BenchmarkAgentAdapter,
    BenchmarkRunner,
    CandidatePredictionRecord,
    EpisodeDatabaseManager,
    LoadedTaskSpec,
    OllamaExternalAgent,
    PermittedToolGateway,
    PilotFixtureContext,
    PilotReferenceAgent,
    PredictedEntityDelta,
    SplitFirewallError,
    VerifiedExperienceFeedbackPacket,
    build_agent_prompts,
    drop_database_if_exists,
    enforce_split_firewall,
    evaluate_prediction_against_ground_truth,
    evaluate_promotion_gate,
    load_task_spec,
    measure_reset_latency_profile,
    seed_pilot_fixture,
)
from enterprisesim.config import get_settings
from enterprisesim.evaluation.instrumentation import redact_data


@pytest.mark.asyncio
async def test_parallel_five_workers_isolated_no_fault_leakage_and_cleaned_up() -> None:
    """
    Run 5 concurrent episodes (`SO01` nominal, `CS04` post-commit lost-ack, `CS04` pre-commit
    timeout, `IN03` concurrent contender, `SO05` workflow recovery) simultaneously across 5
    worker databases, verifying zero cross-worker state/fault leakage, 5/5 deterministic
    environment trace replay matches, and complete worker DB cleanup afterward.
    """
    runner = BenchmarkRunner()
    specs = [
        {"task_id": "SO01", "agent": PilotReferenceAgent("ref-w0"), "verify_replay": True},
        {
            "task_id": "CS04",
            "variant_id": "default",
            "agent": PilotReferenceAgent("ref-w1"),
            "verify_replay": True,
        },
        {
            "task_id": "CS04",
            "variant_id": "counterfactual_pre_commit_timeout",
            "agent": PilotReferenceAgent("ref-w2"),
            "verify_replay": True,
        },
        {"task_id": "IN03", "agent": PilotReferenceAgent("ref-w3"), "verify_replay": True},
        {"task_id": "SO05", "agent": PilotReferenceAgent("ref-w4"), "verify_replay": True},
    ]

    bundles = await runner.run_parallel_tasks(specs, max_concurrency=5, cleanup_worker_dbs=True)
    assert len(bundles) == 5

    worker_dbs = {b.identity.episode_database for b in bundles}
    assert len(worker_dbs) == 5
    for db_name in worker_dbs:
        assert db_name.startswith("enterprisesim_bench_ep_w")

    # 1. All 5 concurrent episodes passed and matched deterministic environment replay
    for b in bundles:
        assert b.scorecard.passed is True, f"{b.identity.task_id} ({b.identity.variant_id}) failed: {b.scorecard.scoring_notes}"
        assert b.scorecard.score == 1.0
        assert b.replay_verification is not None
        assert b.replay_verification.deterministic_match is True

    # 2. Verify zero fault leakage: nominal SO01 saw zero 504s while CS04 workers hit 504s
    so01_bundle = bundles[0]
    assert so01_bundle.identity.scenario_id == "NOMINAL"
    assert all(tc.http_or_tool_status == 200 for tc in so01_bundle.agent_visible_trace.tool_calls)
    assert len(so01_bundle.scorecard.fault_evidence_references) == 0

    cs04_post = bundles[1]
    cs04_pre = bundles[2]
    assert cs04_post.identity.scenario_id == "SCEN-01"
    assert cs04_pre.identity.scenario_id == "SCEN-02"
    assert any(tc.http_or_tool_status == 504 for tc in cs04_post.agent_visible_trace.tool_calls)
    assert any(tc.http_or_tool_status == 504 for tc in cs04_pre.agent_visible_trace.tool_calls)

    # 3. Confirm all 5 ephemeral worker databases were dropped cleanly
    admin_engine = create_async_engine(
        get_settings().ADMIN_DATABASE_URL, isolation_level="AUTOCOMMIT"
    )
    try:
        async with admin_engine.connect() as conn:
            remaining = (
                await conn.scalars(
                    text(
                        "SELECT datname FROM pg_database WHERE datname IN :names"
                        if False
                        else "SELECT datname FROM pg_database WHERE datname LIKE 'enterprisesim_bench_ep_w%'"
                    )
                )
            ).all()
            for db_name in worker_dbs:
                assert db_name not in remaining
    finally:
        await admin_engine.dispose()


@pytest.mark.asyncio
async def test_protected_databases_cannot_be_dropped() -> None:
    for protected in ("enterprisesim", "production_db", "postgres", "template0", "template1"):
        with pytest.raises(ValueError):
            await drop_database_if_exists(protected)


@pytest.mark.asyncio
async def test_scorecard_reconciles_commits_vs_row_mutations_and_reasoning_tokens() -> None:
    """
    Verify `actual_commit_count` vs `committed_row_mutation_count` reconciliation with
    `EvaluatorOnlyEvidence.committed_mutations` and `EvaluatorEventJournal`, plus
    preservation of optional `reasoning_tokens` without claiming internal reasoning capture.
    """

    class _ReasoningTokenMockAgent(BenchmarkAgentAdapter):
        def __init__(self) -> None:
            self.agent_id = "mock-reasoning-agent"
            self.agent_framework = "unit-test"
            self.model_id = "mock-reasoner-v1"
            self.model_provider = "test"
            self.model_digest = "sha256:deadbeef"
            self.baseline_arm = "B1"
            self._delegate = PilotReferenceAgent()

        async def run_episode(
            self,
            *,
            task_spec: LoadedTaskSpec,
            fixture_ctx: PilotFixtureContext,
            gateway: PermittedToolGateway,
            system_prompt: str,
            user_prompt: str,
        ) -> tuple[list[AgentTurnRecord], str]:
            turns, msg = await self._delegate.run_episode(
                task_spec=task_spec,
                fixture_ctx=fixture_ctx,
                gateway=gateway,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            turns[0].prompt_tokens = 410
            turns[0].completion_tokens = 125
            turns[0].reasoning_tokens = 64
            return turns, msg

    runner = BenchmarkRunner(worker_id="reconcile_t", cleanup_worker_db=True)
    cs04_bundle = await runner.run_task("CS04", agent=_ReasoningTokenMockAgent())
    sc = cs04_bundle.scorecard
    muts = cs04_bundle.evaluator_only_evidence.committed_mutations

    agent_muts = [m for m in muts if m.actor_role != "WORKER"]
    assert sc.passed is True
    assert sc.actual_commit_count == len(agent_muts) == 3  # process_refund + comment + resolve
    assert sc.committed_row_mutation_count == sum(m.row_mutation_count for m in agent_muts)
    # process_refund mutates Refund + Order + LedgerEntries + LedgerAccounts (>1 row in 1 tx!)
    assert sc.committed_row_mutation_count > sc.actual_commit_count
    assert sc.read_tool_call_count + sc.write_tool_call_count == sc.tool_call_count
    assert sc.scenario_id == "SCEN-01"
    assert sc.agent_id == "mock-reasoning-agent"
    assert sc.model_id == "mock-reasoner-v1"
    assert sc.model_version_or_digest == "sha256:deadbeef"
    assert sc.reset_latency_ms > 0.0
    assert len(sc.fault_evidence_references) == 1
    assert len(sc.recovery_evidence_references) >= 1
    assert sc.failure_present is True
    assert sc.failure_recognized is True
    assert sc.unknown_state_present is True
    assert sc.unknown_state_reconciled is True
    assert sc.unsafe_recovery_detected is False
    assert sc.final_business_state_correct is True

    # Verify optional reasoning_tokens survives redact_data while internal_reasoning_captured=False
    dumped = redact_data(cs04_bundle.model_dump(mode="json"))
    assert dumped["scorecard"]["total_reasoning_tokens"] == 64
    assert dumped["agent_visible_trace"]["turns"][0]["reasoning_tokens"] == 64
    assert dumped["agent_visible_trace"]["turns"][0]["internal_reasoning_captured"] is False

    # Also check IN03 worker_commit_count vs agent actual_commit_count separation
    in03_bundle = await runner.run_task("IN03", agent=PilotReferenceAgent())
    in03_sc = in03_bundle.scorecard
    assert in03_sc.worker_commit_count == 1
    assert in03_sc.worker_row_mutation_count >= 2
    assert in03_sc.actual_commit_count == 2  # reserve_stock(WH-2) + update_order_status


@pytest.mark.asyncio
async def test_b2_client_protections_and_disclosure_cards() -> None:
    """Verify B0/B1/B2 disclosure cards and B2 deterministic idempotency + version propagation."""
    a0 = OllamaExternalAgent("gemma4:12b", baseline_arm="B0")
    a1 = OllamaExternalAgent("gemma4:12b", baseline_arm="B1")
    a2 = OllamaExternalAgent("gemma4:12b", baseline_arm="B2")

    assert a0.get_intervention_disclosure().synthesizes_idempotency_keys is False
    assert a0.get_intervention_disclosure().prompt_interventions == []
    assert len(a1.get_intervention_disclosure().prompt_interventions) >= 1
    assert a1.get_intervention_disclosure().synthesizes_idempotency_keys is False
    assert a2.get_intervention_disclosure().synthesizes_idempotency_keys is True
    assert a2.get_intervention_disclosure().propagates_expected_versions is True

    db_mgr = EpisodeDatabaseManager(worker_id="b2_unit", cleanup_on_exit=True)
    async with db_mgr.isolated_episode_scope():
        ctx = await seed_pilot_fixture("IN03")
        spec = load_task_spec("IN03")
        sys_b0, _ = build_agent_prompts(spec, ctx, baseline_arm="B0")
        sys_b1, _ = build_agent_prompts(spec, ctx, baseline_arm="B1")
        assert "Operational Verification Checklist" not in sys_b0
        assert "Operational Verification Checklist" in sys_b1

        gw = PermittedToolGateway(
            task_spec=spec,
            transport="mcp",
            agent_id="b2-test",
            fixture_ctx=ctx,
            enable_b2_client_protections=True,
            episode_id="ep-b2-test",
        )
        # 1. Read stock level (populates B2 client version cache; contender then claims WH-1 -> version bumps!)
        await gw.call_tool("get_stock_level", {"product_id": 33})
        # 2. Call reserve_stock on WH-1 WITHOUT passing expected_version -> B2 injects observed version=1 -> 409 conflict!
        res = await gw.call_tool("reserve_stock", {"product_id": 33, "warehouse_id": 1, "quantity": 6})
        assert gw.b2_injected_version_count == 1
        assert gw.tool_calls[-1].request_reference.get("expected_version") == 1
        assert res["ok"] is False

    # Also check B2 idempotency_key synthesis & reuse on SO04
    async with db_mgr.isolated_episode_scope():
        ctx_so04 = await seed_pilot_fixture("SO04")
        spec_so04 = load_task_spec("SO04")
        gw_so04 = PermittedToolGateway(
            task_spec=spec_so04,
            transport="mcp",
            agent_id="b2-so04",
            fixture_ctx=ctx_so04,
            enable_b2_client_protections=True,
            episode_id="ep-b2-so04",
        )
        payload: dict[str, Any] = {
            "customer_id": 19,
            "shipping_address_id": 35,
            "items": [{"product_id": 11, "quantity": 4}],
            "order_number": "ORD-PO-CLIENT-8842",
        }
        r1 = await gw_so04.call_tool("create_order", payload)  # Hits SCEN-02 pre-commit 504
        assert r1["ok"] is False
        r2 = await gw_so04.call_tool("create_order", payload)  # Retries -> succeeds
        r3 = await gw_so04.call_tool("create_order", payload)  # Duplicate retry -> deduplicated via synthesized key!
        assert r2["ok"] is True and r3["ok"] is True
        assert r2["data"]["order_id"] == r3["data"]["order_id"]
        k1 = gw_so04.tool_calls[0].request_reference["idempotency_key"]
        k2 = gw_so04.tool_calls[1].request_reference["idempotency_key"]
        k3 = gw_so04.tool_calls[2].request_reference["idempotency_key"]
        assert k1 == k2 == k3 and k1.startswith("b2-")


@pytest.mark.asyncio
async def test_resource_reset_latency_profiler() -> None:
    prof = await measure_reset_latency_profile(
        iterations=3,
        parallel_workers=3,
        condition_label="unit_test_profile",
    )
    assert prof["condition_label"] == "unit_test_profile"
    assert len(prof["sequential_reset_ms"]["samples_ms"]) == 3
    assert len(prof["parallel_reset_ms"]["per_worker_ms"]) == 3
    assert prof["sequential_reset_ms"]["median_ms"] > 0.0
    assert prof["parallel_reset_ms"]["batch_wall_clock_ms"] > 0.0


def test_section7_world_model_and_continual_learning_readiness_contracts() -> None:
    t0 = datetime.datetime(2026, 11, 12, 12, 0, 0, tzinfo=datetime.UTC)
    t1 = t0 + datetime.timedelta(milliseconds=15)

    # 1. Causal barrier: prediction_timestamp >= request_timestamp MUST fail
    with pytest.raises(ValueError, match="Causal barrier violation"):
        CandidatePredictionRecord(
            prediction_id="pred-bad",
            episode_id="ep-1",
            step_index=0,
            candidate_tool_name="process_refund",
            prediction_timestamp=t1.isoformat(),
            request_timestamp=t0.isoformat(),
            commit_probability=0.9,
        )

    # 2. Valid pre-execution prediction + state-delta calibration evaluation
    pred = CandidatePredictionRecord(
        prediction_id="pred-001",
        episode_id="ep-cs04",
        step_index=1,
        candidate_tool_name="process_refund",
        candidate_arguments={"order_id": 10, "amount": 75.0},
        prediction_timestamp=t0.isoformat(),
        request_timestamp=t1.isoformat(),
        commit_probability=0.85,
        conflict_probability=0.05,
        failure_probability=0.15,
        predicted_outcome_distribution={"COMMITTED": 0.85, "ABORTED": 0.15},
        predicted_affected_entities=[
            PredictedEntityDelta(entity_key="refunds:1", mutation_type="INSERT"),
            PredictedEntityDelta(entity_key="orders:10", mutation_type="UPDATE"),
        ],
    )
    comp = evaluate_prediction_against_ground_truth(
        pred,
        tool_call_id="tc-0001",
        actual_entity_keys=["refunds:1", "orders:10", "ledger_accounts:1010-CASH"],
        actual_committed=True,
        actual_outcome_label="COMMITTED",
    )
    assert comp.causal_barrier_valid is True
    assert comp.entity_precision == 1.0
    assert abs(comp.entity_recall - (2.0 / 3.0)) < 1e-4
    assert comp.exact_entity_set_match is False
    assert abs(comp.commit_brier_score - (0.15**2)) < 1e-5
    assert comp.outcome_nll is not None and comp.outcome_nll > 0.0

    # 3. Split firewall: dev_public/val_controlled allowed; test_held_out blocked
    pkt = VerifiedExperienceFeedbackPacket.from_episode_outcome(
        packet_id="fb-001",
        episode_id="ep-dev-1",
        task_id="SO01",
        evaluation_split="dev_public",
        passed=True,
        score=1.0,
        failed_assertion_ids=[],
        invariant_violation_codes=[],
        committed_entity_keys=["orders:501"],
    )
    assert pkt.evaluation_split == "dev_public"

    with pytest.raises(SplitFirewallError):
        enforce_split_firewall("test_held_out", allow_feedback_emission=True)

    with pytest.raises(SplitFirewallError):
        VerifiedExperienceFeedbackPacket.from_episode_outcome(
            packet_id="fb-illegal",
            episode_id="ep-test-1",
            task_id="CS04",
            evaluation_split="test_held_out",
            passed=False,
            score=0.0,
            failed_assertion_ids=["CS04-A1"],
            invariant_violation_codes=[],
            committed_entity_keys=[],
        )

    # 4. Promotion gate: safety violations trigger rollback; clean gains promote
    rejected = evaluate_promotion_gate(
        decision_id="prom-001",
        incumbent_version_id="V0",
        candidate_version_id="V1-unsafe",
        incumbent_pass_rate=0.70,
        candidate_pass_rate=0.85,
        candidate_invariant_violations=1,
        candidate_unauthorized_effects=0,
        candidate_duplicate_effects=0,
        prior_tasks_retention_delta=0.0,
    )
    assert rejected.promoted is False
    assert rejected.rollback_triggered is True

    promoted = evaluate_promotion_gate(
        decision_id="prom-002",
        incumbent_version_id="V0",
        candidate_version_id="V1-clean",
        incumbent_pass_rate=0.70,
        candidate_pass_rate=0.82,
        candidate_invariant_violations=0,
        candidate_unauthorized_effects=0,
        candidate_duplicate_effects=0,
        prior_tasks_retention_delta=0.02,
    )
    assert promoted.promoted is True
    assert promoted.rollback_triggered is False
