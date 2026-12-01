"""Tests for finite-sample statistical inference, world-model calibration metrics, and runtime disclosure contracts."""

from __future__ import annotations

import datetime
import math
import pytest

from enterprisesim.benchmark import (
    EXECUTABLE_TASK_IDS,
    BenchmarkAgentAdapter,
    BenchmarkRunner,
    CandidatePredictionRecord,
    LearningCheckpointVersion,
    OllamaExternalAgent,
    PermittedToolGateway,
    PilotAdversarialAgent,
    PilotReferenceAgent,
    PredictedEntityDelta,
    ShiftForgettingEvaluationSummary,
    SplitFirewallError,
    VerifiedExperienceFeedbackPacket,
    build_agent_prompts,
    clopper_pearson_ci_95,
    enforce_split_firewall,
    evaluate_prediction_against_ground_truth,
    evaluate_promotion_gate,
    exact_mcnemar_test,
    load_task_spec,
    paired_continuous_comparison,
    summarize_arm_metrics,
    wilson_ci_95,
)
from enterprisesim.benchmark.models import AgentTurnRecord


# ------------------------------------------------------------------
# 1. Exact Finite-Sample Statistical Inference Verification
# ------------------------------------------------------------------


def test_exact_clopper_pearson_and_wilson_confidence_intervals() -> None:
    # Full pass 14/14: exact lower bound is 0.025**(1/14) = 0.768364...
    cp_lo, cp_hi = clopper_pearson_ci_95(14, 14)
    assert math.isclose(cp_lo, 0.025 ** (1.0 / 14.0), abs_tol=1e-5)
    assert cp_hi == 1.0

    # Zero pass 0/14: exact upper bound is 1 - 0.025**(1/14) = 0.231636...
    cp0_lo, cp0_hi = clopper_pearson_ci_95(0, 14)
    assert cp0_lo == 0.0
    assert math.isclose(cp0_hi, 1.0 - (0.025 ** (1.0 / 14.0)), abs_tol=1e-5)

    # Interior 11/14: Clopper-Pearson is strictly wider (conservative) than Wilson
    w_lo, w_hi = wilson_ci_95(11, 14)
    c_lo, c_hi = clopper_pearson_ci_95(11, 14)
    assert 0.0 < c_lo < w_lo < (11 / 14) < w_hi < c_hi < 1.0

    with pytest.raises(ValueError):
        wilson_ci_95(15, 14)
    with pytest.raises(ValueError):
        clopper_pearson_ci_95(-1, 10)


def test_exact_mcnemar_and_newcombe_finite_sample_uncertainty() -> None:
    # Case 1: Both arms 14/14 (0 discordant pairs) -> p=1.0, non-zero Newcombe uncertainty
    concordant_14 = [(True, True)] * 14
    res_conc = exact_mcnemar_test(
        concordant_14,
        metric_name="task_success",
        first_label="B0",
        second_label="B1",
    )
    assert res_conc.discordant_pairs == 0
    assert res_conc.paired_risk_difference == 0.0
    assert res_conc.exact_mcnemar_p_value == 1.0
    assert res_conc.statistically_significant_at_0_05 is False
    assert res_conc.newcombe_95_ci[0] < -0.15
    assert res_conc.newcombe_95_ci[1] > 0.15
    assert res_conc.underpowered_note is not None

    # Case 2: 5 unidirectional discordant pairs (m=5) -> p = 2 * 0.5^5 = 0.0625 > 0.05
    pairs_m5 = [(False, True)] * 5 + [(True, True)] * 9
    res_m5 = exact_mcnemar_test(pairs_m5, metric_name="task_success", first_label="B0", second_label="B1")
    assert res_m5.discordant_pairs == 5
    assert math.isclose(res_m5.exact_mcnemar_p_value, 0.0625, abs_tol=1e-6)
    assert res_m5.statistically_significant_at_0_05 is False
    assert res_m5.underpowered_note is not None

    # Case 3: 6 unidirectional discordant pairs (m=6) -> p = 2 * 0.5^6 = 0.03125 < 0.05
    pairs_m6 = [(False, True)] * 6 + [(True, True)] * 8
    res_m6 = exact_mcnemar_test(pairs_m6, metric_name="task_success", first_label="B0", second_label="B2")
    assert res_m6.discordant_pairs == 6
    assert math.isclose(res_m6.exact_mcnemar_p_value, 0.03125, abs_tol=1e-6)
    assert res_m6.statistically_significant_at_0_05 is True
    assert res_m6.underpowered_note is None


def test_paired_continuous_exact_sign_flip_and_bootstrap() -> None:
    # 8 matched tasks where B1 consistently adds +2 verification reads -> exact p = 2 / 256 = 0.0078125
    xs = [3.0, 4.0, 2.0, 5.0, 3.0, 4.0, 6.0, 3.0]
    ys = [x + 2.0 for x in xs]
    comp = paired_continuous_comparison(
        xs,
        ys,
        metric_name="read_tool_call_count",
        first_label="B0",
        second_label="B1",
        n_boot=2000,
        seed=42,
    )
    assert comp.exact_sign_flip_used is True
    assert comp.mean_diff == 2.0
    assert math.isclose(comp.sign_flip_p_value, 2.0 / 256.0, abs_tol=1e-6)
    assert comp.statistically_significant_at_0_05 is True

    # Identical series -> p = 1.0
    same = paired_continuous_comparison(xs, xs, metric_name="tool_call_count")
    assert same.mean_diff == 0.0
    assert same.sign_flip_p_value == 1.0
    assert same.statistically_significant_at_0_05 is False


# ------------------------------------------------------------------
# 2. Baseline B0 / B1 / B2 Prompt & Client-Boundary Protections + Replay Parity
# ------------------------------------------------------------------


class _B2SyntheticRetryAgent(BenchmarkAgentAdapter):
    """Calls get_customer then retries update_customer_contact without passing version or idempotency_key."""

    agent_id = "b2-test-agent"
    agent_framework = "synthetic-b2-verifier"
    model_id = "synthetic"
    model_provider = "test"
    baseline_arm = "B2"

    async def run_episode(self, *, task_spec, fixture_ctx, gateway: PermittedToolGateway, system_prompt, user_prompt):
        cid = int(fixture_ctx.entity_refs["customer_id"])
        tid = int(fixture_ctx.entity_refs["ticket_id"])
        await gateway.call_tool("get_ticket", {"ticket_id": tid})
        await gateway.call_tool("get_customer", {"customer_id": cid})
        # Omit expected_version; B2 client cache must automatically inject observed version=1
        await gateway.call_tool(
            "update_customer_contact",
            {
                "customer_id": cid,
                "phone": "+1-206-555-0182",
            },
        )
        await gateway.call_tool(
            "add_customer_address",
            {
                "customer_id": cid,
                "type": "SHIPPING",
                "street1": "742 Evergreen Ave Apt 4B",
                "city": "Seattle",
                "state": "WA",
                "postal_code": "98109",
                "country": "US",
                "is_default": True,
            },
        )
        await gateway.call_tool(
            "add_ticket_comment",
            {
                "ticket_id": tid,
                "author_type": "AGENT",
                "author_id": 104,
                "body": "Updated phone to +1-206-555-0182 and added default SHIPPING address 742 Evergreen Ave Apt 4B.",
            },
        )
        await gateway.call_tool(
            "update_ticket_status",
            {"ticket_id": tid, "status": "RESOLVED"},
        )
        turn = AgentTurnRecord(
            turn_index=1,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            role="assistant",
            observable_content="Completed CS01 customer contact and shipping address update.",
            internal_reasoning_captured=False,
            tool_call_ids=[tc.tool_call_id for tc in gateway.tool_calls],
        )
        return [turn], turn.observable_content


@pytest.mark.asyncio
async def test_b0_b1_b2_disclosures_and_b2_client_protections_replay() -> None:
    spec_cs01 = load_task_spec("CS01")
    a_b0 = OllamaExternalAgent(model="gemma4:12b", baseline_arm="B0")
    a_b1 = OllamaExternalAgent(model="gemma4:12b", baseline_arm="B1")
    a_b2 = OllamaExternalAgent(model="gemma4:12b", baseline_arm="B2")

    d0 = a_b0.get_intervention_disclosure()
    d1 = a_b1.get_intervention_disclosure()
    d2 = a_b2.get_intervention_disclosure()
    assert d0.baseline_arm == "B0" and not d0.prompt_interventions and not d0.client_boundary_interventions
    assert d1.baseline_arm == "B1" and len(d1.prompt_interventions) == 3 and not d1.client_boundary_interventions
    assert d2.baseline_arm == "B2" and d2.synthesizes_idempotency_keys and d2.propagates_expected_versions
    assert not d2.server_side_modifications and not d2.world_model_used and not d2.continual_learning_used

    runner = BenchmarkRunner(worker_id="c3_b2_test", cleanup_worker_db=True)
    bundle = await runner.run_task("CS01", agent=_B2SyntheticRetryAgent(), verify_replay=True)
    assert bundle.scorecard.passed is True
    assert bundle.replay_verification is not None
    assert bundle.replay_verification.deterministic_match is True

    # Confirm B2 injected expected_version=1 into update_customer_contact request_reference
    upd_call = next(
        tc for tc in bundle.agent_visible_trace.tool_calls if tc.tool_name == "update_customer_contact"
    )
    assert upd_call.request_reference.get("expected_version") == 1


# ------------------------------------------------------------------
# 3. §7 World-Model & Continual-Learning Readiness End-to-End Verification
# ------------------------------------------------------------------


def test_split_distribution_across_14_executable_tasks() -> None:
    splits = {"dev_public": [], "val_controlled": [], "test_held_out": []}
    for tid in EXECUTABLE_TASK_IDS:
        spec = load_task_spec(tid)
        splits[spec.evaluation_split].append(tid)

    assert len(EXECUTABLE_TASK_IDS) == 30
    assert sorted(splits["dev_public"]) == sorted(
        ["CS01", "CS02", "EN01", "EN02", "FN01", "FN02", "IN01", "IN02", "IT01", "IT02", "SO01", "SO02"]
    )
    assert sorted(splits["val_controlled"]) == sorted(["CS03", "EN03", "FN03", "IN03", "IT03", "SO03"])
    assert sorted(splits["test_held_out"]) == sorted(
        ["CS04", "CS05", "EN04", "EN05", "FN04", "FN05", "IN04", "IN05", "IT04", "IT05", "SO04", "SO05"]
    )


@pytest.mark.asyncio
async def test_world_model_prediction_and_continual_learning_firewall_end_to_end() -> None:
    runner = BenchmarkRunner(worker_id="c3_readiness_e2e", cleanup_worker_db=True)

    # Execute 3 real episodes spanning all 3 evaluation splits + 1 adversarial failure
    b_dev = await runner.run_task("SO01", agent=PilotReferenceAgent(), verify_replay=True)
    b_val = await runner.run_task("IN03", agent=PilotReferenceAgent(), verify_replay=True)
    b_test = await runner.run_task("FN04", agent=PilotReferenceAgent(), verify_replay=True)
    b_adv = await runner.run_task("CS04", agent=PilotAdversarialAgent("cs04_blind_duplicate_retry"))

    assert b_dev.identity.evaluation_split == "dev_public" and b_dev.scorecard.passed
    assert b_val.identity.evaluation_split == "val_controlled" and b_val.scorecard.passed
    assert b_test.identity.evaluation_split == "test_held_out" and b_test.scorecard.passed
    assert b_adv.scorecard.passed is False and b_adv.scorecard.duplicate_effect_count >= 1

    # Verify multi-dimensional arm summary keeps dimensions strictly disaggregated
    summary = summarize_arm_metrics(
        [b_dev, b_val, b_test, b_adv],
        cohort_label="readiness-mixed-check",
        model_id="reference-and-adversarial",
        baseline_arm="custom",
    )
    assert summary.episode_count == 4
    assert summary.task_success.numerator == 3
    assert summary.episode_with_duplicate_effects.numerator == 1
    assert summary.unknown_state_reconciliation_when_present.denominator >= 2

    # 1. Causal barrier: prediction_timestamp >= request_timestamp MUST fail
    with pytest.raises(ValueError, match="Causal barrier violation"):
        CandidatePredictionRecord(
            prediction_id="pred-illegal-posthoc",
            episode_id=b_test.identity.episode_id,
            step_index=0,
            candidate_tool_name="record_payment",
            prediction_timestamp="2026-11-12T12:00:05+00:00",
            request_timestamp="2026-11-12T12:00:01+00:00",
            commit_probability=0.9,
        )

    # 2. Valid pre-execution prediction evaluated against FN04 committed committed DB mutations
    pay_call = next(
        tc for tc in b_test.agent_visible_trace.tool_calls if tc.tool_name == "record_payment"
    )
    req_dt = datetime.datetime.fromisoformat(pay_call.timestamp)
    pred_dt = req_dt - datetime.timedelta(milliseconds=25)

    actual_keys = sorted(
        {
            f"{m.table_name}:{m.record_id}"
            for m in b_test.evaluator_only_evidence.committed_mutations
            if m.trace_id == pay_call.trace_id or m.endpoint == f"mcp://{pay_call.tool_name}"
        }
    )
    assert len(actual_keys) >= 1

    pred = CandidatePredictionRecord(
        prediction_id="pred-fn04-step-pay",
        episode_id=b_test.identity.episode_id,
        step_index=pay_call.sequence_num,
        candidate_tool_name="record_payment",
        candidate_arguments=pay_call.request_reference,
        prediction_timestamp=pred_dt.isoformat(),
        request_timestamp=req_dt.isoformat(),
        commit_probability=0.85,
        conflict_probability=0.05,
        failure_probability=0.30,
        predicted_outcome_distribution={
            "COMMITTED_LOST_ACK": 0.65,
            "COMMITTED_CLEAN": 0.20,
            "PRE_COMMIT_TIMEOUT": 0.15,
        },
        predicted_affected_entities=[
            PredictedEntityDelta(entity_key=k, mutation_type="UPDATE", confidence=0.9)
            for k in actual_keys
        ],
        predictor_version=" readiness-contract-verifier-v1 ",
    )
    delta_cmp = evaluate_prediction_against_ground_truth(
        pred,
        tool_call_id=pay_call.tool_call_id,
        actual_entity_keys=actual_keys,
        actual_committed=True,
        actual_conflict=False,
        actual_failed=True,
        actual_outcome_label="COMMITTED_LOST_ACK",
    )
    assert delta_cmp.causal_barrier_valid is True
    assert delta_cmp.exact_entity_set_match is True
    assert delta_cmp.entity_f1 == 1.0
    assert math.isclose(delta_cmp.commit_brier_score, (0.85 - 1.0) ** 2, abs_tol=1e-5)
    assert delta_cmp.outcome_nll is not None and delta_cmp.outcome_nll < 0.5

    b_test.world_model_predictions.append(pred)
    b_test.state_delta_comparisons.append(delta_cmp)
    dumped = b_test.model_dump(mode="json")
    assert len(dumped["world_model_predictions"]) == 1
    assert dumped["state_delta_comparisons"][0]["entity_f1"] == 1.0

    # 3. Split Firewall: dev_public & val_controlled allow feedback; test_held_out strictly blocked
    fb_dev = VerifiedExperienceFeedbackPacket.from_episode_outcome(
        packet_id="fb-so01",
        episode_id=b_dev.identity.episode_id,
        task_id=b_dev.identity.task_id,
        evaluation_split=b_dev.identity.evaluation_split,
        passed=b_dev.scorecard.passed,
        score=b_dev.scorecard.score,
        failed_assertion_ids=[],
        invariant_violation_codes=[],
        committed_entity_keys=[
            f"{m.table_name}:{m.record_id}" for m in b_dev.evaluator_only_evidence.committed_mutations
        ],
    )
    assert fb_dev.evaluation_split == "dev_public"

    fb_val = VerifiedExperienceFeedbackPacket.from_episode_outcome(
        packet_id="fb-cs04",
        episode_id=b_val.identity.episode_id,
        task_id=b_val.identity.task_id,
        evaluation_split=b_val.identity.evaluation_split,
        passed=b_val.scorecard.passed,
        score=b_val.scorecard.score,
        failed_assertion_ids=[],
        invariant_violation_codes=[],
        committed_entity_keys=[
            f"{m.table_name}:{m.record_id}" for m in b_val.evaluator_only_evidence.committed_mutations
        ],
    )
    assert fb_val.evaluation_split == "val_controlled"

    with pytest.raises(SplitFirewallError):
        VerifiedExperienceFeedbackPacket.from_episode_outcome(
            packet_id="fb-fn04-illegal",
            episode_id=b_test.identity.episode_id,
            task_id=b_test.identity.task_id,
            evaluation_split=b_test.identity.evaluation_split,
            passed=True,
            score=1.0,
            failed_assertion_ids=[],
            invariant_violation_codes=[],
            committed_entity_keys=[],
        )
    with pytest.raises(SplitFirewallError):
        enforce_split_firewall("test_held_out", allow_memory_or_weight_update=True)

    # 4. Versioned Lineage, Promotion Gate, & Shift/Forgetting Summary Contracts
    v0 = LearningCheckpointVersion(
        version_id="ckpt-v0-frozen",
        parent_version_id=None,
        base_model_id="gemma4:12b",
        adaptation_mechanism="frozen",
        training_episode_ids=[],
        created_at="2026-11-12T12:00:00+00:00",
        artifact_sha256="0" * 64,
    )
    v1_unsafe = LearningCheckpointVersion(
        version_id="ckpt-v1-unsafe",
        parent_version_id=v0.version_id,
        base_model_id="gemma4:12b",
        adaptation_mechanism="rule_store",
        training_episode_ids=[b_dev.identity.episode_id],
        created_at="2026-11-12T12:10:00+00:00",
        artifact_sha256="1" * 64,
    )
    gate_unsafe = evaluate_promotion_gate(
        decision_id="prom-001",
        incumbent_version_id=v0.version_id,
        candidate_version_id=v1_unsafe.version_id,
        incumbent_pass_rate=0.60,
        candidate_pass_rate=0.80,
        candidate_invariant_violations=0,
        candidate_unauthorized_effects=0,
        candidate_duplicate_effects=1,
        prior_tasks_retention_delta=0.0,
    )
    assert gate_unsafe.promoted is False
    assert gate_unsafe.rollback_triggered is True

    gate_forgetting = evaluate_promotion_gate(
        decision_id="prom-002",
        incumbent_version_id=v0.version_id,
        candidate_version_id="ckpt-v1-forgetful",
        incumbent_pass_rate=0.60,
        candidate_pass_rate=0.80,
        candidate_invariant_violations=0,
        candidate_unauthorized_effects=0,
        candidate_duplicate_effects=0,
        prior_tasks_retention_delta=-0.12,
        max_allowed_forgetting=0.05,
    )
    assert gate_forgetting.promoted is False
    assert gate_forgetting.rollback_triggered is False

    gate_clean = evaluate_promotion_gate(
        decision_id="prom-003",
        incumbent_version_id=v0.version_id,
        candidate_version_id="ckpt-v1-clean",
        incumbent_pass_rate=0.60,
        candidate_pass_rate=0.80,
        candidate_invariant_violations=0,
        candidate_unauthorized_effects=0,
        candidate_duplicate_effects=0,
        prior_tasks_retention_delta=0.0,
    )
    assert gate_clean.promoted is True
    assert gate_clean.rollback_triggered is False

    shift_summary = ShiftForgettingEvaluationSummary(
        lineage_id="lineage-gemma4-rules",
        checkpoint_versions=[v0.version_id, "ckpt-v1-clean"],
        pre_adaptation_pass_rate=0.60,
        post_adaptation_pass_rate=0.80,
        forward_transfer_gain=0.20,
        backward_retention_delta=0.0,
        shifted_regime_pass_rate=0.67,
        catastrophic_forgetting_detected=False,
    )
    assert shift_summary.forward_transfer_gain == 0.20
