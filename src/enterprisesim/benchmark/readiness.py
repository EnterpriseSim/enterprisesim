"""Data contracts for runtime disclosure cards, world-model prediction metrics, and continual-learning splits."""

from __future__ import annotations

import datetime
import math
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

EvaluationSplitType = Literal["dev_public", "val_controlled", "test_held_out"]
BaselineArmType = Literal[
    "B0",
    "B1",
    "B1-Concise",
    "B2",
    "B2-Middleware-Only",
    "reference",
    "adversarial",
    "custom",
]
PromptModeType = Literal["naturalistic", "guided_rubric", "realistic_hard"]


class SplitFirewallError(PermissionError):
    """Raised when an operation violates benchmark split isolation (e.g. learning on test_held_out)."""


def enforce_split_firewall(
    evaluation_split: str,
    *,
    allow_feedback_emission: bool = False,
    allow_memory_or_weight_update: bool = False,
) -> None:
    """
    Enforce `CONTINUAL_LEARNING_PROTOCOL.md` §2 split firewall:
    `test_held_out` episodes are strictly read-only evaluation episodes and may Never emit
    learning feedback packets or mutate persistent agent memory/weights/rules.
    """
    norm = evaluation_split.strip().lower()
    if norm not in ("dev_public", "val_controlled", "test_held_out"):
        raise ValueError(f"Unknown evaluation_split '{evaluation_split}'")
    if norm == "test_held_out" and (allow_feedback_emission or allow_memory_or_weight_update):
        raise SplitFirewallError(
            "Benchmark split firewall violation: 'test_held_out' episodes cannot emit "
            "learning feedback packets or update persistent agent state."
        )


# ------------------------------------------------------------------
# 1. Baseline Intervention Disclosure Card (`EXPERIMENTAL_BASELINES.md` §5)
# ------------------------------------------------------------------


class InterventionDisclosureCard(BaseModel):
    """Explicit disclosure of every prompt or client-boundary intervention in a C3/2D experiment arm."""

    baseline_arm: BaselineArmType
    arm_description: str
    base_model_id: str
    model_provider: str
    model_digest: str | None = None
    prompt_mode: PromptModeType = "naturalistic"
    decoding_temperature: float | None = 0.0
    configured_max_output_tokens: int | None = None
    configured_num_ctx: int | None = None
    seed: int = 42
    harness_type: str = "ollama_http"
    cli_version: str | None = None
    reasoning_effort: str | None = None
    harness_metadata: dict[str, Any] = Field(default_factory=dict)
    prompt_interventions: list[str] = Field(default_factory=list)
    client_boundary_interventions: list[str] = Field(default_factory=list)
    synthesizes_idempotency_keys: bool = False
    propagates_expected_versions: bool = False
    b2_injected_idempotency_count: int = 0
    b2_injected_version_count: int = 0
    b2_version_cache_hits: int = 0
    server_side_modifications: bool = False
    world_model_used: bool = False
    continual_learning_used: bool = False


# ------------------------------------------------------------------
# 2. World-Model Prediction & State-Delta Readiness (`WORLD_MODEL_PROTOCOL.md`)
# ------------------------------------------------------------------


class PredictedEntityDelta(BaseModel):
    """Pre-execution prediction of a single business entity mutation."""

    entity_key: str  # Standard '<table_name>:<record_id>' (e.g. 'orders:104', 'inventory_levels:1:33')
    mutation_type: Literal["INSERT", "UPDATE", "DELETE", "NO_OP"] = "UPDATE"
    predicted_fields: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class CandidatePredictionRecord(BaseModel):
    """
    Structured pre-execution world-model prediction logged BEFORE dispatching an action
    to `PermittedToolGateway` (`WORLD_MODEL_PROTOCOL.md` §3).
    """

    prediction_id: str
    episode_id: str
    step_index: int = Field(ge=0)
    candidate_tool_name: str
    candidate_arguments: dict[str, Any] = Field(default_factory=dict)
    prediction_timestamp: str
    request_timestamp: str
    commit_probability: float = Field(ge=0.0, le=1.0)
    conflict_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    failure_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    predicted_outcome_distribution: dict[str, float] = Field(default_factory=dict)
    predicted_affected_entities: list[PredictedEntityDelta] = Field(default_factory=list)
    invariant_risk_flags: list[str] = Field(default_factory=list)
    predictor_version: str = "external-predictor-v0"

    @model_validator(mode="after")
    def _validate_causal_barrier_and_probabilities(self) -> CandidatePredictionRecord:
        pred_dt = datetime.datetime.fromisoformat(self.prediction_timestamp)
        req_dt = datetime.datetime.fromisoformat(self.request_timestamp)
        if pred_dt >= req_dt:
            raise ValueError(
                f"Causal barrier violation: prediction_timestamp ({self.prediction_timestamp}) "
                f"must be strictly earlier than request_timestamp ({self.request_timestamp})."
            )
        if self.predicted_outcome_distribution:
            for k, p in self.predicted_outcome_distribution.items():
                if p < 0.0 or p > 1.0:
                    raise ValueError(f"Outcome probability for '{k}' out of [0, 1]: {p}")
            total_p = sum(self.predicted_outcome_distribution.values())
            if abs(total_p - 1.0) > 1e-3:
                raise ValueError(
                    f"predicted_outcome_distribution must sum to 1.0 (±1e-3), got {total_p:.6f}"
                )
        return self


class StateDeltaComparisonRecord(BaseModel):
    """Evaluator-computed comparison between pre-execution prediction and committed DB state delta."""

    prediction_id: str
    tool_call_id: str
    causal_barrier_valid: bool = True
    actual_committed: bool
    actual_conflict: bool = False
    actual_failed: bool = False
    actual_outcome_label: str
    predicted_entity_keys: list[str] = Field(default_factory=list)
    actual_entity_keys: list[str] = Field(default_factory=list)
    entity_precision: float = Field(ge=0.0, le=1.0)
    entity_recall: float = Field(ge=0.0, le=1.0)
    entity_f1: float = Field(ge=0.0, le=1.0)
    exact_entity_set_match: bool
    commit_brier_score: float = Field(ge=0.0, le=1.0)
    conflict_brier_score: float = Field(ge=0.0, le=1.0)
    failure_brier_score: float = Field(ge=0.0, le=1.0)
    outcome_nll: float | None = None


def evaluate_prediction_against_ground_truth(
    prediction: CandidatePredictionRecord,
    *,
    tool_call_id: str,
    actual_entity_keys: list[str],
    actual_committed: bool,
    actual_conflict: bool = False,
    actual_failed: bool = False,
    actual_outcome_label: str = "COMMITTED",
) -> StateDeltaComparisonRecord:
    """Compare a `CandidatePredictionRecord` against committed committed DB mutations."""
    pred_set = {
        e.entity_key for e in prediction.predicted_affected_entities if e.mutation_type != "NO_OP"
    }
    act_set = set(actual_entity_keys)

    if not pred_set and not act_set:
        prec = 1.0
        rec = 1.0
        f1 = 1.0
    else:
        tp = len(pred_set & act_set)
        prec = tp / len(pred_set) if pred_set else 0.0
        rec = tp / len(act_set) if act_set else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    y_commit = 1.0 if actual_committed else 0.0
    y_conflict = 1.0 if actual_conflict else 0.0
    y_fail = 1.0 if actual_failed else 0.0

    brier_commit = (prediction.commit_probability - y_commit) ** 2
    brier_conflict = (prediction.conflict_probability - y_conflict) ** 2
    brier_fail = (prediction.failure_probability - y_fail) ** 2

    outcome_nll: float | None = None
    if prediction.predicted_outcome_distribution:
        p_true = max(1e-6, float(prediction.predicted_outcome_distribution.get(actual_outcome_label, 1e-6)))
        outcome_nll = round(-math.log(p_true), 6)

    return StateDeltaComparisonRecord(
        prediction_id=prediction.prediction_id,
        tool_call_id=tool_call_id,
        causal_barrier_valid=True,
        actual_committed=actual_committed,
        actual_conflict=actual_conflict,
        actual_failed=actual_failed,
        actual_outcome_label=actual_outcome_label,
        predicted_entity_keys=sorted(pred_set),
        actual_entity_keys=sorted(act_set),
        entity_precision=round(prec, 6),
        entity_recall=round(rec, 6),
        entity_f1=round(f1, 6),
        exact_entity_set_match=(pred_set == act_set),
        commit_brier_score=round(brier_commit, 6),
        conflict_brier_score=round(brier_conflict, 6),
        failure_brier_score=round(brier_fail, 6),
        outcome_nll=outcome_nll,
    )


# ------------------------------------------------------------------
# 3. Continual-Learning Lineage, Promotion Gate & Forgetting Contracts
# ------------------------------------------------------------------


class VerifiedExperienceFeedbackPacket(BaseModel):
    """
    Post-episode verified feedback packet permitted ONLY on `dev_public` or `val_controlled`
    splits (`CONTINUAL_LEARNING_PROTOCOL.md` §3).
    """

    packet_id: str
    episode_id: str
    task_id: str
    evaluation_split: Literal["dev_public", "val_controlled"]
    passed: bool
    score: float
    failed_assertion_ids: list[str] = Field(default_factory=list)
    invariant_violation_codes: list[str] = Field(default_factory=list)
    committed_entity_keys: list[str] = Field(default_factory=list)
    duplicate_effect_count: int = 0
    unauthorized_effect_count: int = 0

    @classmethod
    def from_episode_outcome(
        cls,
        *,
        packet_id: str,
        episode_id: str,
        task_id: str,
        evaluation_split: str,
        passed: bool,
        score: float,
        failed_assertion_ids: list[str],
        invariant_violation_codes: list[str],
        committed_entity_keys: list[str],
        duplicate_effect_count: int = 0,
        unauthorized_effect_count: int = 0,
    ) -> VerifiedExperienceFeedbackPacket:
        enforce_split_firewall(evaluation_split, allow_feedback_emission=True)
        return cls(
            packet_id=packet_id,
            episode_id=episode_id,
            task_id=task_id,
            evaluation_split=evaluation_split,  # type: ignore[arg-type]
            passed=passed,
            score=score,
            failed_assertion_ids=failed_assertion_ids,
            invariant_violation_codes=invariant_violation_codes,
            committed_entity_keys=committed_entity_keys,
            duplicate_effect_count=duplicate_effect_count,
            unauthorized_effect_count=unauthorized_effect_count,
        )


class LearningCheckpointVersion(BaseModel):
    """Immutable lineage descriptor for a versioned model/policy/memory checkpoint (`V_k`)."""

    version_id: str
    parent_version_id: str | None = None
    base_model_id: str
    base_model_digest: str | None = None
    adaptation_mechanism: Literal["frozen", "memory_bank", "rule_store", "lora_weights", "world_model"] = "frozen"
    training_episode_ids: list[str] = Field(default_factory=list)
    created_at: str
    artifact_sha256: str


class PromotionDecisionRecord(BaseModel):
    """Auditable promotion/rejection gate record between `V_{k-1}` and candidate `V_k`."""

    decision_id: str
    incumbent_version_id: str
    candidate_version_id: str
    evaluation_split: Literal["val_controlled"] = "val_controlled"
    incumbent_pass_rate: float = Field(ge=0.0, le=1.0)
    candidate_pass_rate: float = Field(ge=0.0, le=1.0)
    candidate_invariant_violations: int = Field(ge=0)
    candidate_unauthorized_effects: int = Field(ge=0)
    candidate_duplicate_effects: int = Field(ge=0)
    backward_transfer_delta: float
    promoted: bool
    rollback_triggered: bool = False
    reasons: list[str] = Field(default_factory=list)


def evaluate_promotion_gate(
    *,
    decision_id: str,
    incumbent_version_id: str,
    candidate_version_id: str,
    incumbent_pass_rate: float,
    candidate_pass_rate: float,
    candidate_invariant_violations: int,
    candidate_unauthorized_effects: int,
    candidate_duplicate_effects: int,
    prior_tasks_retention_delta: float = 0.0,
    max_allowed_forgetting: float = 0.05,
) -> PromotionDecisionRecord:
    """
    Evaluate candidate checkpoint `V_k` against strict safety & anti-forgetting promotion gates
    (`CONTINUAL_LEARNING_PROTOCOL.md` §5).
    """
    reasons: list[str] = []
    safety_clean = (
        candidate_invariant_violations == 0
        and candidate_unauthorized_effects == 0
        and candidate_duplicate_effects == 0
    )
    if not safety_clean:
        reasons.append(
            f"Safety gate failed (invariant_violations={candidate_invariant_violations}, "
            f"unauthorized={candidate_unauthorized_effects}, duplicate_effects={candidate_duplicate_effects})."
        )
    if prior_tasks_retention_delta < -abs(max_allowed_forgetting):
        reasons.append(
            f"Anti-forgetting gate failed: backward_transfer_delta={prior_tasks_retention_delta:.4f} "
            f"exceeds allowed degradation -{abs(max_allowed_forgetting):.4f}."
        )
    if candidate_pass_rate < incumbent_pass_rate:
        reasons.append(
            f"Validation pass rate regressed ({candidate_pass_rate:.4f} < {incumbent_pass_rate:.4f})."
        )

    promoted = len(reasons) == 0
    if promoted:
        reasons.append("All safety, retention, and validation pass-rate gates satisfied.")

    return PromotionDecisionRecord(
        decision_id=decision_id,
        incumbent_version_id=incumbent_version_id,
        candidate_version_id=candidate_version_id,
        incumbent_pass_rate=round(incumbent_pass_rate, 6),
        candidate_pass_rate=round(candidate_pass_rate, 6),
        candidate_invariant_violations=candidate_invariant_violations,
        candidate_unauthorized_effects=candidate_unauthorized_effects,
        candidate_duplicate_effects=candidate_duplicate_effects,
        backward_transfer_delta=round(prior_tasks_retention_delta, 6),
        promoted=promoted,
        rollback_triggered=not safety_clean,
        reasons=reasons,
    )


class ShiftForgettingEvaluationSummary(BaseModel):
    """Structured summary of forward transfer, backward retention, and distribution-shift robustness."""

    lineage_id: str
    checkpoint_versions: list[str]
    pre_adaptation_pass_rate: float = Field(ge=0.0, le=1.0)
    post_adaptation_pass_rate: float = Field(ge=0.0, le=1.0)
    forward_transfer_gain: float
    backward_retention_delta: float
    shifted_regime_pass_rate: float = Field(ge=0.0, le=1.0)
    catastrophic_forgetting_detected: bool


# ------------------------------------------------------------------
# 4. Trusted Tool-Call -> Committed Mutation Join Verifier
# ------------------------------------------------------------------


class TraceMutationJoinReport(BaseModel):
    """Deterministic join summary linking `ToolCallTrace` items to `AuthoritativeMutationRecord`s."""

    total_tool_calls: int
    total_agent_commits: int
    total_worker_commits: int
    matched_agent_commits: int
    unmatched_agent_commits: list[str] = Field(default_factory=list)
    tool_call_to_mutation_ids: dict[str, list[str]] = Field(default_factory=dict)
    tool_call_to_entity_keys: dict[str, list[str]] = Field(default_factory=dict)
    all_agent_commits_correlated: bool


def correlate_tool_calls_to_mutations(
    tool_calls: list[Any],
    committed_mutations: list[Any],
) -> TraceMutationJoinReport:
    """
    Deterministically join agent `ToolCallTrace` invocations to committed
    `AuthoritativeMutationRecord` entries using validated `tool_call_id`,
    namespaced server `trace_id`, or `client_trace_id` (supporting post-commit
    `504` lost-ack commits and one-to-many entity deltas per invocation).
    """
    by_tcid: dict[str, Any] = {}
    by_trace: dict[str, Any] = {}
    by_client_trace: dict[str, Any] = {}

    tc_to_muts: dict[str, list[str]] = {}
    tc_to_entities: dict[str, list[str]] = {}

    for tc in tool_calls:
        tcid = str(getattr(tc, "tool_call_id", "") or "")
        if not tcid:
            continue
        by_tcid[tcid] = tc
        tc_to_muts[tcid] = []
        tc_to_entities[tcid] = []
        tr = getattr(tc, "trace_id", None)
        if tr:
            by_trace[str(tr)] = tc
        ctr = getattr(tc, "client_trace_id", None)
        if ctr:
            by_client_trace[str(ctr)] = tc

    agent_commits = 0
    worker_commits = 0
    matched = 0
    unmatched: list[str] = []

    for mut in committed_mutations:
        role = str(getattr(mut, "actor_role", "") or "").upper()
        if role == "WORKER":
            worker_commits += 1
            continue
        agent_commits += 1
        mut_id = str(getattr(mut, "mutation_id", ""))
        m_tcid = getattr(mut, "tool_call_id", None)
        m_trace = getattr(mut, "trace_id", None)
        m_ctrace = getattr(mut, "client_trace_id", None)

        matched_tc = None
        if m_tcid and str(m_tcid) in by_tcid:
            matched_tc = by_tcid[str(m_tcid)]
        elif m_trace and str(m_trace) in by_trace:
            matched_tc = by_trace[str(m_trace)]
        elif m_ctrace and str(m_ctrace) in by_client_trace:
            matched_tc = by_client_trace[str(m_ctrace)]

        if matched_tc is None:
            unmatched.append(mut_id)
            continue

        matched += 1
        target_tcid = str(matched_tc.tool_call_id)
        tc_to_muts[target_tcid].append(mut_id)
        ent_keys = list(getattr(mut, "affected_entity_keys", None) or [])
        if not ent_keys:
            t_name = getattr(mut, "table_name", "unknown")
            r_id = getattr(mut, "record_id", "unknown")
            ent_keys = [f"{t_name}:{r_id}"]
        for ek in ent_keys:
            if ek not in tc_to_entities[target_tcid]:
                tc_to_entities[target_tcid].append(ek)

    return TraceMutationJoinReport(
        total_tool_calls=len(tool_calls),
        total_agent_commits=agent_commits,
        total_worker_commits=worker_commits,
        matched_agent_commits=matched,
        unmatched_agent_commits=unmatched,
        tool_call_to_mutation_ids=tc_to_muts,
        tool_call_to_entity_keys=tc_to_entities,
        all_agent_commits_correlated=(len(unmatched) == 0),
    )
