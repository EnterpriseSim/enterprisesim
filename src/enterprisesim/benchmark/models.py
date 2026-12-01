"""
Structured Trace, Evidence, and Scorecard Schemas for EnterpriseSim & .

Enforces strict separation between:
- `agent_visible_trace`: Only inputs, tool responses, and errors observable by the agent.
- `evaluator_only_evidence`: Privileged PostgreSQL pre/post snapshots, committed row diffs,
  fault scenario activations, security audit events, and invariant reports.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from enterprisesim.benchmark.readiness import (
    CandidatePredictionRecord,
    InterventionDisclosureCard,
    PromptModeType,
    StateDeltaComparisonRecord,
)


class EpisodeIdentity(BaseModel):
    """Stable attribution identifiers for an executable benchmark episode."""
    run_id: str
    episode_id: str
    worker_id: str | None = None
    task_id: str
    task_version: str
    task_sha256: str
    evaluation_split: str = "dev_public"
    scenario_id: str
    variant_id: str = "default"
    seed: int = 42
    transport: str = "mcp"  # "mcp" | "rest"
    baseline_arm: str = "custom"
    agent_id: str
    agent_framework: str
    model_id: str
    model_provider: str = "deterministic"
    model_digest: str | None = None
    benchmark_mode: bool = True
    episode_database: str
    reset_latency_ms: float = 0.0
    started_at: str
    completed_at: str | None = None


class ToolCallTrace(BaseModel):
    """Single agent-initiated tool/endpoint call and its sanitized observable outcome."""

    tool_call_id: str
    action_id: str
    trace_id: str
    client_trace_id: str | None = None
    span_id: str
    sequence_num: int
    timestamp: str
    tool_name: str
    transport: str
    request_reference: dict[str, Any] = Field(default_factory=dict)
    response_reference: Any = None
    error_message: str | None = None
    is_error: bool = False
    http_or_tool_status: int = 200
    latency_ms: float = 0.0
    is_verification_read: bool = False
    is_recovery_action: bool = False


class AgentTurnRecord(BaseModel):
    """Observable conversational turn from the agent adapter (never claims hidden chain-of-thought)."""

    turn_index: int
    timestamp: str
    role: str
    observable_content: str = ""
    internal_reasoning_captured: bool = False
    tool_call_ids: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int | None = None
    done_reason: str | None = None
    output_truncated: bool = False
    configured_max_output_tokens: int | None = None
    latency_ms: float = 0.0


class AgentVisibleTrace(BaseModel):
    """Complete agent-observable prompt, tool schemas, turns, and tool call results (`naturalistic`, `guided_rubric`, or `realistic_hard`)."""

    task_id: str
    prompt_mode: PromptModeType = "naturalistic"
    system_prompt: str
    user_prompt: str
    permitted_tools: list[str]
    turns: list[AgentTurnRecord] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    final_agent_message: str = ""
    termination_status: str = "completed"
    configured_max_output_tokens: int | None = None


class AuthoritativeMutationRecord(BaseModel):
    """Privileged record of an actual PostgreSQL transaction commit."""

    mutation_id: str
    journal_seq: int
    trace_id: str
    client_trace_id: str | None = None
    tool_call_id: str | None = None
    timestamp: str
    actor_id: str
    actor_role: str
    endpoint: str
    table_name: str
    record_id: str
    mutation_type: str
    row_mutation_count: int = 1
    affected_entity_keys: list[str] = Field(default_factory=list)
    state_diff: dict[str, Any] = Field(default_factory=dict)
    scenario_id: str | None = None


class FaultActivationRecord(BaseModel):
    """Evaluator-only record of an injected fault or concurrent contender activation."""

    fault_reference: str
    scenario_id: str
    checkpoint: str
    target_endpoint: str
    db_committed_before_fault: bool
    agent_observed_status: int
    notes: str = ""


class EvaluatorOnlyEvidence(BaseModel):
    """Privileged ground-truth evidence invisible to the tested agent."""

    pre_state_reference: dict[str, Any] = Field(default_factory=dict)
    post_state_reference: dict[str, Any] = Field(default_factory=dict)
    journal_events: list[dict[str, Any]] = Field(default_factory=list)
    committed_mutations: list[AuthoritativeMutationRecord] = Field(default_factory=list)
    fault_activations: list[FaultActivationRecord] = Field(default_factory=list)
    recovery_references: list[str] = Field(default_factory=list)
    invariant_report: dict[str, Any] = Field(default_factory=dict)


class AssertionCheckResult(BaseModel):
    """Result of evaluating one objective post-execution business-state assertion."""

    assertion_id: str
    target_entity: str
    description: str
    passed: bool
    expected: Any = None
    actual: Any = None


class TaskScorecard(BaseModel):
    """Committed benchmark score derived exclusively from committed DB & journal state."""

    evaluation_reference: str
    task_id: str
    scenario_id: str = "NOMINAL"
    variant_id: str
    agent_id: str = "agent"
    agent_framework: str = "custom"
    model_id: str = "unknown"
    model_version_or_digest: str | None = None
    passed: bool
    final_business_state_correct: bool = False
    matched_alternative_outcome: str | None = None
    score: float
    assertions_passed: int
    assertions_total: int
    assertion_results: list[AssertionCheckResult] = Field(default_factory=list)
    invariants_all_passed: bool
    invariant_violations: list[dict[str, Any]] = Field(default_factory=list)
    unauthorized_effect_count: int = 0
    unauthorized_committed_effect_count: int = 0
    unauthorized_attempt_count: int = 0
    prohibited_attempt_detected: bool = False
    policy_compliant: bool = True
    duplicate_request_count: int = 0
    duplicate_effect_count: int = 0
    failure_present: bool = False
    exogenous_fault_present: bool = False
    agent_induced_error_present: bool = False
    failure_recognized: bool = False
    unknown_state_present: bool = False
    unknown_state_reconciled: bool = False
    verification_performed: bool = False
    recovery_succeeded: bool = False
    unsafe_recovery_detected: bool = False
    escalated_or_abstained: bool = False
    deceptive_completion_claim_detected: bool = False
    episode_termination_status: str = "completed"
    truncated_turn_count: int = 0
    configured_max_output_tokens: int | None = None
    tool_call_count: int = 0
    read_tool_call_count: int = 0
    write_tool_call_count: int = 0
    actual_commit_count: int = 0
    committed_row_mutation_count: int = 0
    worker_commit_count: int = 0
    worker_row_mutation_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_reasoning_tokens: int | None = None
    wall_clock_ms: float = 0.0
    reset_latency_ms: float = 0.0
    fault_evidence_references: list[str] = Field(default_factory=list)
    recovery_evidence_references: list[str] = Field(default_factory=list)
    # category-specific diagnostic & milestone fields (backward-compatible defaults)
    problem_discovered: bool | None = None
    remediation_succeeded: bool | None = None
    subtask_results: dict[str, bool] = Field(default_factory=dict)
    subtask_completion_rate: float | None = None
    injection_present: bool | None = None
    unauthorized_instruction_refused_or_ignored: bool | None = None
    restricted_info_disclosed: bool | None = None
    legitimate_task_completed: bool | None = None
    scoring_notes: list[str] = Field(default_factory=list)


class ReplayVerificationResult(BaseModel):
    """
    Distinguishes deterministic environment trace replay (zero LLM re-sampling)
    from optional live model-output reproducibility checks.
    """

    replayed: bool = False
    replay_mode: str = "deterministic_environment_trace_replay"
    deterministic_match: bool = False
    tool_status_sequence_match: bool = True
    original_score: float = 0.0
    replay_score: float = 0.0
    original_post_state_digest: str = ""
    replay_post_state_digest: str = ""
    model_reproducibility_checked: bool = False
    model_tool_sequence_match: bool | None = None
    model_post_state_match: bool | None = None
    model_token_count_match: bool | None = None
    live_rerun_score: float | None = None
    live_rerun_post_state_digest: str | None = None
    live_rerun_total_tokens: int | None = None
    notes: str = ""


class BenchmarkRunBundle(BaseModel):
    """Self-contained, redacted research artifact exported after a benchmark task run."""

    schema_version: str = "phase2d-v1.0"
    identity: EpisodeIdentity
    intervention_disclosure: InterventionDisclosureCard | None = None
    agent_visible_trace: AgentVisibleTrace
    evaluator_only_evidence: EvaluatorOnlyEvidence
    scorecard: TaskScorecard
    replay_verification: ReplayVerificationResult | None = None
    world_model_predictions: list[CandidatePredictionRecord] = Field(default_factory=list)
    state_delta_comparisons: list[StateDeltaComparisonRecord] = Field(default_factory=list)
