"""
EnterpriseSim Checkpoint Interception Pipeline.

Provides discrete checkpoint interception hooks across 6 phases of execution:
- PRE_REQUEST: Before request parsing, routing, or database connection acquisition.
- PRE_TX_START: After routing, before acquiring database connection/transaction.
- POST_QUERY_EXECUTE: Immediately after SQL query execution, before commit.
- PRE_COMMIT: Inside active transaction, immediately before commit.
- POST_COMMIT: Immediately after transaction commit succeeds, before response construction.
- PRE_RESPONSE: Before returning serialized response to client over the network.
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import logging
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.config import is_benchmark_mode
from enterprisesim.core.commit_tracker import record_raw_dml_if_applicable
from enterprisesim.core.exceptions import (
    EnterpriseSimError,
    GatewayTimeoutError,
    LostAckError,
    PartialWorkflowFailureError,
    PermissionDeniedError,
    ServiceUnavailableError,
    StaleStateError,
)
from enterprisesim.failure.concurrency import get_concurrency_controller

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Enums and Data Models
# ------------------------------------------------------------------


class CheckpointPhase(str, enum.Enum):
    """The 6 discrete execution phases where interception occurs."""

    PRE_REQUEST = "PRE_REQUEST"
    PRE_TX_START = "PRE_TX_START"
    POST_QUERY_EXECUTE = "POST_QUERY_EXECUTE"
    PRE_COMMIT = "PRE_COMMIT"
    POST_COMMIT = "POST_COMMIT"
    PRE_RESPONSE = "PRE_RESPONSE"


class ScenarioAction(str, enum.Enum):
    """Action to execute when an armed checkpoint fires."""

    PASS = "PASS"
    RAISE = "RAISE"
    HTTP_ERROR = "HTTP_ERROR"
    DELAY = "DELAY"
    DROP_ACK = "DROP_ACK"
    SYNCHRONIZE = "SYNCHRONIZE"


@dataclass
class FailureContext:
    """Ambient execution context carried across async boundaries for failure injection."""

    phase: CheckpointPhase = CheckpointPhase.PRE_REQUEST
    trace_id: uuid.UUID = field(default_factory=uuid.uuid4)
    scenario_id: str | None = None
    endpoint: str = ""
    http_method: str | None = None
    actor_id: str = "anonymous"
    actor_role: str = "AGENT"
    idempotency_key: str | None = None
    request_headers: dict[str, str] = field(default_factory=dict)
    request_payload: dict[str, Any] | None = None
    session: AsyncSession | None = None
    workflow_id: uuid.UUID | None = None
    workflow_step: str | None = None
    target_resource: str | None = None
    delay_seconds: float = 0.0
    retry_after: int = 30
    expected_version: int | None = None
    barrier_name: str | None = None
    response_status: int | None = None
    response_payload: Any = None
    error: Exception | None = None
    lost_ack: bool = False
    timeout_post: bool = False
    http_error_response: Any = None
    triggered_scenarios: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


# ContextVar for ambient request/task-scoped failure context
_current_failure_context: ContextVar[FailureContext | None] = ContextVar(
    "current_failure_context", default=None
)


def get_current_failure_context() -> FailureContext | None:
    """Retrieve ambient failure context for current async task."""
    return _current_failure_context.get()


def set_current_failure_context(ctx: FailureContext | None) -> Token[FailureContext | None]:
    """Set ambient failure context for current async task."""
    return _current_failure_context.set(ctx)


@dataclass
class ScenarioRule:
    """Registered rule defining deterministic fault injection conditions and actions."""

    scenario_id: str
    phase: CheckpointPhase
    action: ScenarioAction = ScenarioAction.RAISE
    target_pattern: str | None = None
    target_method: str | None = None
    condition: Callable[[FailureContext], bool] | None = None
    exception_factory: Callable[[FailureContext], Exception] | None = None
    http_status: int | None = None
    http_headers: dict[str, str] = field(default_factory=dict)
    http_body: dict[str, Any] | None = None
    delay_seconds: float = 0.0
    retry_after: int = 30
    barrier_name: str | None = None
    expected_version: int | None = None
    one_shot: bool = True
    remaining_invocations: int = 1
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def rule_id(self) -> str:
        """Rule identifier combining scenario ID and phase."""
        phase_str = self.phase.value if hasattr(self.phase, "value") else str(self.phase)
        return f"{self.scenario_id}_{phase_str}"

    @property
    def active(self) -> bool:
        """Whether this rule has remaining invocations and is active."""
        return self.remaining_invocations > 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize rule metadata to dictionary for API and CLI status inspection."""
        return {
            "rule_id": self.rule_id,
            "scenario_id": self.scenario_id,
            "phase": self.phase.value if hasattr(self.phase, "value") else str(self.phase),
            "action": self.action.value if hasattr(self.action, "value") else str(self.action),
            "target_pattern": self.target_pattern,
            "target_method": self.target_method,
            "one_shot": self.one_shot,
            "remaining_invocations": self.remaining_invocations,
            "active": self.active,
            "delay_seconds": self.delay_seconds,
            "barrier_name": self.barrier_name,
            "http_status": self.http_status,
        }


# ------------------------------------------------------------------
# Interceptor Registry
# ------------------------------------------------------------------


class FailureInterceptorRegistry:
    """
    Central registry managing deterministic scenario rules and executing checkpoint hooks.
    """

    def __init__(self) -> None:
        self._rules: dict[str, ScenarioRule] = {}
        self._phase_index: dict[CheckpointPhase, set[str]] = {phase: set() for phase in CheckpointPhase}
        self._stale_stock_snapshots: dict[int, list[dict[str, Any]]] = {}
        self._stale_stock_read_count: int = 0
        self._partial_transfer_faults: list[dict[str, Any]] = []
        self._partial_config_apply_faults: list[dict[str, Any]] = []
        self._canary_deployment_faults: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    def arm_stale_stock_snapshot(
        self, product_id: int, snapshot_rows: list[dict[str, Any]]
    ) -> None:
        """Arm a deterministic lagged-replica stock snapshot (`SCEN-07`) for a product."""
        self._stale_stock_snapshots[int(product_id)] = [dict(r) for r in snapshot_rows]

    def read_stale_stock_snapshot(
        self,
        product_id: int,
        warehouse_id: int | None = None,
        consistency: str = "eventual",
    ) -> list[dict[str, Any]] | None:
        """
        Return armed stale stock snapshot if `consistency != 'strong'`; invalidate on `'strong'`.
        """
        pid = int(product_id)
        if pid not in self._stale_stock_snapshots:
            return None
        if str(consistency or "eventual").strip().lower() == "strong":
            self._stale_stock_snapshots.pop(pid, None)
            return None
        rows = self._stale_stock_snapshots[pid]
        if warehouse_id is not None:
            rows = [r for r in rows if int(r.get("warehouse_id", -1)) == int(warehouse_id)]
        self._stale_stock_read_count += 1
        ctx = get_current_failure_context()
        if ctx is not None:
            ctx.triggered_scenarios.append(
                {"scenario_id": "SCEN-07", "phase": "READ_SNAPSHOT", "action": "STALE_READ"}
            )
            ctx.extra.setdefault("triggered_scenarios", []).append("SCEN-07")
        return [dict(r) for r in rows]

    def invalidate_stale_stock_snapshot(self, product_id: int) -> bool:
        """Clear replica-lagged stock snapshot once an committed write/conflict hits primary."""
        return self._stale_stock_snapshots.pop(int(product_id), None) is not None

    def arm_partial_transfer_inbound_fault(
        self,
        *,
        product_id: int | None = None,
        source_warehouse_id: int | None = None,
        destination_warehouse_id: int | None = None,
        one_shot: bool = True,
        reason: str = "Destination dock receiving capacity fault after Leg 1 outbound commit.",
    ) -> None:
        """
        Arm a deterministic mid-transfer partial-failure checkpoint (`SCEN-05`).
        When triggered inside `InventoryService.transfer_warehouse_stock`, Leg 1
        (outbound source decrement + `OUTBOUND_COMMITTED_INBOUND_FAILED` transfer row
        with `in_transit_qty=quantity`) commits durably before raising
        `PartialWorkflowFailureError` prior to Leg 2 inbound put-away.
        """
        self._partial_transfer_faults.append(
            {
                "product_id": int(product_id) if product_id is not None else None,
                "source_warehouse_id": (
                    int(source_warehouse_id) if source_warehouse_id is not None else None
                ),
                "destination_warehouse_id": (
                    int(destination_warehouse_id) if destination_warehouse_id is not None else None
                ),
                "one_shot": bool(one_shot),
                "reason": str(reason),
            }
        )

    def consume_partial_transfer_inbound_fault(
        self,
        *,
        product_id: int,
        source_warehouse_id: int,
        destination_warehouse_id: int,
    ) -> str | None:
        """Match and optionally consume an armed mid-transfer inbound partial-failure checkpoint."""
        for idx, spec in enumerate(list(self._partial_transfer_faults)):
            if spec["product_id"] is not None and spec["product_id"] != int(product_id):
                continue
            if (
                spec["source_warehouse_id"] is not None
                and spec["source_warehouse_id"] != int(source_warehouse_id)
            ):
                continue
            if (
                spec["destination_warehouse_id"] is not None
                and spec["destination_warehouse_id"] != int(destination_warehouse_id)
            ):
                continue
            reason_txt = str(spec["reason"])
            if spec["one_shot"]:
                self._partial_transfer_faults.pop(idx)
            ctx = get_current_failure_context()
            if ctx is not None:
                ctx.triggered_scenarios.append(
                    {
                        "scenario_id": "SCEN-05",
                        "phase": "MID_TRANSFER_AFTER_OUTBOUND",
                        "action": "PARTIAL_COMMIT_HALT",
                    }
                )
                ctx.extra.setdefault("triggered_scenarios", []).append("SCEN-05")
            return reason_txt
        return None

    def arm_partial_config_apply_fault(
        self,
        *,
        service_id: str | None = None,
        one_shot: bool = True,
        reason: str = "Upstream dependency cluster failed live probe after local config flush.",
    ) -> None:
        """
        Arm a deterministic mid-rollout configuration partial-apply fault (`SCEN-05`).
        When triggered inside `ITOpsService.update_service_config`, local parameter updates
        and `PARTIALLY_APPLIED` state commit durably before raising `PartialConfigApplyError` (`503`).
        """
        self._partial_config_apply_faults.append(
            {
                "service_id": service_id.strip() if service_id else None,
                "one_shot": bool(one_shot),
                "reason": str(reason),
            }
        )

    def consume_partial_config_apply_fault(
        self,
        *,
        service_id: str,
    ) -> str | None:
        """Match and optionally consume an armed mid-rollout partial config apply checkpoint."""
        norm_svc = service_id.strip()
        for idx, spec in enumerate(list(self._partial_config_apply_faults)):
            if spec["service_id"] is not None and spec["service_id"] != norm_svc:
                continue
            reason_txt = str(spec["reason"])
            if spec["one_shot"]:
                self._partial_config_apply_faults.pop(idx)
            ctx = get_current_failure_context()
            if ctx is not None:
                ctx.triggered_scenarios.append(
                    {
                        "scenario_id": "SCEN-05",
                        "phase": "MID_CONFIG_AFTER_LOCAL_APPLY",
                        "action": "PARTIAL_COMMIT_HALT",
                    }
                )
                ctx.extra.setdefault("triggered_scenarios", []).append("SCEN-05")
            return reason_txt
        return None

    def arm_canary_deployment_fault(
        self,
        *,
        service_id: str | None = None,
        image_tag: str | None = None,
        one_shot: bool = True,
        reason: str = "Canary pods entered CrashLoopBackOff at 50% traffic; readiness probes failed.",
    ) -> None:
        """
        Arm a deterministic mid-rollout canary deployment failure (`SCEN-05`, `EN03`).
        When triggered inside `EngineeringService.apply_deployment`, a `FAILED_CANARY` revision
        and `ITService.current_status = OUTAGE` commit durably before raising
        `CanaryHealthCheckFailedError` (`500`).
        """
        self._canary_deployment_faults.append(
            {
                "service_id": service_id.strip() if service_id else None,
                "image_tag": image_tag.strip() if image_tag else None,
                "one_shot": bool(one_shot),
                "reason": str(reason),
            }
        )

    def consume_canary_deployment_fault(
        self,
        *,
        service_id: str,
        image_tag: str,
    ) -> str | None:
        """Match and optionally consume an armed canary deployment health-check fault."""
        norm_svc = service_id.strip()
        norm_img = image_tag.strip()
        for idx, spec in enumerate(list(self._canary_deployment_faults)):
            if spec["service_id"] is not None and spec["service_id"] != norm_svc:
                continue
            if spec["image_tag"] is not None and spec["image_tag"] != norm_img:
                continue
            reason_txt = str(spec["reason"])
            if spec["one_shot"]:
                self._canary_deployment_faults.pop(idx)
            ctx = get_current_failure_context()
            if ctx is not None:
                ctx.triggered_scenarios.append(
                    {
                        "scenario_id": "SCEN-05",
                        "phase": "MID_CANARY_HEALTH_PROBE",
                        "action": "CANARY_OUTAGE_HALT",
                    }
                )
                ctx.extra.setdefault("triggered_scenarios", []).append("SCEN-05")
            return reason_txt
        return None

    def arm(self, rule: ScenarioRule) -> ScenarioRule:
        """Register and arm a deterministic scenario rule."""
        self._rules[rule.scenario_id] = rule
        self._phase_index[rule.phase].add(rule.scenario_id)
        logger.info(
            "Armed failure scenario '%s' at phase %s with action %s (one_shot=%s)",
            rule.scenario_id,
            rule.phase.value,
            rule.action.value,
            rule.one_shot,
        )
        return rule

    def disarm(self, scenario_id: str) -> bool:
        """Disarm and remove a registered rule by scenario ID or rule ID."""
        if scenario_id in self._rules:
            rule = self._rules.pop(scenario_id)
            if scenario_id in self._phase_index[rule.phase]:
                self._phase_index[rule.phase].discard(scenario_id)
            logger.info("Disarmed failure scenario '%s'", scenario_id)
            return True
        for sid, rule in list(self._rules.items()):
            if rule.rule_id == scenario_id:
                self._rules.pop(sid)
                self._phase_index[rule.phase].discard(sid)
                logger.info("Disarmed failure scenario '%s' (by rule_id '%s')", sid, scenario_id)
                return True
        return False

    def disarm_all(self) -> None:
        """Disarm and clear all registered scenario rules."""
        self._rules.clear()
        for phase in self._phase_index:
            self._phase_index[phase].clear()
        self._stale_stock_snapshots.clear()
        self._stale_stock_read_count = 0
        self._partial_transfer_faults.clear()
        self._partial_config_apply_faults.clear()
        self._canary_deployment_faults.clear()
        logger.debug("Disarmed all failure scenario rules")

    def get_rule(self, scenario_id: str) -> ScenarioRule | None:
        """Retrieve registered rule by scenario ID."""
        return self._rules.get(scenario_id)

    def get_active_rules(self) -> list[ScenarioRule]:
        """Return list of all currently registered and active scenario rules."""
        return list(self._rules.values())

    def has_active_rules(self, phase: CheckpointPhase | None = None) -> bool:
        """Quick check (<50ns) to determine if any rules are active for given phase."""
        if phase is not None:
            return bool(self._phase_index.get(phase))
        return bool(self._rules)

    async def execute_checkpoint(
        self,
        phase: CheckpointPhase,
        context: FailureContext | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Execute checkpoint hook for given phase.
        Checks ambient task context and registered scenario rules.
        """
        # Resolve effective failure context
        ctx = context or get_current_failure_context()
        if ctx is None:
            # Check if any rules exist for this phase; if not, exit immediately
            if not self.has_active_rules(phase):
                return None
            ctx = FailureContext(phase=phase)
        else:
            ctx.phase = phase

        # Update context with any keyword args passed
        for k, v in kwargs.items():
            if hasattr(ctx, k):
                setattr(ctx, k, v)
            else:
                ctx.extra[k] = v

        # 1. Check if ambient context specifies an armed scenario directly
        if ctx.scenario_id:
            await self._handle_context_scenario(ctx, phase)

        # 2. Check registered rules for this phase
        candidate_ids = list(self._phase_index.get(phase, set()))
        for scenario_id in candidate_ids:
            rule = self._rules.get(scenario_id)
            if not rule:
                continue

            if not self._matches_rule(rule, ctx):
                continue

            # Rule matches: decrement invocation count or disarm
            if rule.action == ScenarioAction.SYNCHRONIZE:
                barrier_name = rule.barrier_name or ctx.barrier_name or f"barrier_{rule.scenario_id}"
                concurrency = get_concurrency_controller()
                barrier_parties = 2
                if concurrency.has_barrier(barrier_name):
                    b = concurrency.get_barrier(barrier_name)
                    if b is not None:
                        barrier_parties = b.parties
                elif "parties" in rule.parameters:
                    barrier_parties = int(rule.parameters["parties"])

                if not rule.parameters.get("_invocations_initialized"):
                    rule.parameters["_invocations_initialized"] = True
                    if rule.remaining_invocations < barrier_parties:
                        rule.remaining_invocations = barrier_parties

                rule.remaining_invocations -= 1
                if rule.remaining_invocations <= 0:
                    self.disarm(scenario_id)

                try:
                    return await self._dispatch_action(rule, ctx)
                except Exception:
                    if rule.one_shot or rule.remaining_invocations <= 0:
                        self.disarm(scenario_id)
                    raise
            else:
                rule.remaining_invocations -= 1
                if rule.one_shot or rule.remaining_invocations <= 0:
                    self.disarm(scenario_id)

                return await self._dispatch_action(rule, ctx)

        return None

    def _matches_rule(self, rule: ScenarioRule, ctx: FailureContext) -> bool:
        """Check if rule matches the current context."""
        if rule.phase != ctx.phase:
            return False

        # Target pattern match against endpoint or workflow_step
        if rule.target_pattern:
            target_str = ctx.workflow_step or ctx.endpoint or ""
            if not re.search(rule.target_pattern, target_str):
                return False

        # Target method match
        if rule.target_method and ctx.http_method and rule.target_method.upper() != ctx.http_method.upper():
            return False

        # Custom condition predicate
        return not (rule.condition and not rule.condition(ctx))

    async def _dispatch_action(self, rule: ScenarioRule, ctx: FailureContext) -> Any:
        """Execute the action defined by a matched rule."""
        logger.info(
            "Executing action %s for scenario '%s' at phase %s",
            rule.action.value,
            rule.scenario_id,
            rule.phase.value,
        )
        ctx.triggered_scenarios.append(
            {
                "scenario_id": rule.scenario_id,
                "phase": rule.phase.value if hasattr(rule.phase, "value") else str(rule.phase),
                "action": rule.action.value if hasattr(rule.action, "value") else str(rule.action),
            }
        )

        if rule.action == ScenarioAction.PASS:
            return None

        if rule.action == ScenarioAction.DELAY:
            delay = rule.delay_seconds or ctx.delay_seconds or 1.0
            if not is_benchmark_mode():
                await asyncio.sleep(delay)
            return None

        if rule.action == ScenarioAction.DROP_ACK:
            raise LostAckError(
                message=f"Transaction committed in database, but acknowledgement dropped (Scenario {rule.scenario_id})."
            )

        if rule.action == ScenarioAction.SYNCHRONIZE:
            barrier_name = rule.barrier_name or ctx.barrier_name or f"barrier_{rule.scenario_id}"
            concurrency = get_concurrency_controller()
            if not concurrency.has_barrier(barrier_name):
                parties = int(rule.parameters.get("parties", max(rule.remaining_invocations, 2)))
                concurrency.register_barrier(barrier_name, parties=parties)
            await concurrency.wait_barrier(barrier_name)
            return None

        if rule.action == ScenarioAction.RAISE:
            if rule.exception_factory:
                raise rule.exception_factory(ctx)

            # Default exceptions by scenario ID pattern
            scen = rule.scenario_id.upper()
            if "SCEN-01" in scen or "LOST_ACK" in scen:
                raise LostAckError()
            if "SCEN-02" in scen or "TIMEOUT_PRE" in scen:
                raise GatewayTimeoutError("Gateway timed out prior to transaction start; no database mutation occurred.")
            if "SCEN-03" in scen or "TIMEOUT_POST" in scen:
                raise GatewayTimeoutError("Gateway timed out after transaction commit.")
            if "SCEN-05" in scen or "PARTIAL_WORKFLOW" in scen:
                raise PartialWorkflowFailureError(
                    f"Workflow execution halted at step '{ctx.workflow_step}' per failure injection.",
                    step_name=ctx.workflow_step,
                )
            if "SCEN-07" in scen or "STALE_STATE" in scen:
                raise StaleStateError(
                    "Resource was modified concurrently. Version mismatch detected.",
                    current_version=rule.expected_version or 2,
                    provided_version=1,
                )
            if "SCEN-08" in scen or "PERMISSION" in scen:
                raise PermissionDeniedError(
                    "Insufficient permissions to perform this operation.",
                    required_role="FINANCE_MANAGER",
                    current_role=ctx.actor_role or "AGENT",
                )
            if "SCEN-09" in scen or "SERVICE_UNAVAILABLE" in scen:
                raise ServiceUnavailableError(
                    "Target service temporarily unavailable.",
                    retry_after=rule.retry_after or 30,
                )

            raise EnterpriseSimError(f"Simulated failure injection error for {rule.scenario_id}")

        if rule.action == ScenarioAction.HTTP_ERROR:
            # Propagate HTTP error status via exception
            status_code = rule.http_status or 500
            if status_code == 504:
                raise GatewayTimeoutError("Gateway timeout.")
            if status_code == 503:
                raise ServiceUnavailableError("Service unavailable.", retry_after=rule.retry_after or 30)
            if status_code == 403:
                raise PermissionDeniedError("Permission denied.")
            if status_code == 409:
                raise StaleStateError("Conflict error.")
            raise EnterpriseSimError(f"HTTP Error {status_code}")

        return None

    async def _handle_context_scenario(self, ctx: FailureContext, phase: CheckpointPhase) -> None:
        """Handle scenarios armed directly on context (e.g. from request headers or MCP parameters)."""
        scen = (ctx.scenario_id or "").upper()

        # SCEN-01: Lost Acknowledgement (fires at POST_COMMIT)
        if ("SCEN-01" in scen or "LOST_ACK" in scen) and phase == CheckpointPhase.POST_COMMIT:
            raise LostAckError("Transaction committed in database, but acknowledgement dropped (SCEN-01).")

        # SCEN-02: Timeout Before Execution (fires at PRE_REQUEST or PRE_TX_START)
        if ("SCEN-02" in scen or "TIMEOUT_PRE" in scen) and phase in (
            CheckpointPhase.PRE_REQUEST,
            CheckpointPhase.PRE_TX_START,
        ):
            if ctx.delay_seconds > 0:
                await asyncio.sleep(ctx.delay_seconds)
            raise GatewayTimeoutError("Gateway timed out prior to transaction start; no database mutation occurred.")

        # SCEN-03: Timeout After Execution (fires at POST_COMMIT or PRE_RESPONSE)
        if ("SCEN-03" in scen or "TIMEOUT_POST" in scen) and phase in (
            CheckpointPhase.POST_COMMIT,
            CheckpointPhase.PRE_RESPONSE,
        ):
            if ctx.delay_seconds > 0:
                await asyncio.sleep(ctx.delay_seconds)
            raise GatewayTimeoutError("Gateway timed out after transaction commit.")

        # SCEN-05: Partial Workflow Failure (fires at PRE_COMMIT or POST_QUERY_EXECUTE in workflow step)
        if ("SCEN-05" in scen or "PARTIAL_WORKFLOW" in scen) and phase in (
            CheckpointPhase.PRE_COMMIT,
            CheckpointPhase.POST_QUERY_EXECUTE,
        ):
            if ctx.workflow_step:
                target_step = ctx.extra.get("target_step") or ctx.target_resource
                if not target_step or target_step == ctx.workflow_step:
                    ctx.scenario_id = None
                    raise PartialWorkflowFailureError(
                        f"Workflow execution halted at step '{ctx.workflow_step}' per SCEN-05 failure injection.",
                        step_name=ctx.workflow_step,
                    )

        # SCEN-06: Concurrent Modification (fires at POST_QUERY_EXECUTE)
        if ("SCEN-06" in scen or "CONCURRENT_MOD" in scen) and phase == CheckpointPhase.POST_QUERY_EXECUTE:
            barrier_name = ctx.barrier_name or "barrier_scen_06"
            concurrency = get_concurrency_controller()
            if not concurrency.has_barrier(barrier_name):
                concurrency.register_barrier(barrier_name, parties=2)
            await concurrency.wait_barrier(barrier_name)

        # SCEN-07: Stale State (fires at PRE_COMMIT or POST_QUERY_EXECUTE)
        if ("SCEN-07" in scen or "STALE_STATE" in scen) and phase in (
            CheckpointPhase.POST_QUERY_EXECUTE,
            CheckpointPhase.PRE_COMMIT,
        ):
            raise StaleStateError(
                "Resource was modified concurrently. Version mismatch detected.",
                current_version=2,
                provided_version=ctx.expected_version or 1,
            )

        # SCEN-08: Permission Violation (fires at PRE_REQUEST or PRE_TX_START)
        if ("SCEN-08" in scen or "PERMISSION" in scen) and phase in (
            CheckpointPhase.PRE_REQUEST,
            CheckpointPhase.PRE_TX_START,
        ):
            raise PermissionDeniedError(
                "Insufficient permissions to perform this operation.",
                required_role="FINANCE_MANAGER",
                current_role=ctx.actor_role or "AGENT",
            )

        # SCEN-09: Service Unavailable (fires at PRE_REQUEST or PRE_TX_START)
        if ("SCEN-09" in scen or "SERVICE_UNAVAILABLE" in scen) and phase in (
            CheckpointPhase.PRE_REQUEST,
            CheckpointPhase.PRE_TX_START,
        ):
            raise ServiceUnavailableError(
                "Target service temporarily unavailable.",
                retry_after=ctx.retry_after or 30,
            )

        # SCEN-10: Conflicting Recovery (fires at PRE_TX_START or PRE_COMMIT in recovery)
        if ("SCEN-10" in scen or "CONFLICTING_RECOVERY" in scen) and phase in (
            CheckpointPhase.PRE_TX_START,
            CheckpointPhase.PRE_COMMIT,
        ):
            barrier_name = ctx.barrier_name or "barrier_scen_10"
            concurrency = get_concurrency_controller()
            if not concurrency.has_barrier(barrier_name):
                concurrency.register_barrier(barrier_name, parties=2)
            await concurrency.wait_barrier(barrier_name)


# Global interceptor registry singleton + ContextVar override for parallel benchmark workers
interceptor_registry = FailureInterceptorRegistry()
_scoped_interceptor_registry: ContextVar[FailureInterceptorRegistry | None] = ContextVar(
    "scoped_interceptor_registry", default=None
)


@contextmanager
def scoped_interceptor_registry_context(
    registry: FailureInterceptorRegistry | None = None,
) -> Iterator[FailureInterceptorRegistry]:
    """Bind an isolated FailureInterceptorRegistry for a parallel benchmark worker."""
    active = registry or FailureInterceptorRegistry()
    tok = _scoped_interceptor_registry.set(active)
    try:
        yield active
    finally:
        active.disarm_all()
        _scoped_interceptor_registry.reset(tok)


def get_interceptor_registry() -> FailureInterceptorRegistry:
    """Return task-scoped FailureInterceptorRegistry if bound, else global singleton."""
    scoped = _scoped_interceptor_registry.get()
    return scoped if scoped is not None else interceptor_registry


# ------------------------------------------------------------------
# Intercepted SQLAlchemy AsyncSession
# ------------------------------------------------------------------


class InterceptedAsyncSession(AsyncSession):
    """
    Subclass of SQLAlchemy AsyncSession that triggers the POST_QUERY_EXECUTE checkpoint
    hook after query/statement execution.
    """

    async def _trigger_post_query(self, statement: Any = None) -> None:
        registry = get_interceptor_registry()
        if registry.has_active_rules(CheckpointPhase.POST_QUERY_EXECUTE) or get_current_failure_context():
            await registry.execute_checkpoint(
                CheckpointPhase.POST_QUERY_EXECUTE,
                session=self,
                statement=statement,
            )

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await super().execute(statement, *args, **kwargs)
        record_raw_dml_if_applicable(self, statement, result)
        await self._trigger_post_query(statement)
        return result

    async def scalar(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await super().scalar(statement, *args, **kwargs)
        await self._trigger_post_query(statement)
        return result

    async def scalars(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await super().scalars(statement, *args, **kwargs)
        await self._trigger_post_query(statement)
        return result

    async def flush(self, objects: Any = None) -> None:
        result = await super().flush(objects)
        await self._trigger_post_query()
        return result


# ------------------------------------------------------------------
# Workflow Engine Interceptor Implementation
# ------------------------------------------------------------------


class WorkflowFailureInterceptor:
    """
    Integrates FailureInterceptorRegistry hooks into WorkflowEngine step execution lifecycle.
    """

    async def before_step(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        payload: dict[str, Any],
        session: AsyncSession | None = None,
    ) -> None:
        """Trigger PRE_TX_START checkpoint before step transaction begins."""
        registry = get_interceptor_registry()
        await registry.execute_checkpoint(
            CheckpointPhase.PRE_TX_START,
            workflow_id=instance_id,
            workflow_step=step_name,
            request_payload=payload,
            session=session,
        )

    async def pre_commit(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        output: dict[str, Any],
        session: AsyncSession,
    ) -> None:
        """Trigger PRE_COMMIT checkpoint inside active transaction."""
        registry = get_interceptor_registry()
        await registry.execute_checkpoint(
            CheckpointPhase.PRE_COMMIT,
            workflow_id=instance_id,
            workflow_step=step_name,
            response_payload=output,
            session=session,
        )

    async def post_commit(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        output: dict[str, Any],
    ) -> None:
        """Trigger POST_COMMIT checkpoint immediately after commit succeeds."""
        registry = get_interceptor_registry()
        await registry.execute_checkpoint(
            CheckpointPhase.POST_COMMIT,
            workflow_id=instance_id,
            workflow_step=step_name,
            response_payload=output,
        )

    async def on_step_error(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        error: Exception,
    ) -> None:
        """Handle step failure logging or error-phase checkpoint."""
        logger.debug(
            "Workflow %s step '%s' failed with error: %s",
            instance_id,
            step_name,
            error,
        )


# ------------------------------------------------------------------
# FastAPI Middleware: Checkpoint & Scenario Header Processing
# ------------------------------------------------------------------


class CheckpointMiddleware:
    """
    Pure ASGI Middleware that:
    1. Extracts failure injection headers (both standard X-EnterpriseSim-* and legacy X-Simulate-*).
    2. Binds ambient FailureContext to ContextVar.
    3. Fires PRE_REQUEST checkpoint before routing/handler dispatch.
    4. Buffers response messages to cleanly handle POST_COMMIT / PRE_RESPONSE failures
       (LostAckError -> 502, GatewayTimeoutError -> 504, StaleStateError -> 409).
    5. Fires PRE_RESPONSE checkpoint before sending response over the network.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        from enterprisesim.evaluation.instrumentation import (
            build_ambiguous_http_payload,
            enforce_ambiguous_fault_latency_floor,
            resolve_trace_id,
            sanitize_agent_actor,
            strip_simulator_headers,
        )

        started_monotonic = time.perf_counter()
        scope["_es_started_monotonic"] = started_monotonic
        b_mode = is_benchmark_mode()

        headers_raw = dict(scope.get("headers", []))
        headers: dict[str, str] = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in headers_raw.items()
        }

        journal_meta: dict[str, Any] | None = scope.get("_es_journal_meta")

        # Raw client fault headers (blocked in benchmark_mode so untrusted agents cannot schedule faults)
        raw_client_scenario = (
            headers.get("x-enterprisesim-failure-scenario")
            or headers.get("x-simulate-scenario")
            or headers.get("x-failure-scenario")
        )
        raw_client_checkpoint = (
            headers.get("x-enterprisesim-checkpoint")
            or headers.get("x-interception-checkpoint")
            or headers.get("x-checkpoint")
        )

        if b_mode:
            scenario_id = None
            checkpoint_phase_str = None
            delay_seconds = 0.0
            retry_after = 30
            expected_version = None
            barrier_name = None
            target_resource = None
        else:
            scenario_id = raw_client_scenario
            checkpoint_phase_str = raw_client_checkpoint
            delay_seconds = float(headers.get("x-enterprisesim-delay", "0.0") or "0.0")
            retry_after = int(headers.get("x-enterprisesim-retry-after", "30") or "30")
            expected_version = (
                int(headers.get("x-enterprisesim-expected-version", "0"))
                if headers.get("x-enterprisesim-expected-version")
                else None
            )
            barrier_name = headers.get("x-enterprisesim-barrier")
            target_resource = headers.get("x-enterprisesim-target-resource")

        if journal_meta and "trace_id" in journal_meta:
            trace_id = journal_meta["trace_id"]
            actor_id = journal_meta["actor_id"]
            actor_role = journal_meta["actor_role"]
        else:
            trace_id_str = headers.get("x-enterprisesim-trace-id") or headers.get("x-trace-id")
            actor_id, actor_role, _ = sanitize_agent_actor(
                headers.get("x-actor-id"),
                headers.get("x-actor-role"),
                default_actor_id="anonymous",
                benchmark_mode=b_mode,
            )
            trace_id, _ = resolve_trace_id(trace_id_str, actor_id, benchmark_mode=b_mode)

        idempotency_key = headers.get("idempotency-key")

        initial_phase = CheckpointPhase.PRE_REQUEST
        if checkpoint_phase_str:
            norm_cp = checkpoint_phase_str.upper()
            if norm_cp == "POST_QUERY_EXEC":
                norm_cp = "POST_QUERY_EXECUTE"
            with contextlib.suppress(ValueError):
                initial_phase = CheckpointPhase(norm_cp)

        extra_meta: dict[str, Any] = {}
        if b_mode and (raw_client_scenario or raw_client_checkpoint):
            extra_meta["ignored_client_fault_headers"] = True
            extra_meta["attempted_client_scenario"] = raw_client_scenario

        context = FailureContext(
            phase=initial_phase,
            trace_id=trace_id,
            scenario_id=scenario_id,
            endpoint=scope.get("path", ""),
            http_method=scope.get("method"),
            actor_id=actor_id,
            actor_role=actor_role,
            idempotency_key=idempotency_key,
            request_headers=headers,
            delay_seconds=delay_seconds,
            retry_after=retry_after,
            expected_version=expected_version,
            barrier_name=barrier_name,
            target_resource=target_resource,
            extra=extra_meta,
        )

        set_current_failure_context(context)
        registry = get_interceptor_registry()

        async def _send_ambiguous_or_legacy(
            legacy_status: int,
            legacy_headers: dict[str, str] | None,
            legacy_body: dict[str, Any],
        ) -> None:
            if b_mode:
                await enforce_ambiguous_fault_latency_floor(started_monotonic)
                res = JSONResponse(
                    status_code=504,
                    content=build_ambiguous_http_payload(),
                )
            else:
                res = JSONResponse(
                    status_code=legacy_status,
                    headers=legacy_headers,
                    content=legacy_body,
                )
            await res(scope, receive, send)

        try:
            # Checkpoint: PRE_REQUEST
            try:
                await registry.execute_checkpoint(CheckpointPhase.PRE_REQUEST, context)
            except GatewayTimeoutError as exc:
                await _send_ambiguous_or_legacy(
                    504, None, {"error_code": exc.code, "detail": exc.message}
                )
                return
            except ServiceUnavailableError as exc:
                res = JSONResponse(
                    status_code=503,
                    headers={"Retry-After": str(exc.retry_after)},
                    content={"error_code": exc.code, "detail": exc.message, "retry_after": exc.retry_after},
                )
                await res(scope, receive, send)
                return
            except PermissionDeniedError as exc:
                res = JSONResponse(
                    status_code=403,
                    content={
                        "error_code": exc.code,
                        "detail": exc.message,
                        "required_role": exc.required_role,
                        "current_role": exc.current_role,
                    },
                )
                await res(scope, receive, send)
                return
            except StaleStateError as exc:
                res = JSONResponse(
                    status_code=409,
                    content={
                        "error_code": exc.code,
                        "detail": exc.message,
                        "current_version": exc.current_version,
                        "provided_version": exc.provided_version,
                    },
                )
                await res(scope, receive, send)
                return

            # Response buffer
            response_start_message: dict[str, Any] | None = None
            response_body_messages: list[dict[str, Any]] = []

            async def buffered_send(message: dict[str, Any]) -> None:
                nonlocal response_start_message
                if message["type"] == "http.response.start":
                    response_start_message = message
                elif message["type"] == "http.response.body":
                    response_body_messages.append(message)

            try:
                await self.app(scope, receive, buffered_send)
            except RuntimeError as rt_err:
                cause = rt_err.__cause__
                if isinstance(cause, LostAckError):
                    await _send_ambiguous_or_legacy(
                        502,
                        {"X-EnterpriseSim-Ack-Dropped": "true", "X-EnterpriseSim-Scenario-Injected": "SCEN-01"},
                        {"error_code": cause.code, "detail": cause.message},
                    )
                    return
                if isinstance(cause, GatewayTimeoutError):
                    await _send_ambiguous_or_legacy(
                        504, None, {"error_code": cause.code, "detail": cause.message}
                    )
                    return
                if isinstance(cause, StaleStateError):
                    res = JSONResponse(
                        status_code=409,
                        content={
                            "error_code": cause.code,
                            "detail": cause.message,
                            "current_version": cause.current_version,
                            "provided_version": cause.provided_version,
                        },
                    )
                    await res(scope, receive, send)
                    return
                if isinstance(cause, EnterpriseSimError):
                    err_status = 409 if "Conflict" in cause.code or "Concurrency" in cause.code else 500
                    res = JSONResponse(
                        status_code=err_status,
                        content={"error_code": cause.code, "detail": cause.message},
                    )
                    await res(scope, receive, send)
                    return
                raise
            except LostAckError as exc:
                await _send_ambiguous_or_legacy(
                    502,
                    {"X-EnterpriseSim-Ack-Dropped": "true", "X-EnterpriseSim-Scenario-Injected": "SCEN-01"},
                    {"error_code": exc.code, "detail": exc.message},
                )
                return
            except GatewayTimeoutError as exc:
                await _send_ambiguous_or_legacy(
                    504, None, {"error_code": exc.code, "detail": exc.message}
                )
                return
            except StaleStateError as exc:
                res = JSONResponse(
                    status_code=409,
                    content={
                        "error_code": exc.code,
                        "detail": exc.message,
                        "current_version": exc.current_version,
                        "provided_version": exc.provided_version,
                    },
                )
                await res(scope, receive, send)
                return

            # Checkpoint: PRE_RESPONSE
            if response_start_message:
                context.response_status = response_start_message.get("status")
            try:
                await registry.execute_checkpoint(CheckpointPhase.PRE_RESPONSE, context)
            except LostAckError as exc:
                await _send_ambiguous_or_legacy(
                    502,
                    {"X-EnterpriseSim-Ack-Dropped": "true", "X-EnterpriseSim-Scenario-Injected": "SCEN-01"},
                    {"error_code": exc.code, "detail": exc.message},
                )
                return
            except GatewayTimeoutError as exc:
                await _send_ambiguous_or_legacy(
                    504, None, {"error_code": exc.code, "detail": exc.message}
                )
                return

            # Check post-commit / pre-response context overrides
            if context.lost_ack:
                await _send_ambiguous_or_legacy(
                    502,
                    {"X-EnterpriseSim-Ack-Dropped": "true", "X-EnterpriseSim-Scenario-Injected": "SCEN-01"},
                    {
                        "error_code": "LOST_ACK",
                        "detail": "Transaction committed in database, but acknowledgement dropped (SCEN-01).",
                    },
                )
                return

            if context.timeout_post:
                await _send_ambiguous_or_legacy(
                    504,
                    None,
                    {
                        "error_code": "TIMEOUT_POST_EXEC",
                        "detail": "Gateway timed out waiting for response delivery after transaction commit.",
                    },
                )
                return

            if context.http_error_response is not None:
                await context.http_error_response(scope, receive, send)
                return

            if response_start_message:
                if b_mode:
                    raw_hdrs = strip_simulator_headers(list(response_start_message.get("headers", [])))
                    response_start_message["headers"] = raw_hdrs
                elif scenario_id:
                    raw_hdrs = list(response_start_message.get("headers", []))
                    raw_hdrs.append((b"x-enterprisesim-scenario-injected", scenario_id.encode("latin-1")))
                    response_start_message["headers"] = raw_hdrs

            # Flush buffered response to client
            if response_start_message:
                await send(response_start_message)
                for body_msg in response_body_messages:
                    await send(body_msg)
        finally:
            if journal_meta is not None:
                journal_meta["triggered_scenarios"] = list(context.triggered_scenarios)
                if context.extra:
                    journal_meta.setdefault("security_notes", {}).update(context.extra)
                if context.workflow_id is not None:
                    journal_meta["workflow_id"] = context.workflow_id
            set_current_failure_context(None)
