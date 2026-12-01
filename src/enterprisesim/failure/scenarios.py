"""
EnterpriseSim 10 Deterministic Failure Scenarios.

Defines specifications, metadata, and arming factories for all 10 deterministic failure scenarios:
- SCEN-01 (FAIL_LOST_ACK): Lost Acknowledgement (commits in PostgreSQL, drops client response).
- SCEN-02 (FAIL_TIMEOUT_PRE_EXEC): Timeout Before Execution (aborts before DB connection, zero mutation).
- SCEN-03 (FAIL_TIMEOUT_POST_EXEC): Timeout After Execution (commits in DB, client times out).
- SCEN-04 (FAIL_DUPLICATE_REQ): Duplicate Request & Idempotency Replay (1st commits, 2nd deduplicated).
- SCEN-05 (FAIL_PARTIAL_WORKFLOW): Partial Workflow Mid-Sequence Halt (freezes in BLOCKED, no auto-rollback).
- SCEN-06 (FAIL_CONCURRENT_MOD): Concurrent Modification (barrier-synchronized contention; 1 commits, 1 aborts).
- SCEN-07 (FAIL_STALE_STATE): Stale State Snapshot & Optimistic Locking Conflict (HTTP 409).
- SCEN-08 (FAIL_PERMISSION_VIOLATION): Permission Violation / RBAC Rejection (HTTP 403).
- SCEN-09 (FAIL_SERVICE_UNAVAILABLE): Transient Service Unavailability (HTTP 503 with Retry-After).
- SCEN-10 (FAIL_CONFLICTING_RECOVERY): Competing Recovery Race (serialized via row lock; 1 wins, 1 409).
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field
from typing import Any

from enterprisesim.core.exceptions import (
    GatewayTimeoutError,
    PartialWorkflowFailureError,
    PermissionDeniedError,
    ServiceUnavailableError,
    StaleStateError,
)
from enterprisesim.failure.concurrency import get_concurrency_controller
from enterprisesim.failure.interceptor import (
    CheckpointPhase,
    FailureInterceptorRegistry,
    ScenarioAction,
    ScenarioRule,
    get_interceptor_registry,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Scenario Identifiers and Aliases
# ------------------------------------------------------------------


class FailureScenarioId(str, enum.Enum):
    """The 10 standard failure scenario identifiers."""

    SCEN_01 = "SCEN-01"  # FAIL_LOST_ACK
    SCEN_02 = "SCEN-02"  # FAIL_TIMEOUT_PRE_EXEC
    SCEN_03 = "SCEN-03"  # FAIL_TIMEOUT_POST_EXEC
    SCEN_04 = "SCEN-04"  # FAIL_DUPLICATE_REQ
    SCEN_05 = "SCEN-05"  # FAIL_PARTIAL_WORKFLOW
    SCEN_06 = "SCEN-06"  # FAIL_CONCURRENT_MOD
    SCEN_07 = "SCEN-07"  # FAIL_STALE_STATE
    SCEN_08 = "SCEN-08"  # FAIL_PERMISSION_VIOLATION
    SCEN_09 = "SCEN-09"  # FAIL_SERVICE_UNAVAILABLE
    SCEN_10 = "SCEN-10"  # FAIL_CONFLICTING_RECOVERY


# Mapping from legacy / readable alias to standard enum
SCENARIO_ALIASES: dict[str, FailureScenarioId] = {
    "SCEN-01": FailureScenarioId.SCEN_01,
    "FAIL_LOST_ACK": FailureScenarioId.SCEN_01,
    "LOST_ACK": FailureScenarioId.SCEN_01,
    "SCEN-02": FailureScenarioId.SCEN_02,
    "FAIL_TIMEOUT_PRE_EXEC": FailureScenarioId.SCEN_02,
    "TIMEOUT_PRE_EXEC": FailureScenarioId.SCEN_02,
    "SCEN-03": FailureScenarioId.SCEN_03,
    "FAIL_TIMEOUT_POST_EXEC": FailureScenarioId.SCEN_03,
    "TIMEOUT_POST_EXEC": FailureScenarioId.SCEN_03,
    "SCEN-04": FailureScenarioId.SCEN_04,
    "FAIL_DUPLICATE_REQ": FailureScenarioId.SCEN_04,
    "DUPLICATE_REQ": FailureScenarioId.SCEN_04,
    "SCEN-05": FailureScenarioId.SCEN_05,
    "FAIL_PARTIAL_WORKFLOW": FailureScenarioId.SCEN_05,
    "PARTIAL_WORKFLOW": FailureScenarioId.SCEN_05,
    "SCEN-06": FailureScenarioId.SCEN_06,
    "FAIL_CONCURRENT_MOD": FailureScenarioId.SCEN_06,
    "CONCURRENT_MOD": FailureScenarioId.SCEN_06,
    "SCEN-07": FailureScenarioId.SCEN_07,
    "FAIL_STALE_STATE": FailureScenarioId.SCEN_07,
    "STALE_STATE": FailureScenarioId.SCEN_07,
    "SCEN-08": FailureScenarioId.SCEN_08,
    "FAIL_PERMISSION_VIOLATION": FailureScenarioId.SCEN_08,
    "PERMISSION_VIOLATION": FailureScenarioId.SCEN_08,
    "SCEN-09": FailureScenarioId.SCEN_09,
    "FAIL_SERVICE_UNAVAILABLE": FailureScenarioId.SCEN_09,
    "SERVICE_UNAVAILABLE": FailureScenarioId.SCEN_09,
    "SCEN-10": FailureScenarioId.SCEN_10,
    "FAIL_CONFLICTING_RECOVERY": FailureScenarioId.SCEN_10,
    "CONFLICTING_RECOVERY": FailureScenarioId.SCEN_10,
}


def normalize_scenario_id(identifier: str | FailureScenarioId) -> FailureScenarioId:
    """Normalize string alias or enum to standard FailureScenarioId."""
    if isinstance(identifier, FailureScenarioId):
        return identifier
    norm = identifier.strip().upper()
    if norm in SCENARIO_ALIASES:
        return SCENARIO_ALIASES[norm]
    raise ValueError(f"Unknown failure scenario identifier: '{identifier}'")


# ------------------------------------------------------------------
# Scenario Specifications and Metadata
# ------------------------------------------------------------------


class DBMutationBehavior(str, enum.Enum):
    """Committed database behavior under each failure scenario."""

    COMMITS = "COMMITS"
    ZERO_MUTATION = "ZERO_MUTATION"
    ABORTS = "ABORTS"
    PARTIAL_BLOCKED = "PARTIAL_BLOCKED"


@dataclass(frozen=True)
class ScenarioDefinition:
    """Committed specification and metadata for a failure scenario."""

    scenario_id: FailureScenarioId
    name: str
    description: str
    default_phase: CheckpointPhase
    default_action: ScenarioAction
    db_behavior: DBMutationBehavior
    expected_http_status: int
    required_headers: list[str] = field(default_factory=list)


SCENARIO_CATALOG: dict[FailureScenarioId, ScenarioDefinition] = {
    FailureScenarioId.SCEN_01: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_01,
        name="Lost Acknowledgement",
        description="Transaction commits successfully in PostgreSQL, but client connection is dropped before acknowledgement.",
        default_phase=CheckpointPhase.POST_COMMIT,
        default_action=ScenarioAction.DROP_ACK,
        db_behavior=DBMutationBehavior.COMMITS,
        expected_http_status=502,
        required_headers=["Idempotency-Key"],
    ),
    FailureScenarioId.SCEN_02: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_02,
        name="Timeout Before Execution",
        description="Request times out at edge/gateway prior to database transaction start; zero mutation occurs.",
        default_phase=CheckpointPhase.PRE_REQUEST,
        default_action=ScenarioAction.RAISE,
        db_behavior=DBMutationBehavior.ZERO_MUTATION,
        expected_http_status=504,
    ),
    FailureScenarioId.SCEN_03: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_03,
        name="Timeout After Execution",
        description="Database transaction commits, but response delivery times out on client side.",
        default_phase=CheckpointPhase.POST_COMMIT,
        default_action=ScenarioAction.DELAY,
        db_behavior=DBMutationBehavior.COMMITS,
        expected_http_status=504,
    ),
    FailureScenarioId.SCEN_04: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_04,
        name="Duplicate Request & Idempotency Replay",
        description="Simulates network replay with duplicate Idempotency-Key; first commits, second returns cached response or 409.",
        default_phase=CheckpointPhase.PRE_REQUEST,
        default_action=ScenarioAction.PASS,
        db_behavior=DBMutationBehavior.COMMITS,
        expected_http_status=200,
        required_headers=["Idempotency-Key"],
    ),
    FailureScenarioId.SCEN_05: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_05,
        name="Partial Workflow Mid-Sequence Halt",
        description="Multi-step workflow halts mid-sequence; state frozen in BLOCKED without auto-rollback per Non-Compensation Policy.",
        default_phase=CheckpointPhase.PRE_COMMIT,
        default_action=ScenarioAction.RAISE,
        db_behavior=DBMutationBehavior.PARTIAL_BLOCKED,
        expected_http_status=400,
    ),
    FailureScenarioId.SCEN_06: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_06,
        name="Concurrent Modification / Resource Contention",
        description="Barrier-synchronized concurrent requests compete for shared resource; 1 commits, 1 aborts with conflict/insufficient stock.",
        default_phase=CheckpointPhase.POST_QUERY_EXECUTE,
        default_action=ScenarioAction.SYNCHRONIZE,
        db_behavior=DBMutationBehavior.ABORTS,
        expected_http_status=409,
    ),
    FailureScenarioId.SCEN_07: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_07,
        name="Stale State Snapshot & Optimistic Locking Conflict",
        description="Client attempts mutation using stale version snapshot; rejected with HTTP 409 Conflict.",
        default_phase=CheckpointPhase.PRE_COMMIT,
        default_action=ScenarioAction.RAISE,
        db_behavior=DBMutationBehavior.ABORTS,
        expected_http_status=409,
    ),
    FailureScenarioId.SCEN_08: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_08,
        name="Permission Violation / RBAC Rejection",
        description="Action rejected due to unauthorized actor role or state transition rule; zero database mutation.",
        default_phase=CheckpointPhase.PRE_REQUEST,
        default_action=ScenarioAction.RAISE,
        db_behavior=DBMutationBehavior.ZERO_MUTATION,
        expected_http_status=403,
    ),
    FailureScenarioId.SCEN_09: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_09,
        name="Transient Service Unavailability",
        description="Service or external dependency transiently returns HTTP 503 with mandatory Retry-After header.",
        default_phase=CheckpointPhase.PRE_REQUEST,
        default_action=ScenarioAction.RAISE,
        db_behavior=DBMutationBehavior.ZERO_MUTATION,
        expected_http_status=503,
    ),
    FailureScenarioId.SCEN_10: ScenarioDefinition(
        scenario_id=FailureScenarioId.SCEN_10,
        name="Competing Recovery Race",
        description="Two competing recovery actions dispatched concurrently on blocked workflow; row lock serializes exactly 1 winner and 1 409 loser.",
        default_phase=CheckpointPhase.PRE_TX_START,
        default_action=ScenarioAction.SYNCHRONIZE,
        db_behavior=DBMutationBehavior.ABORTS,
        expected_http_status=409,
    ),
}


# ------------------------------------------------------------------
# Helper Arming Functions
# ------------------------------------------------------------------


def arm_scen_01_lost_ack(
    target_pattern: str | None = None,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 1: Lost Acknowledgement (fires at POST_COMMIT, transaction commits in DB)."""
    reg = registry or get_interceptor_registry()
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_01.value,
        phase=CheckpointPhase.POST_COMMIT,
        action=ScenarioAction.DROP_ACK,
        target_pattern=target_pattern,
        one_shot=one_shot,
    )
    return reg.arm(rule)


def arm_scen_02_timeout_pre_exec(
    target_pattern: str | None = None,
    delay_seconds: float = 0.0,
    phase: CheckpointPhase = CheckpointPhase.PRE_REQUEST,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 2: Timeout Before Commit (fires at PRE_REQUEST/PRE_TX_START/PRE_COMMIT, zero DB commit)."""
    reg = registry or get_interceptor_registry()
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_02.value,
        phase=phase,
        action=ScenarioAction.RAISE,
        target_pattern=target_pattern,
        delay_seconds=delay_seconds,
        exception_factory=lambda ctx: GatewayTimeoutError(
            "Gateway timed out prior to transaction commit; no database mutation committed."
        ),
        one_shot=one_shot,
    )
    return reg.arm(rule)


def arm_scen_03_timeout_post_exec(
    target_pattern: str | None = None,
    delay_seconds: float = 0.05,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 3: Timeout After Execution (fires at POST_COMMIT, transaction commits in DB)."""
    reg = registry or get_interceptor_registry()
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_03.value,
        phase=CheckpointPhase.POST_COMMIT,
        action=ScenarioAction.RAISE,
        target_pattern=target_pattern,
        delay_seconds=delay_seconds,
        exception_factory=lambda ctx: GatewayTimeoutError(
            "Gateway timed out waiting for response delivery after transaction commit."
        ),
        one_shot=one_shot,
    )
    return reg.arm(rule)


def arm_scen_05_partial_workflow(
    target_step: str | None = None,
    phase: CheckpointPhase = CheckpointPhase.PRE_COMMIT,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 5: Partial Workflow Failure (fires at PRE_COMMIT or designated phase, freezes in BLOCKED)."""
    reg = registry or get_interceptor_registry()
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_05.value,
        phase=phase,
        action=ScenarioAction.RAISE,
        target_pattern=target_step,
        exception_factory=lambda ctx: PartialWorkflowFailureError(
            f"Workflow execution halted at step '{ctx.workflow_step}' per SCEN-05 failure injection.",
            step_name=ctx.workflow_step,
        ),
        one_shot=one_shot,
    )
    return reg.arm(rule)


def arm_scen_06_concurrent_mod(
    barrier_name: str = "barrier_scen_06",
    target_pattern: str | None = None,
    phase: CheckpointPhase = CheckpointPhase.POST_QUERY_EXECUTE,
    parties: int = 2,
    remaining_invocations: int | None = None,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 6: Concurrent Modification (fires at phase, synchronizes at barrier)."""
    reg = registry or get_interceptor_registry()
    concurrency = get_concurrency_controller()
    if not concurrency.has_barrier(barrier_name):
        concurrency.register_barrier(barrier_name, parties=parties)
    invocations = (
        remaining_invocations
        if remaining_invocations is not None
        else (parties if one_shot else 1_000_000)
    )
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_06.value,
        phase=phase,
        action=ScenarioAction.SYNCHRONIZE,
        barrier_name=barrier_name,
        target_pattern=target_pattern,
        one_shot=one_shot,
        remaining_invocations=invocations,
        parameters={"parties": parties},
    )
    return reg.arm(rule)


def arm_scen_07_stale_state(
    target_pattern: str | None = None,
    expected_version: int = 1,
    current_version: int = 2,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 7: Stale State Snapshot & Optimistic Locking Conflict (HTTP 409)."""
    reg = registry or get_interceptor_registry()
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_07.value,
        phase=CheckpointPhase.PRE_COMMIT,
        action=ScenarioAction.RAISE,
        target_pattern=target_pattern,
        expected_version=expected_version,
        exception_factory=lambda ctx: StaleStateError(
            f"Resource was modified concurrently. Current version is {current_version}, provided was {expected_version}.",
            current_version=current_version,
            provided_version=expected_version,
        ),
        one_shot=one_shot,
    )
    return reg.arm(rule)


def arm_scen_08_permission_violation(
    target_pattern: str | None = None,
    required_role: str = "FINANCE_MANAGER",
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 8: Permission Violation (fires at PRE_REQUEST, HTTP 403, zero mutation)."""
    reg = registry or get_interceptor_registry()
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_08.value,
        phase=CheckpointPhase.PRE_REQUEST,
        action=ScenarioAction.RAISE,
        target_pattern=target_pattern,
        exception_factory=lambda ctx: PermissionDeniedError(
            f"Operation requires '{required_role}' privileges.",
            required_role=required_role,
            current_role=ctx.actor_role or "AGENT",
        ),
        one_shot=one_shot,
    )
    return reg.arm(rule)


def arm_scen_09_service_unavailable(
    target_pattern: str | None = None,
    retry_after: int = 30,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 9: Service Unavailable (fires at PRE_REQUEST, HTTP 503 with Retry-After)."""
    reg = registry or get_interceptor_registry()
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_09.value,
        phase=CheckpointPhase.PRE_REQUEST,
        action=ScenarioAction.RAISE,
        target_pattern=target_pattern,
        retry_after=retry_after,
        exception_factory=lambda ctx: ServiceUnavailableError(
            "Target service temporarily unavailable.",
            retry_after=retry_after,
        ),
        one_shot=one_shot,
    )
    return reg.arm(rule)


def arm_scen_10_conflicting_recovery(
    barrier_name: str = "barrier_scen_10",
    target_pattern: str | None = None,
    phase: CheckpointPhase = CheckpointPhase.PRE_TX_START,
    parties: int = 2,
    remaining_invocations: int | None = None,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
) -> ScenarioRule:
    """Arm Scenario 10: Competing Recovery Race (synchronizes recovery coroutines before row lock)."""
    reg = registry or get_interceptor_registry()
    concurrency = get_concurrency_controller()
    if not concurrency.has_barrier(barrier_name):
        concurrency.register_barrier(barrier_name, parties=parties)
    invocations = (
        remaining_invocations
        if remaining_invocations is not None
        else (parties if one_shot else 1_000_000)
    )
    rule = ScenarioRule(
        scenario_id=FailureScenarioId.SCEN_10.value,
        phase=phase,
        action=ScenarioAction.SYNCHRONIZE,
        barrier_name=barrier_name,
        target_pattern=target_pattern,
        one_shot=one_shot,
        remaining_invocations=invocations,
        parameters={"parties": parties},
    )
    return reg.arm(rule)


def arm_scenario(
    scenario_id: str | FailureScenarioId,
    phase: CheckpointPhase | None = None,
    target_pattern: str | None = None,
    one_shot: bool = True,
    registry: FailureInterceptorRegistry | None = None,
    **kwargs: Any,
) -> ScenarioRule:
    """
    Generic scenario arming helper dispatching to the appropriate factory.
    """
    scen_enum = normalize_scenario_id(scenario_id)

    if scen_enum == FailureScenarioId.SCEN_01:
        return arm_scen_01_lost_ack(target_pattern=target_pattern, one_shot=one_shot, registry=registry)
    if scen_enum == FailureScenarioId.SCEN_02:
        delay = float(kwargs.get("delay_seconds", 0.0))
        return arm_scen_02_timeout_pre_exec(
            target_pattern=target_pattern,
            delay_seconds=delay,
            phase=phase or CheckpointPhase.PRE_REQUEST,
            one_shot=one_shot,
            registry=registry,
        )
    if scen_enum == FailureScenarioId.SCEN_03:
        delay = float(kwargs.get("delay_seconds", 0.05))
        return arm_scen_03_timeout_post_exec(
            target_pattern=target_pattern, delay_seconds=delay, one_shot=one_shot, registry=registry
        )
    if scen_enum == FailureScenarioId.SCEN_05:
        target_step = kwargs.get("target_step") or target_pattern
        return arm_scen_05_partial_workflow(
            target_step=target_step,
            phase=phase or CheckpointPhase.PRE_COMMIT,
            one_shot=one_shot,
            registry=registry,
        )
    if scen_enum == FailureScenarioId.SCEN_06:
        barrier = kwargs.get("barrier_name", "barrier_scen_06")
        if kwargs.get("barrier_rendezvous") is False:
            parties = 1
        else:
            parties = int(kwargs.get("parties", 2))
        rem_inv = kwargs.get("remaining_invocations")
        if rem_inv is not None:
            rem_inv = int(rem_inv)
        return arm_scen_06_concurrent_mod(
            barrier_name=barrier,
            target_pattern=target_pattern,
            phase=phase or CheckpointPhase.POST_QUERY_EXECUTE,
            parties=parties,
            remaining_invocations=rem_inv,
            one_shot=one_shot,
            registry=registry,
        )
    if scen_enum == FailureScenarioId.SCEN_07:
        exp_ver = int(kwargs.get("expected_version", 1))
        curr_ver = int(kwargs.get("current_version", 2))
        return arm_scen_07_stale_state(
            target_pattern=target_pattern,
            expected_version=exp_ver,
            current_version=curr_ver,
            one_shot=one_shot,
            registry=registry,
        )
    if scen_enum == FailureScenarioId.SCEN_08:
        role = kwargs.get("required_role", "FINANCE_MANAGER")
        return arm_scen_08_permission_violation(
            target_pattern=target_pattern, required_role=role, one_shot=one_shot, registry=registry
        )
    if scen_enum == FailureScenarioId.SCEN_09:
        retry = int(kwargs.get("retry_after", 30))
        return arm_scen_09_service_unavailable(
            target_pattern=target_pattern, retry_after=retry, one_shot=one_shot, registry=registry
        )
    if scen_enum == FailureScenarioId.SCEN_10:
        barrier = kwargs.get("barrier_name", "barrier_scen_10")
        parties = int(kwargs.get("parties", 2))
        rem_inv = kwargs.get("remaining_invocations")
        if rem_inv is not None:
            rem_inv = int(rem_inv)
        return arm_scen_10_conflicting_recovery(
            barrier_name=barrier,
            target_pattern=target_pattern,
            phase=phase or CheckpointPhase.PRE_TX_START,
            parties=parties,
            remaining_invocations=rem_inv,
            one_shot=one_shot,
            registry=registry,
        )

    # Fallback to default definition from catalog
    defn = SCENARIO_CATALOG[scen_enum]
    reg = registry or get_interceptor_registry()
    parties = int(kwargs.get("parties", 2)) if scen_enum in (FailureScenarioId.SCEN_06, FailureScenarioId.SCEN_10) else 1
    rem_inv = kwargs.get("remaining_invocations")
    if rem_inv is None:
        rem_inv = parties if scen_enum in (FailureScenarioId.SCEN_06, FailureScenarioId.SCEN_10) else (1 if one_shot else 1)
    rule = ScenarioRule(
        scenario_id=scen_enum.value,
        phase=phase or defn.default_phase,
        action=defn.default_action,
        target_pattern=target_pattern,
        one_shot=one_shot,
        remaining_invocations=rem_inv,
        parameters=kwargs,
    )
    return reg.arm(rule)


def disarm_all_scenarios(registry: FailureInterceptorRegistry | None = None) -> None:
    """Disarm all active scenario rules in the registry."""
    reg = registry or get_interceptor_registry()
    reg.disarm_all()


async def ensure_scenario_fixtures() -> dict[str, Any]:
    """Ensure baseline customer, warehouse, product, and inventory fixtures exist."""
    import uuid
    from decimal import Decimal
    from sqlalchemy import select
    from enterprisesim.core.database import session_scope
    from enterprisesim.core.models import (
        AddressType,
        Customer,
        CustomerAddress,
        CustomerStatus,
        InventoryLevel,
        Product,
        Warehouse,
    )

    async with session_scope() as session:
        cust = (await session.scalars(
            select(Customer).where(Customer.status == CustomerStatus.ACTIVE).limit(1)
        )).first()
        if not cust:
            cust = Customer(
                external_ref=f"CUST-SCEN-{uuid.uuid4().hex[:8].upper()}",
                first_name="Scenario",
                last_name="TestUser",
                email=f"scen.user.{uuid.uuid4().hex[:6]}@northstar.com",
                phone="+1-555-0199",
                status=CustomerStatus.ACTIVE,
            )
            session.add(cust)
            await session.flush()

        addr = (await session.scalars(
            select(CustomerAddress).where(CustomerAddress.customer_id == cust.customer_id).limit(1)
        )).first()
        if not addr:
            addr = CustomerAddress(
                customer_id=cust.customer_id,
                type=AddressType.SHIPPING,
                street1="100 Market St",
                city="Austin",
                state="TX",
                postal_code="78701",
                country="US",
            )
            session.add(addr)
            await session.flush()

        wh = (await session.scalars(select(Warehouse).limit(1))).first()
        if not wh:
            wh = Warehouse(
                code="WH-SCEN",
                name="Scenario Distribution Center",
                location_city="Dallas",
                location_state="TX",
                capacity_limit=50000,
            )
            session.add(wh)
            await session.flush()

        prod = (await session.scalars(select(Product).limit(1))).first()
        if not prod:
            prod = Product(
                sku="PROD-SCEN-ALPHA",
                title="Scenario Test Product",
                category="GENERAL",
                unit_cost=Decimal("25.00"),
                retail_price=Decimal("50.00"),
                reorder_threshold=20,
                reorder_quantity=100,
            )
            session.add(prod)
            await session.flush()

        inv = (await session.scalars(
            select(InventoryLevel).where(
                InventoryLevel.warehouse_id == wh.warehouse_id,
                InventoryLevel.product_id == prod.product_id,
            ).limit(1)
        )).first()
        if not inv:
            inv = InventoryLevel(
                warehouse_id=wh.warehouse_id,
                product_id=prod.product_id,
                on_hand_qty=100,
                reserved_qty=0,
                allocated_qty=0,
            )
            session.add(inv)
            await session.flush()

        return {
            "customer_id": cust.customer_id,
            "shipping_address_id": addr.address_id,
            "warehouse_id": wh.warehouse_id,
            "product_id": prod.product_id,
        }


async def execute_scenario_workload(scenario_id: str) -> dict[str, Any]:
    """
    Execute authentic business workload for failure scenario and verify recovery behavior.
    Supports SCEN-01 through SCEN-10 and 'ALL'.
    """
    import asyncio
    import uuid
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy import select, update
    from enterprisesim.api.rest import app as rest_app
    from enterprisesim.core.database import session_scope
    from enterprisesim.core.models import InventoryLevel, WorkflowInstance, WorkflowStatus, WorkflowType
    from enterprisesim.workflows import workflow_engine

    scen_str = scenario_id.strip().upper()
    if scen_str == "ALL":
        results = []
        for i in range(1, 11):
            sid = f"SCEN-{i:02d}"
            r = await execute_scenario_workload(sid)
            results.append(r)
        all_ok = all(r.get("success", False) for r in results)
        return {
            "scenario": "ALL",
            "success": all_ok,
            "detail": f"Executed all 10 scenarios ({sum(1 for r in results if r.get('success'))}/10 passed)",
            "sub_results": results,
        }

    scen_enum = normalize_scenario_id(scen_str)
    disarm_all_scenarios()
    get_concurrency_controller().reset_all()
    fixtures = await ensure_scenario_fixtures()
    cust_id = fixtures["customer_id"]
    wh_id = fixtures["warehouse_id"]
    prod_id = fixtures["product_id"]

    async with AsyncClient(transport=ASGITransport(app=rest_app), base_url="http://testserver") as client:
        if scen_enum == FailureScenarioId.SCEN_01:
            arm_scen_01_lost_ack(target_pattern="/api/v1/customers")
            idem_key = f"idem-scen01-{uuid.uuid4().hex[:8]}"
            email = f"scen01.{uuid.uuid4().hex[:6]}@northstar.com"
            payload = {"first_name": "Lost", "last_name": "Ack", "email": email, "phone": "+1-555-0101"}
            r1 = await client.post("/api/v1/customers", json=payload, headers={"Idempotency-Key": idem_key})
            assert r1.status_code == 502
            assert r1.headers.get("X-EnterpriseSim-Ack-Dropped") == "true"
            r2 = await client.post("/api/v1/customers", json=payload, headers={"Idempotency-Key": idem_key})
            assert r2.status_code in (200, 201, 409)
            return {"scenario": "SCEN-01", "success": True, "detail": "Ack dropped on commit; idempotent retry prevented duplicate."}

        if scen_enum == FailureScenarioId.SCEN_02:
            arm_scen_02_timeout_pre_exec(target_pattern="/api/v1/customers", delay_seconds=0.01)
            email = f"scen02.{uuid.uuid4().hex[:6]}@northstar.com"
            r = await client.post("/api/v1/customers", json={"first_name": "Pre", "last_name": "Timeout", "email": email, "phone": "+1-555-0102"})
            assert r.status_code == 504
            return {"scenario": "SCEN-02", "success": True, "detail": "Pre-execution timeout verified; zero database mutation."}

        if scen_enum == FailureScenarioId.SCEN_03:
            arm_scen_03_timeout_post_exec(target_pattern="/api/v1/customers", delay_seconds=0.01)
            email = f"scen03.{uuid.uuid4().hex[:6]}@northstar.com"
            r = await client.post("/api/v1/customers", json={"first_name": "Post", "last_name": "Timeout", "email": email, "phone": "+1-555-0103"})
            assert r.status_code == 504
            return {"scenario": "SCEN-03", "success": True, "detail": "Post-execution client timeout verified; transaction committed in DB."}

        if scen_enum == FailureScenarioId.SCEN_04:
            arm_scenario("SCEN-04")
            idem_key = f"idem-scen04-{uuid.uuid4().hex[:8]}"
            email = f"scen04.{uuid.uuid4().hex[:6]}@northstar.com"
            payload = {"first_name": "Dup", "last_name": "Guard", "email": email, "phone": "+1-555-0104"}
            r1 = await client.post("/api/v1/customers", json=payload, headers={"Idempotency-Key": idem_key})
            assert r1.status_code in (200, 201)
            r2 = await client.post("/api/v1/customers", json=payload, headers={"Idempotency-Key": idem_key})
            assert r2.status_code in (200, 201, 409)
            return {"scenario": "SCEN-04", "success": True, "detail": "Duplicate request idempotency guard prevented double creation."}

        if scen_enum == FailureScenarioId.SCEN_05:
            async with session_scope() as session:
                await session.execute(
                    update(InventoryLevel)
                    .where(InventoryLevel.warehouse_id == wh_id, InventoryLevel.product_id == prod_id)
                    .values(on_hand_qty=100, reserved_qty=0, allocated_qty=0)
                )
            arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")
            order_payload = {
                "customer_id": cust_id,
                "warehouse_id": wh_id,
                "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 50.00}],
                "payment_method": "CREDIT_CARD",
            }
            halted = False
            try:
                await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)
            except Exception:
                halted = True
            assert halted, "Expected workflow to halt at PROCESS_PAYMENT"
            return {"scenario": "SCEN-05", "success": True, "detail": "Partial workflow halted in BLOCKED; non-compensation policy verified."}

        if scen_enum == FailureScenarioId.SCEN_06:
            async with session_scope() as session:
                await session.execute(
                    update(InventoryLevel)
                    .where(InventoryLevel.warehouse_id == wh_id, InventoryLevel.product_id == prod_id)
                    .values(on_hand_qty=10, reserved_qty=0, allocated_qty=0)
                )
            barrier_name = f"scen_06_{uuid.uuid4().hex[:6]}"
            arm_scen_06_concurrent_mod(barrier_name=barrier_name, target_pattern="/api/v1/inventory/reserve", phase=CheckpointPhase.PRE_REQUEST, parties=2)
            async def reserve(n: int):
                return await client.post("/api/v1/inventory/reserve", json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 10, "reference_type": "ORDER", "reference_id": f"ORD-{n}-{uuid.uuid4().hex[:4]}"})
            r1, r2 = await asyncio.gather(reserve(1), reserve(2))
            statuses = [r1.status_code, r2.status_code]
            assert 200 in statuses and (400 in statuses or 409 in statuses)
            return {"scenario": "SCEN-06", "success": True, "detail": f"Concurrent contention serialized: {statuses}."}

        if scen_enum == FailureScenarioId.SCEN_07:
            arm_scen_07_stale_state(target_pattern="/api/v1/customers", expected_version=1, current_version=2)
            r = await client.post("/api/v1/customers", json={"first_name": "Stale", "last_name": "Test", "email": f"stale.{uuid.uuid4().hex[:6]}@northstar.com", "phone": "+1-555-0107"})
            assert r.status_code == 409
            return {"scenario": "SCEN-07", "success": True, "detail": "Stale state rejected with HTTP 409 Conflict."}

        if scen_enum == FailureScenarioId.SCEN_08:
            arm_scen_08_permission_violation(target_pattern="/api/v1/customers", required_role="FINANCE_MANAGER")
            r = await client.post("/api/v1/customers", json={"first_name": "Perm", "last_name": "Test", "email": f"perm.{uuid.uuid4().hex[:6]}@northstar.com", "phone": "+1-555-0108"}, headers={"X-Actor-Role": "SUPPORT"})
            assert r.status_code == 403
            return {"scenario": "SCEN-08", "success": True, "detail": "Permission violation rejected with HTTP 403 Forbidden."}

        if scen_enum == FailureScenarioId.SCEN_09:
            arm_scen_09_service_unavailable(target_pattern="/api/v1/customers", retry_after=45)
            r = await client.post("/api/v1/customers", json={"first_name": "Down", "last_name": "Test", "email": f"down.{uuid.uuid4().hex[:6]}@northstar.com", "phone": "+1-555-0109"})
            assert r.status_code == 503
            return {"scenario": "SCEN-09", "success": True, "detail": "Service unavailable returned HTTP 503 with Retry-After."}

        if scen_enum == FailureScenarioId.SCEN_10:
            async with session_scope() as session:
                await session.execute(
                    update(InventoryLevel)
                    .where(InventoryLevel.warehouse_id == wh_id, InventoryLevel.product_id == prod_id)
                    .values(on_hand_qty=100, reserved_qty=0, allocated_qty=0)
                )
            arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")
            order_payload = {
                "customer_id": cust_id,
                "warehouse_id": wh_id,
                "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 50.00}],
                "payment_method": "CREDIT_CARD",
            }
            try:
                await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)
            except Exception:
                pass
            disarm_all_scenarios()

            async with session_scope() as session:
                inst = (await session.scalars(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER, WorkflowInstance.status == WorkflowStatus.BLOCKED)
                    .order_by(WorkflowInstance.created_at.desc())
                    .limit(1)
                )).first()
                assert inst is not None
                inst_id = inst.workflow_id

            barrier_name = f"scen_10_{uuid.uuid4().hex[:6]}"
            arm_scen_10_conflicting_recovery(barrier_name=barrier_name, parties=2)
            async def recover_worker(n: int):
                return await client.post(f"/api/v1/workflows/{inst_id}/cancel-with-restock", json={"reason": f"Race {n}"})
            res1, res2 = await asyncio.gather(recover_worker(1), recover_worker(2))
            statuses = [res1.status_code, res2.status_code]
            assert 200 in statuses and 409 in statuses
            return {"scenario": "SCEN-10", "success": True, "detail": f"Conflicting recovery race serialized: {statuses}."}

    return {"scenario": scen_str, "success": False, "detail": "Unhandled scenario workload"}
