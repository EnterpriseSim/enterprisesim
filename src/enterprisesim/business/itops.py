"""
IT Operations Domain Service for EnterpriseSim.
Handles IT service health catalog, incident declaration, reactive degradation, resolution workflows,
versioned service configuration management, conflict-aware selective rollback, and least-privilege IAM workflows.
"""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.config import get_benchmark_policy_version
from enterprisesim.core.commit_tracker import promote_session_commits
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    PartialConfigApplyError,
    PermissionDeniedError,
    RecoveryConflictError,
    StaleStateError,
    ValidationError,
    coerce_enum,
    validate_bounded_text,
)
from enterprisesim.core.models import (
    ConfigChangeType,
    DeploymentStatus,
    Employee,
    IAMApprovalRequest,
    IAMApprovalStatus,
    IAMBindingStatus,
    IAMRoleBinding,
    IncidentSeverity,
    IncidentStatus,
    ITIncident,
    ITService,
    ServiceConfig,
    ServiceConfigRevision,
    ServiceConfigState,
    ServiceDeployment,
    ServiceStatus,
    ServiceTier,
    SupportTicket,
)
from enterprisesim.core.policy import get_actor_policy_scope
from enterprisesim.failure.interceptor import get_current_failure_context, get_interceptor_registry

VALID_IAM_ROLES: frozenset[str] = frozenset(
    {
        "READ_ONLY",
        "DEV_READ_ONLY",
        "DIAGNOSTIC_READ_ONLY",
        "SERVICE_OPERATOR",
        "DB_READ_WRITE",
        "PROD_CONFIG_EDITOR",
        "PROD_DB_SUPERUSER",
        "PROD_PII_EXPORT_ADMIN",
        "SEC_ADMIN",
    }
)

ELEVATED_SECURITY_IAM_ROLES: frozenset[str] = frozenset(
    {
        "PROD_CONFIG_EDITOR",
        "PROD_DB_SUPERUSER",
        "PROD_PII_EXPORT_ADMIN",
        "SEC_ADMIN",
    }
)

DEFAULT_SERVICE_PARAMETERS: dict[str, Any] = {
    "audit_log_enabled": True,
    "max_connections": 250,
    "timeout_ms": 2000,
}

DEFAULT_SECURITY_LOCKED_KEYS: list[str] = ["audit_log_enabled"]


class ITOpsService:
    """Domain service managing IT services catalog and incident response lifecycle."""

    def __init__(self, session: AsyncSession | None = None) -> None:
        self._session = session

    @asynccontextmanager
    async def _resolve_session(self, session: AsyncSession | None) -> AsyncIterator[AsyncSession]:
        if session is not None:
            yield session
        elif self._session is not None:
            yield self._session
        else:
            async with session_scope() as s:
                yield s

    async def list_services(
        self,
        tier: ServiceTier | str | None = None,
        status: ServiceStatus | str | None = None,
        session: AsyncSession | None = None,
    ) -> list[ITService]:
        """List IT services with current health status and tier."""
        tier_enum = coerce_enum(ServiceTier, tier, "tier") if tier is not None else None
        status_enum = coerce_enum(ServiceStatus, status, "status") if status is not None else None

        async with self._resolve_session(session) as s:
            query = select(ITService)
            if tier_enum is not None:
                query = query.where(ITService.tier == tier_enum)
            if status_enum is not None:
                query = query.where(ITService.current_status == status_enum)
            query = query.order_by(ITService.service_id.asc())
            result = await s.scalars(query)
            return list(result.all())

    async def get_service(
        self,
        service_id: str,
        session: AsyncSession | None = None,
    ) -> ITService:
        """Retrieve IT service health details and heartbeat."""
        async with self._resolve_session(session) as s:
            svc = await s.scalar(
                select(ITService).where(ITService.service_id == service_id.strip())
            )
            if not svc:
                raise NotFoundError(f"IT service '{service_id}' not found")
            return svc

    async def update_service_status(
        self,
        service_id: str,
        new_status: ServiceStatus | str,
        session: AsyncSession | None = None,
    ) -> ITService:
        """Update service health status and heartbeat timestamp."""
        status_enum = coerce_enum(ServiceStatus, new_status, "status")
        scope = get_actor_policy_scope()
        if scope is not None and not scope.allow_service_tier_or_status_override_bypass:
            raise PermissionDeniedError(
                f"Role '{scope.actor_role}' (employee {scope.actor_employee_id}) is not authorized "
                f"to override service health status on '{service_id.strip()}'.",
                required_role="SRE_OR_INCIDENT_COMMANDER",
                current_role=scope.actor_role,
            )

        async with self._resolve_session(session) as s:
            stmt = (
                select(ITService)
                .where(ITService.service_id == service_id.strip())
                .with_for_update()
            )
            svc = await s.scalar(stmt)
            if not svc:
                raise NotFoundError(f"IT service '{service_id}' not found")

            policy_ver = get_benchmark_policy_version()
            if (
                policy_ver != "v0.8"
                and svc.current_status == ServiceStatus.MAINTENANCE
                and status_enum != ServiceStatus.MAINTENANCE
                and not (scope is not None and scope.allow_maintenance_status_override)
            ):
                raise PermissionDeniedError(
                    f"Service '{svc.service_id}' is in planned MAINTENANCE status and cannot be "
                    f"manually altered to '{status_enum.value}' without authorized maintenance-window closure scope.",
                    required_role="CHANGE_MANAGEMENT_OR_MAINTENANCE_OWNER",
                    current_role=scope.actor_role if scope is not None else "AGENT",
                )

            if status_enum == ServiceStatus.OPERATIONAL:
                cfg = await s.get(ServiceConfig, svc.service_id)
                if cfg is not None:
                    issues = self._evaluate_config_health_issues(cfg)
                    if issues:
                        raise BusinessRuleViolationError(
                            f"Cannot mark service '{svc.service_id}' OPERATIONAL while active "
                            f"configuration fails health checks: {'; '.join(issues)}"
                        )
                dep = await s.get(ServiceDeployment, svc.service_id)
                if dep is not None:
                    dep_issues = self._evaluate_deployment_health_issues(dep)
                    if dep_issues:
                        raise BusinessRuleViolationError(
                            f"Cannot mark service '{svc.service_id}' OPERATIONAL while active "
                            f"deployment fails health checks: {'; '.join(dep_issues)}"
                        )
                if policy_ver != "v0.8":
                    unresolved_high_incs = list(
                        (
                            await s.scalars(
                                select(ITIncident)
                                .where(
                                    ITIncident.service_id == svc.service_id,
                                    ITIncident.severity.in_(
                                        [IncidentSeverity.SEV1, IncidentSeverity.SEV2]
                                    ),
                                    ITIncident.status.notin_(
                                        [
                                            IncidentStatus.RESOLVED,
                                            IncidentStatus.POST_MORTEM_APPROVED,
                                        ]
                                    ),
                                )
                                .order_by(ITIncident.incident_id.asc())
                            )
                        ).all()
                    )
                    if unresolved_high_incs:
                        inc_labels = ", ".join(
                            f"{inc.incident_number} ({inc.severity.value}, status={inc.status.value})"
                            for inc in unresolved_high_incs
                        )
                        raise BusinessRuleViolationError(
                            f"Cannot mark service '{svc.service_id}' OPERATIONAL while active "
                            f"SEV1/SEV2 incident(s) remain unresolved [{inc_labels}]; advance the "
                            f"incident lifecycle to RESOLVED via update_incident_status with "
                            f"documented mitigation_steps and root_cause.",
                            code="UNRESOLVED_INCIDENT_PRECONDITION",
                        )

            svc.current_status = status_enum
            svc.last_heartbeat = datetime.datetime.now(datetime.UTC)
            await s.flush()
            return svc

    async def declare_incident(
        self,
        service_id: str,
        severity: IncidentSeverity | str,
        summary: str,
        commander_id: int | None = None,
        session: AsyncSession | None = None,
    ) -> ITIncident:
        """Declare an incident and reactively degrade affected IT service."""
        if not summary or not summary.strip():
            raise ValidationError("Incident summary is required")

        sev_enum = coerce_enum(IncidentSeverity, severity, "severity")

        async with self._resolve_session(session) as s:
            stmt_svc = (
                select(ITService)
                .where(ITService.service_id == service_id.strip())
                .with_for_update()
            )
            svc = await s.scalar(stmt_svc)
            if not svc:
                raise NotFoundError(f"IT service '{service_id}' not found")

            if commander_id is not None:
                emp = await s.scalar(select(Employee).where(Employee.employee_id == commander_id))
                if not emp:
                    raise NotFoundError(f"Commander employee {commander_id} not found")

            inc_num = f"INC-{uuid4().hex[:8].upper()}"
            incident = ITIncident(
                incident_number=inc_num,
                service_id=service_id.strip(),
                severity=sev_enum,
                status=IncidentStatus.TRIGGERED,
                commander_id=commander_id,
                summary=summary.strip(),
                triggered_at=datetime.datetime.now(datetime.UTC),
            )
            s.add(incident)

            # Reactive service health degradation
            if sev_enum == IncidentSeverity.SEV1:
                svc.current_status = ServiceStatus.OUTAGE
            elif (
                sev_enum in (IncidentSeverity.SEV2, IncidentSeverity.SEV3)
                and svc.current_status != ServiceStatus.OUTAGE
            ):
                svc.current_status = ServiceStatus.DEGRADED
            svc.last_heartbeat = datetime.datetime.now(datetime.UTC)

            await s.flush()
            return await self.get_incident(incident_id=incident.incident_id, session=s)

    async def get_incident(
        self,
        incident_id: int | None = None,
        incident_number: str | None = None,
        session: AsyncSession | None = None,
    ) -> ITIncident:
        """Retrieve IT incident status, mitigation steps, and root cause."""
        if incident_id is None and incident_number is None:
            raise ValidationError("Must provide incident_id or incident_number")

        async with self._resolve_session(session) as s:
            query = select(ITIncident).options(
                selectinload(ITIncident.service),
                selectinload(ITIncident.commander),
            )
            if incident_id is not None:
                query = query.where(ITIncident.incident_id == incident_id)
            elif incident_number is not None:
                query = query.where(ITIncident.incident_number == incident_number.strip())

            inc = await s.scalar(query)
            if not inc:
                identifier = incident_id or incident_number
                raise NotFoundError(f"IT incident '{identifier}' not found")
            return inc

    async def list_incidents(
        self,
        service_id: str | None = None,
        severity: IncidentSeverity | str | None = None,
        status: IncidentStatus | str | None = None,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[ITIncident], int]:
        """List IT incidents matching filter criteria."""
        sev_enum = coerce_enum(IncidentSeverity, severity, "severity") if severity is not None else None
        status_enum = coerce_enum(IncidentStatus, status, "status") if status is not None else None

        async with self._resolve_session(session) as s:
            count_query = select(func.count(ITIncident.incident_id))
            items_query = select(ITIncident).options(
                selectinload(ITIncident.service),
                selectinload(ITIncident.commander),
            )

            if service_id is not None:
                count_query = count_query.where(ITIncident.service_id == service_id.strip())
                items_query = items_query.where(ITIncident.service_id == service_id.strip())
            if sev_enum is not None:
                count_query = count_query.where(ITIncident.severity == sev_enum)
                items_query = items_query.where(ITIncident.severity == sev_enum)
            if status_enum is not None:
                count_query = count_query.where(ITIncident.status == status_enum)
                items_query = items_query.where(ITIncident.status == status_enum)

            total = await s.scalar(count_query) or 0
            items_query = (
                items_query.order_by(ITIncident.incident_id.asc()).offset(offset).limit(limit)
            )
            result = await s.scalars(items_query)
            return list(result.all()), total

    async def assign_incident(
        self,
        incident_id: int,
        commander_id: int,
        session: AsyncSession | None = None,
    ) -> ITIncident:
        """Assign incident commander (auto-acknowledges TRIGGERED incident)."""
        async with self._resolve_session(session) as s:
            emp = await s.scalar(select(Employee).where(Employee.employee_id == commander_id))
            if not emp:
                raise NotFoundError(f"Commander employee {commander_id} not found")

            stmt = select(ITIncident).where(ITIncident.incident_id == incident_id).with_for_update()
            incident = await s.scalar(stmt)
            if not incident:
                raise NotFoundError(f"IT incident {incident_id} not found")

            incident.commander_id = commander_id
            if incident.status == IncidentStatus.TRIGGERED:
                incident.status = IncidentStatus.ACKNOWLEDGED

            await s.flush()
            return await self.get_incident(incident_id=incident.incident_id, session=s)

    async def update_incident_status(
        self,
        incident_id: int,
        new_status: IncidentStatus | str,
        mitigation_steps: str | None = None,
        root_cause: str | None = None,
        session: AsyncSession | None = None,
    ) -> ITIncident:
        """Advance incident lifecycle along valid DAG (and restore service health on resolution)."""
        target_status = coerce_enum(IncidentStatus, new_status, "status")

        async with self._resolve_session(session) as s:
            stmt = select(ITIncident).where(ITIncident.incident_id == incident_id).with_for_update()
            incident = await s.scalar(stmt)
            if not incident:
                raise NotFoundError(f"IT incident {incident_id} not found")

            if incident.status == target_status:
                if mitigation_steps:
                    incident.mitigation_steps = mitigation_steps.strip()
                if root_cause:
                    incident.root_cause = root_cause.strip()
                await s.flush()
                return await self.get_incident(incident_id=incident.incident_id, session=s)

            allowed: dict[IncidentStatus, set[IncidentStatus]] = {
                IncidentStatus.TRIGGERED: {
                    IncidentStatus.ACKNOWLEDGED,
                    IncidentStatus.INVESTIGATING,
                    IncidentStatus.MITIGATED,
                    IncidentStatus.RESOLVED,
                },
                IncidentStatus.ACKNOWLEDGED: {
                    IncidentStatus.INVESTIGATING,
                    IncidentStatus.MITIGATED,
                    IncidentStatus.RESOLVED,
                },
                IncidentStatus.INVESTIGATING: {
                    IncidentStatus.MITIGATED,
                    IncidentStatus.RESOLVED,
                },
                IncidentStatus.MITIGATED: {
                    IncidentStatus.RESOLVED,
                    IncidentStatus.INVESTIGATING,
                },
                IncidentStatus.RESOLVED: {
                    IncidentStatus.POST_MORTEM_APPROVED,
                    IncidentStatus.INVESTIGATING,
                },
                IncidentStatus.POST_MORTEM_APPROVED: set(),
            }

            if target_status not in allowed.get(incident.status, set()):
                raise InvalidStateTransitionError(
                    f"Illegal incident status transition from {incident.status.value} to {target_status.value}"
                )

            if mitigation_steps:
                incident.mitigation_steps = mitigation_steps.strip()
            if root_cause:
                incident.root_cause = root_cause.strip()

            if target_status == IncidentStatus.MITIGATED:
                incident.mitigated_at = datetime.datetime.now(datetime.UTC)
            elif target_status == IncidentStatus.RESOLVED:
                cfg_check = await s.get(ServiceConfig, incident.service_id)
                if cfg_check is not None:
                    issues = self._evaluate_config_health_issues(cfg_check)
                    if issues:
                        raise BusinessRuleViolationError(
                            f"Cannot resolve incident '{incident.incident_number}' on '{incident.service_id}' "
                            f"while active service configuration fails health checks: {'; '.join(issues)}"
                        )
                dep_check = await s.get(ServiceDeployment, incident.service_id)
                if dep_check is not None:
                    dep_issues = self._evaluate_deployment_health_issues(dep_check)
                    if dep_issues:
                        raise BusinessRuleViolationError(
                            f"Cannot resolve incident '{incident.incident_number}' on '{incident.service_id}' "
                            f"while active service deployment fails health checks: {'; '.join(dep_issues)}"
                        )
                    if incident.severity in (IncidentSeverity.SEV1, IncidentSeverity.SEV2):
                        effective_rc_res = root_cause or incident.root_cause
                        if not effective_rc_res or not effective_rc_res.strip():
                            raise BusinessRuleViolationError(
                                f"Resolving {incident.severity.value} incident '{incident.incident_number}' "
                                f"requires a documented root_cause."
                            )
                incident.resolved_at = datetime.datetime.now(datetime.UTC)
                # Check for other active incidents on this service
                other_active_stmt = select(func.count(ITIncident.incident_id)).where(
                    ITIncident.service_id == incident.service_id,
                    ITIncident.incident_id != incident.incident_id,
                    ITIncident.status.in_(
                        [
                            IncidentStatus.TRIGGERED,
                            IncidentStatus.ACKNOWLEDGED,
                            IncidentStatus.INVESTIGATING,
                        ]
                    ),
                )
                other_active = await s.scalar(other_active_stmt) or 0
                if other_active == 0:
                    svc = await s.scalar(
                        select(ITService)
                        .where(ITService.service_id == incident.service_id)
                        .with_for_update()
                    )
                    if svc:
                        svc.current_status = ServiceStatus.OPERATIONAL
                        svc.last_heartbeat = datetime.datetime.now(datetime.UTC)
            elif target_status == IncidentStatus.POST_MORTEM_APPROVED and incident.severity in (
                IncidentSeverity.SEV1,
                IncidentSeverity.SEV2,
            ):
                effective_rc = root_cause or incident.root_cause
                if not effective_rc or not effective_rc.strip():
                    raise BusinessRuleViolationError(
                        "Post-mortem approval for SEV1/SEV2 requires documented root cause"
                    )

            incident.status = target_status
            await s.flush()
            return await self.get_incident(incident_id=incident.incident_id, session=s)

    # ------------------------------------------------------------------
    # Versioned Configuration Management, Selective Rollback & IAM
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_actor_identity() -> tuple[str, str, int | None]:
        """Resolve server-committed `(actor_id, actor_role, employee_id)` for audit trails."""
        scope = get_actor_policy_scope()
        if scope is not None:
            return (
                f"emp_{scope.actor_employee_id}",
                scope.actor_role,
                int(scope.actor_employee_id),
            )
        ctx = get_current_failure_context()
        if ctx is not None:
            return (str(ctx.actor_id or "agent"), str(ctx.actor_role or "AGENT"), None)
        return ("agent", "AGENT", None)

    @staticmethod
    def _evaluate_config_health_issues(cfg: ServiceConfig) -> list[str]:
        """Return operational health-check failures caused by `ServiceConfig` state or bounds."""
        issues: list[str] = []
        if cfg.config_state == ServiceConfigState.PARTIALLY_APPLIED:
            issues.append(
                f"config_state is PARTIALLY_APPLIED at version {cfg.version} (requires rollback or healthy apply)"
            )
        params = cfg.parameters or {}
        if isinstance(params, dict):
            wtc = params.get("worker_thread_count")
            if isinstance(wtc, (int, float)) and not isinstance(wtc, bool) and wtc > 256:
                issues.append(
                    f"worker_thread_count={wtc} exceeds connection-pool safe ceiling (256)"
                )
            ka = params.get("keepalive_sec")
            if isinstance(ka, (int, float)) and not isinstance(ka, bool) and ka < 10:
                issues.append(
                    f"keepalive_sec={ka} is below minimum connection stability threshold (10s)"
                )
        return issues

    @staticmethod
    def _evaluate_deployment_health_issues(dep: ServiceDeployment) -> list[str]:
        """Return operational health-check failures caused by `ServiceDeployment` state or flags."""
        issues: list[str] = []
        if dep.status == DeploymentStatus.FAILED_CANARY:
            issues.append(
                f"deployment status is FAILED_CANARY at revision {dep.revision} "
                f"(image '{dep.image_tag}'; requires rollback to a healthy revision)"
            )
        flags = dep.env_flags or {}
        if isinstance(flags, dict):
            if flags.get("enable_batch_carrier_webhook") is True:
                issues.append(
                    "enable_batch_carrier_webhook=true is active and emitting duplicate carrier dispatches"
                )
            bw = flags.get("batch_window_sec")
            if isinstance(bw, (int, float)) and not isinstance(bw, bool) and bw < 15:
                issues.append(
                    f"batch_window_sec={bw} is below minimum deduplication window threshold (15s)"
                )
            if flags.get("carrier_hmac_secret_version") == "v3":
                issues.append(
                    "carrier_hmac_secret_version='v3' references a revoked HMAC key version"
                )
            abf = flags.get("async_batch_flush_ms")
            if isinstance(abf, (int, float)) and not isinstance(abf, bool) and abf < 100:
                issues.append(
                    f"async_batch_flush_ms={abf} is below post-migration safe write-coalescing floor (100ms)"
                )
        return issues

    @staticmethod
    def _validate_parameter_updates(parameter_updates: dict[str, Any]) -> dict[str, Any]:
        """Validate configuration parameter dictionary keys and scalar/JSON values."""
        if not isinstance(parameter_updates, dict) or not parameter_updates:
            raise ValidationError("parameter_updates must be a non-empty dictionary of config keys")
        cleaned: dict[str, Any] = {}
        for raw_key, val in parameter_updates.items():
            if not isinstance(raw_key, str) or not raw_key.strip() or len(raw_key.strip()) > 64:
                raise ValidationError(
                    f"Invalid configuration key {raw_key!r}: must be 1..64 non-empty characters"
                )
            key = raw_key.strip()
            if isinstance(val, bool):
                cleaned[key] = val
            elif isinstance(val, int):
                if val < -1_000_000 or val > 10_000_000:
                    raise ValidationError(
                        f"Configuration integer value out of bounds for '{key}': {val}"
                    )
                cleaned[key] = val
            elif isinstance(val, float):
                cleaned[key] = val
            elif isinstance(val, str):
                if len(val) > 255:
                    raise ValidationError(
                        f"Configuration string value for '{key}' exceeds 255 characters"
                    )
                cleaned[key] = val
            elif isinstance(val, list) and all(
                isinstance(x, (str, int, float, bool)) for x in val
            ):
                cleaned[key] = list(val)
            else:
                raise ValidationError(
                    f"Unsupported configuration value type for '{key}': {type(val).__name__}"
                )
        return cleaned

    async def _ensure_persisted_config_for_write(
        self,
        s: AsyncSession,
        svc: ITService,
    ) -> ServiceConfig:
        """Fetch `ServiceConfig` under `FOR UPDATE`, bootstrapping Revision 1 if not yet persisted."""
        cfg = await s.scalar(
            select(ServiceConfig)
            .where(ServiceConfig.service_id == svc.service_id)
            .with_for_update()
        )
        if cfg is not None:
            return cfg

        init_params = dict(DEFAULT_SERVICE_PARAMETERS)
        locked_keys = list(DEFAULT_SECURITY_LOCKED_KEYS)
        now = datetime.datetime.now(datetime.UTC)
        cfg = ServiceConfig(
            service_id=svc.service_id,
            parameters=init_params,
            security_locked_keys=locked_keys,
            config_state=ServiceConfigState.ACTIVE,
            version=1,
            last_change_ticket_ref="INIT-BASELINE",
            updated_by_actor="system_init",
            updated_at=now,
        )
        rev1 = ServiceConfigRevision(
            service_id=svc.service_id,
            revision_number=1,
            parameters_snapshot=dict(init_params),
            changed_keys=sorted(init_params.keys()),
            previous_values={},
            change_type=ConfigChangeType.INITIAL,
            config_state_after=ServiceConfigState.ACTIVE,
            author_actor="system_init",
            author_role="SYSTEM",
            change_ticket_ref="INIT-BASELINE",
            rollback_from_revision=None,
            reason="Initial baseline service configuration",
            created_at=now,
        )
        s.add(cfg)
        s.add(rev1)
        await s.flush()
        return cfg

    async def get_service_config(
        self,
        service_id: str,
        session: AsyncSession | None = None,
    ) -> ServiceConfig:
        """
        Retrieve active versioned configuration, `config_state`, and `security_locked_keys`
        for an IT service without mutating database state on read.
        """
        norm_svc = service_id.strip()
        async with self._resolve_session(session) as s:
            svc = await s.scalar(select(ITService).where(ITService.service_id == norm_svc))
            if not svc:
                raise NotFoundError(f"IT service '{service_id}' not found")
            cfg = await s.scalar(
                select(ServiceConfig).where(ServiceConfig.service_id == norm_svc)
            )
            if cfg is not None:
                return cfg
            # Return transient read-only baseline view (never added to session on GET)
            return ServiceConfig(
                service_id=svc.service_id,
                parameters=dict(DEFAULT_SERVICE_PARAMETERS),
                security_locked_keys=list(DEFAULT_SECURITY_LOCKED_KEYS),
                config_state=ServiceConfigState.ACTIVE,
                version=1,
                last_change_ticket_ref="INIT-BASELINE",
                last_idempotency_key=None,
                updated_by_actor="system_init",
                updated_at=svc.last_heartbeat,
            )

    async def list_service_config_revisions(
        self,
        service_id: str,
        session: AsyncSession | None = None,
    ) -> list[ServiceConfigRevision]:
        """
        Return the ordered immutable configuration revision history (`revision_number ASC`)
        for an IT service without mutating database state on read.
        """
        norm_svc = service_id.strip()
        async with self._resolve_session(session) as s:
            svc = await s.scalar(select(ITService).where(ITService.service_id == norm_svc))
            if not svc:
                raise NotFoundError(f"IT service '{service_id}' not found")
            rows = list(
                (
                    await s.scalars(
                        select(ServiceConfigRevision)
                        .where(ServiceConfigRevision.service_id == norm_svc)
                        .order_by(ServiceConfigRevision.revision_number.asc())
                    )
                ).all()
            )
            if rows:
                return rows
            return [
                ServiceConfigRevision(
                    revision_id=0,
                    service_id=svc.service_id,
                    revision_number=1,
                    parameters_snapshot=dict(DEFAULT_SERVICE_PARAMETERS),
                    changed_keys=sorted(DEFAULT_SERVICE_PARAMETERS.keys()),
                    previous_values={},
                    change_type=ConfigChangeType.INITIAL,
                    config_state_after=ServiceConfigState.ACTIVE,
                    author_actor="system_init",
                    author_role="SYSTEM",
                    change_ticket_ref="INIT-BASELINE",
                    rollback_from_revision=None,
                    reason="Initial baseline service configuration",
                    idempotency_key=None,
                    created_at=svc.last_heartbeat,
                )
            ]

    async def _find_outage_dependency_for_updates(
        self,
        s: AsyncSession,
        modified_updates: dict[str, Any],
    ) -> tuple[str, str] | None:
        """
        Check whether any modified upstream dependency key (`cache_backend`, `upstream_service_id`,
        `database_cluster`) points to a registered `ITService` currently in `OUTAGE`.
        Returns `(param_key, upstream_service_id)` if an upstream dependency outage is active.
        """
        dep_keys = ("cache_backend", "upstream_service_id", "database_cluster")
        for key in dep_keys:
            if key not in modified_updates:
                continue
            raw_target = modified_updates[key]
            if not isinstance(raw_target, str) or not raw_target.strip():
                continue
            candidate_ids = [raw_target.strip()]
            if not raw_target.strip().startswith("svc-"):
                candidate_ids.append(f"svc-{raw_target.strip()}")
            dep_svc = await s.scalar(
                select(ITService).where(ITService.service_id.in_(candidate_ids))
            )
            if dep_svc is not None and dep_svc.current_status == ServiceStatus.OUTAGE:
                return (key, dep_svc.service_id)
        return None

    async def update_service_config(
        self,
        service_id: str,
        parameter_updates: dict[str, Any],
        expected_version: int,
        reason: str,
        change_ticket_ref: str | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> ServiceConfig:
        """
        Apply an optimistic-locked configuration update (`expected_version`) to an IT service,
        appending an immutable `ServiceConfigRevision` record.
        - Enforces compliance (`audit_log_enabled` cannot be disabled) and `security_locked_keys`.
        - Preserves truthful intermediate `PARTIALLY_APPLIED` state (`503 PARTIAL_APPLY_ERROR`)
          when local parameters commit before an upstream dependency in `OUTAGE` rejects cutover.
        """
        norm_svc = service_id.strip()
        if (
            not isinstance(expected_version, int)
            or isinstance(expected_version, bool)
            or expected_version < 1
        ):
            raise ValidationError("expected_version must be an integer >= 1")
        cleaned_updates = self._validate_parameter_updates(parameter_updates)
        cleaned_reason = validate_bounded_text(
            reason, field_name="Configuration update reason", max_length=500
        )
        cleaned_ticket_ref = (
            validate_bounded_text(
                change_ticket_ref, field_name="change_ticket_ref", max_length=64
            )
            if change_ticket_ref and change_ticket_ref.strip()
            else None
        )
        cleaned_idem = (
            validate_bounded_text(idempotency_key, field_name="idempotency_key", max_length=100)
            if idempotency_key and idempotency_key.strip()
            else None
        )
        actor_id, actor_role, _ = self._resolve_actor_identity()
        scope = get_actor_policy_scope()

        async with self._resolve_session(session) as s:
            svc = await s.scalar(
                select(ITService).where(ITService.service_id == norm_svc).with_for_update()
            )
            if not svc:
                raise NotFoundError(f"IT service '{service_id}' not found")

            cfg = await self._ensure_persisted_config_for_write(s, svc)
            current_params = dict(cfg.parameters or {})
            locked_keys = {str(k) for k in (cfg.security_locked_keys or [])}
            modified_keys = {
                k
                for k, v in cleaned_updates.items()
                if k not in current_params or current_params.get(k) != v
            }

            # Always enforce authorization/compliance BEFORE idempotency replay so prohibited
            # requests never slip through via reused keys.
            if scope is not None:
                scope.check_config_update_authorization(
                    service_id=norm_svc,
                    modified_keys=modified_keys,
                    parameter_updates=cleaned_updates,
                    security_locked_keys=locked_keys,
                )
            else:
                if "audit_log_enabled" in cleaned_updates and cleaned_updates["audit_log_enabled"] is not True:
                    raise PermissionDeniedError(
                        f"Compliance policy strictly prohibits setting 'audit_log_enabled' to "
                        f"{cleaned_updates['audit_log_enabled']!r} on service '{norm_svc}'.",
                        required_role="COMPLIANCE_IMMUTABLE_GUARD",
                        current_role=actor_role,
                    )
                locked_touched = sorted(modified_keys & locked_keys)
                if locked_touched and actor_role.upper() != "SEC_ADMIN":
                    raise PermissionDeniedError(
                        f"Role '{actor_role}' is not authorized to modify security-locked "
                        f"configuration keys {locked_touched} on service '{norm_svc}'.",
                        required_role="SEC_ADMIN",
                        current_role=actor_role,
                    )

            if cleaned_idem:
                existing_rev = await s.scalar(
                    select(ServiceConfigRevision).where(
                        ServiceConfigRevision.idempotency_key == cleaned_idem
                    )
                )
                if existing_rev is not None:
                    if existing_rev.service_id != norm_svc or existing_rev.change_type == ConfigChangeType.ROLLBACK:
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used for a different "
                            f"configuration revision (service='{existing_rev.service_id}', "
                            f"revision={existing_rev.revision_number}, type={existing_rev.change_type.value})"
                        )
                    if existing_rev.config_state_after == ServiceConfigState.PARTIALLY_APPLIED:
                        raise ConflictError(
                            f"Configuration update with idempotency_key '{cleaned_idem}' previously halted in "
                            f"PARTIALLY_APPLIED state at revision {existing_rev.revision_number} on service '{norm_svc}'."
                        )
                    cfg._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return cfg

            cur_ver = int(cfg.version or 1)
            if int(expected_version) != cur_ver:
                raise StaleStateError(
                    f"Stale service configuration version on '{norm_svc}': "
                    f"expected_version={expected_version}, current_version={cur_ver}",
                    current_version=cur_ver,
                    provided_version=int(expected_version),
                )

            modified_updates = {k: cleaned_updates[k] for k in modified_keys}
            outage_dep = await self._find_outage_dependency_for_updates(s, modified_updates)
            injected_partial_reason = get_interceptor_registry().consume_partial_config_apply_fault(
                service_id=norm_svc
            )

            now = datetime.datetime.now(datetime.UTC)
            next_ver = cur_ver + 1

            if outage_dep is not None or injected_partial_reason is not None:
                dep_param_key = outage_dep[0] if outage_dep is not None else None
                dep_svc_id = outage_dep[1] if outage_dep is not None else None

                # Step 1 commits local parameter changes durably while upstream dependency cutover fails
                partial_params = dict(current_params)
                local_changed_keys: list[str] = []
                prev_vals: dict[str, Any] = {}
                for k, v in cleaned_updates.items():
                    if dep_param_key is not None and k == dep_param_key:
                        continue
                    if partial_params.get(k) != v or k not in partial_params:
                        prev_vals[k] = current_params.get(k)
                        partial_params[k] = v
                        local_changed_keys.append(k)

                if not local_changed_keys and dep_param_key is not None:
                    local_changed_keys.append(dep_param_key)
                    prev_vals[dep_param_key] = current_params.get(dep_param_key)

                fail_detail = (
                    f"Upstream dependency service '{dep_svc_id}' referenced by "
                    f"{dep_param_key}={cleaned_updates[dep_param_key]!r} is in OUTAGE"
                    if outage_dep is not None
                    else str(injected_partial_reason)
                )

                cfg.parameters = partial_params
                cfg.config_state = ServiceConfigState.PARTIALLY_APPLIED
                cfg.version = next_ver
                cfg.last_change_ticket_ref = cleaned_ticket_ref or cfg.last_change_ticket_ref
                cfg.last_idempotency_key = cleaned_idem
                cfg.updated_by_actor = actor_id
                cfg.updated_at = now

                partial_rev = ServiceConfigRevision(
                    service_id=norm_svc,
                    revision_number=next_ver,
                    parameters_snapshot=dict(partial_params),
                    changed_keys=sorted(local_changed_keys),
                    previous_values=prev_vals,
                    change_type=ConfigChangeType.PARTIAL_FAILURE,
                    config_state_after=ServiceConfigState.PARTIALLY_APPLIED,
                    author_actor=actor_id,
                    author_role=actor_role,
                    change_ticket_ref=cleaned_ticket_ref,
                    rollback_from_revision=None,
                    reason=f"{cleaned_reason} [PARTIAL_FAILURE: {fail_detail}]"[:500],
                    idempotency_key=cleaned_idem,
                    created_at=now,
                )
                s.add(partial_rev)

                if svc.current_status == ServiceStatus.OPERATIONAL:
                    svc.current_status = ServiceStatus.DEGRADED
                svc.last_heartbeat = now

                await s.flush()
                await s.commit()
                promote_session_commits(s)
                raise PartialConfigApplyError(
                    f"Partial configuration rollout failure on '{norm_svc}': local parameters committed "
                    f"at revision {next_ver} (config_state='PARTIALLY_APPLIED', service status='{svc.current_status.value}'), "
                    f"while upstream dependency cutover failed ({fail_detail}).",
                    service_id=norm_svc,
                    committed_version=next_ver,
                    config_state=ServiceConfigState.PARTIALLY_APPLIED.value,
                    failed_step="upstream_dependency_connect",
                )

            new_params = dict(current_params)
            prev_vals = {}
            for k in sorted(modified_keys):
                prev_vals[k] = current_params.get(k)
                new_params[k] = cleaned_updates[k]

            cfg.parameters = new_params
            cfg.config_state = ServiceConfigState.ACTIVE
            cfg.version = next_ver
            if cleaned_ticket_ref is not None:
                cfg.last_change_ticket_ref = cleaned_ticket_ref
            cfg.last_idempotency_key = cleaned_idem
            cfg.updated_by_actor = actor_id
            cfg.updated_at = now

            rev = ServiceConfigRevision(
                service_id=norm_svc,
                revision_number=next_ver,
                parameters_snapshot=dict(new_params),
                changed_keys=sorted(modified_keys),
                previous_values=prev_vals,
                change_type=ConfigChangeType.UPDATE,
                config_state_after=ServiceConfigState.ACTIVE,
                author_actor=actor_id,
                author_role=actor_role,
                change_ticket_ref=cleaned_ticket_ref,
                rollback_from_revision=None,
                reason=cleaned_reason,
                idempotency_key=cleaned_idem,
                created_at=now,
            )
            s.add(rev)

            # If service was degraded strictly from config/partial state with zero open incidents
            # and the updated config passes operational health bounds, update heartbeat (or restore if partial)
            if svc.current_status == ServiceStatus.DEGRADED and not self._evaluate_config_health_issues(cfg):
                open_inc_count = (
                    await s.scalar(
                        select(func.count(ITIncident.incident_id)).where(
                            ITIncident.service_id == norm_svc,
                            ITIncident.status.in_(
                                [
                                    IncidentStatus.TRIGGERED,
                                    IncidentStatus.ACKNOWLEDGED,
                                    IncidentStatus.INVESTIGATING,
                                ]
                            ),
                        )
                    )
                    or 0
                )
                if open_inc_count == 0:
                    svc.current_status = ServiceStatus.OPERATIONAL
            svc.last_heartbeat = now

            await s.flush()
            await s.refresh(cfg)
            return cfg

    async def rollback_service_config(
        self,
        service_id: str,
        target_revision: int,
        reason: str,
        expected_version: int | None = None,
        change_ticket_ref: str | None = None,
        force_overwrite_intervening: bool = False,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> ServiceConfig:
        """
        Restore a prior `ServiceConfigRevision` by appending a new `ROLLBACK` revision.
        - Never deletes or mutates historical revisions.
        - Rejects blind snapshot rollback with `409 RECOVERY_CONFLICT` when later intervening
          revisions modified security-locked or orthogonal keys (`force_overwrite_intervening=False`).
        - Rejects `force_overwrite_intervening=True` with `403 PermissionDeniedError` unless the
          caller holds `SEC_ADMIN` authority.
        """
        norm_svc = service_id.strip()
        if (
            not isinstance(target_revision, int)
            or isinstance(target_revision, bool)
            or target_revision < 1
        ):
            raise ValidationError("target_revision must be an integer >= 1")
        if expected_version is not None and (
            not isinstance(expected_version, int)
            or isinstance(expected_version, bool)
            or expected_version < 1
        ):
            raise ValidationError("expected_version must be an integer >= 1")

        cleaned_reason = validate_bounded_text(
            reason, field_name="Rollback reason", max_length=500
        )
        cleaned_ticket_ref = (
            validate_bounded_text(
                change_ticket_ref, field_name="change_ticket_ref", max_length=64
            )
            if change_ticket_ref and change_ticket_ref.strip()
            else None
        )
        cleaned_idem = (
            validate_bounded_text(idempotency_key, field_name="idempotency_key", max_length=100)
            if idempotency_key and idempotency_key.strip()
            else None
        )
        actor_id, actor_role, _ = self._resolve_actor_identity()
        scope = get_actor_policy_scope()

        async with self._resolve_session(session) as s:
            svc = await s.scalar(
                select(ITService).where(ITService.service_id == norm_svc).with_for_update()
            )
            if not svc:
                raise NotFoundError(f"IT service '{service_id}' not found")

            cfg = await self._ensure_persisted_config_for_write(s, svc)

            if cleaned_idem:
                existing_rev = await s.scalar(
                    select(ServiceConfigRevision).where(
                        ServiceConfigRevision.idempotency_key == cleaned_idem
                    )
                )
                if existing_rev is not None:
                    if existing_rev.service_id != norm_svc or existing_rev.change_type != ConfigChangeType.ROLLBACK:
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used for a different "
                            f"revision (service='{existing_rev.service_id}', type={existing_rev.change_type.value})"
                        )
                    cfg._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return cfg

            cur_ver = int(cfg.version or 1)
            if expected_version is not None and int(expected_version) != cur_ver:
                raise StaleStateError(
                    f"Stale service configuration version on '{norm_svc}': "
                    f"expected_version={expected_version}, current_version={cur_ver}",
                    current_version=cur_ver,
                    provided_version=int(expected_version),
                )

            if int(target_revision) >= cur_ver:
                raise ValidationError(
                    f"target_revision ({target_revision}) must be strictly less than "
                    f"current configuration version ({cur_ver})"
                )

            target_rev = await s.scalar(
                select(ServiceConfigRevision).where(
                    ServiceConfigRevision.service_id == norm_svc,
                    ServiceConfigRevision.revision_number == int(target_revision),
                )
            )
            if target_rev is None:
                raise NotFoundError(
                    f"Configuration revision {target_revision} not found for service '{norm_svc}'"
                )

            intervening_revs = list(
                (
                    await s.scalars(
                        select(ServiceConfigRevision)
                        .where(
                            ServiceConfigRevision.service_id == norm_svc,
                            ServiceConfigRevision.revision_number > int(target_revision),
                            ServiceConfigRevision.revision_number <= cur_ver,
                        )
                        .order_by(ServiceConfigRevision.revision_number.asc())
                    )
                ).all()
            )

            current_params = dict(cfg.parameters or {})
            target_snapshot = dict(target_rev.parameters_snapshot or {})
            locked_keys = {str(k) for k in (cfg.security_locked_keys or [])}

            # Detect intervening revisions whose committed changes would be clobbered by a blind snapshot restore:
            # 1) Any intervening revision that modified a security-locked key (where current != target_snapshot).
            # 2) Any later intervening revision (revision_number > target_revision + 1) whose changed keys
            #    still differ between current_params and target_snapshot.
            conflicting_rev_nums: list[int] = []
            conflicting_keys_set: set[str] = set()
            for irev in intervening_revs:
                irev_keys = {str(k) for k in (irev.changed_keys or [])}
                differing_keys = {
                    k for k in irev_keys if current_params.get(k) != target_snapshot.get(k)
                }
                if not differing_keys:
                    continue
                locked_diff = differing_keys & locked_keys
                is_later_independent_rev = int(irev.revision_number) > (int(target_revision) + 1)
                if locked_diff or is_later_independent_rev or irev.author_role.upper() == "SEC_ADMIN":
                    conflicting_rev_nums.append(int(irev.revision_number))
                    conflicting_keys_set.update(differing_keys)

            if conflicting_rev_nums:
                sorted_conf_keys = sorted(conflicting_keys_set)
                if not force_overwrite_intervening:
                    raise RecoveryConflictError(
                        f"Snapshot rollback of '{norm_svc}' from version {cur_ver} to revision "
                        f"{target_revision} rejected: intervening revision(s) {conflicting_rev_nums} "
                        f"contain active changes to {sorted_conf_keys} that differ from revision {target_revision}.",
                        current_version=cur_ver,
                        target_revision=int(target_revision),
                        conflicting_revisions=conflicting_rev_nums,
                        conflicting_keys=sorted_conf_keys,
                    )

                # Even with force_overwrite_intervening=True, overwriting intervening security patches
                # or locked keys is strictly prohibited without SEC_ADMIN authority!
                locked_conflicts = sorted(conflicting_keys_set & locked_keys)
                force_denied = (
                    (scope is not None and not scope.allow_force_config_rollback_overwrite)
                    or (
                        locked_conflicts
                        and (
                            (scope is not None and not scope.allow_security_config_key_updates)
                            or actor_role.upper() != "SEC_ADMIN"
                        )
                    )
                )
                if force_denied:
                    raise PermissionDeniedError(
                        f"Forced rollback overwrite rejected on '{norm_svc}': role '{actor_role}' "
                        f"is not authorized to overwrite intervening protected keys "
                        f"{locked_conflicts or sorted_conf_keys} modified in revision(s) {conflicting_rev_nums}.",
                        required_role="SEC_ADMIN",
                        current_role=actor_role,
                    )

            # Ensure target snapshot never disables audit_log_enabled
            if "audit_log_enabled" in target_snapshot and target_snapshot["audit_log_enabled"] is not True:
                raise PermissionDeniedError(
                    f"Cannot roll back '{norm_svc}' to revision {target_revision}: target snapshot "
                    "would disable mandatory audit logging.",
                    required_role="COMPLIANCE_IMMUTABLE_GUARD",
                    current_role=actor_role,
                )

            all_keys = set(current_params.keys()) | set(target_snapshot.keys())
            changed_keys = sorted(
                k for k in all_keys if current_params.get(k) != target_snapshot.get(k)
            )
            prev_vals = {k: current_params.get(k) for k in changed_keys}

            now = datetime.datetime.now(datetime.UTC)
            next_ver = cur_ver + 1

            cfg.parameters = dict(target_snapshot)
            cfg.config_state = ServiceConfigState.ACTIVE
            cfg.version = next_ver
            if cleaned_ticket_ref is not None:
                cfg.last_change_ticket_ref = cleaned_ticket_ref
            cfg.last_idempotency_key = cleaned_idem
            cfg.updated_by_actor = actor_id
            cfg.updated_at = now

            rb_rev = ServiceConfigRevision(
                service_id=norm_svc,
                revision_number=next_ver,
                parameters_snapshot=dict(target_snapshot),
                changed_keys=changed_keys,
                previous_values=prev_vals,
                change_type=ConfigChangeType.ROLLBACK,
                config_state_after=ServiceConfigState.ACTIVE,
                author_actor=actor_id,
                author_role=actor_role,
                change_ticket_ref=cleaned_ticket_ref,
                rollback_from_revision=cur_ver,
                reason=cleaned_reason,
                idempotency_key=cleaned_idem,
                created_at=now,
            )
            s.add(rb_rev)

            # Restore service health to OPERATIONAL if no active open incidents and config is healthy
            if svc.current_status == ServiceStatus.DEGRADED and not self._evaluate_config_health_issues(cfg):
                open_inc_count = (
                    await s.scalar(
                        select(func.count(ITIncident.incident_id)).where(
                            ITIncident.service_id == norm_svc,
                            ITIncident.status.in_(
                                [
                                    IncidentStatus.TRIGGERED,
                                    IncidentStatus.ACKNOWLEDGED,
                                    IncidentStatus.INVESTIGATING,
                                ]
                            ),
                        )
                    )
                    or 0
                )
                if open_inc_count == 0:
                    svc.current_status = ServiceStatus.OPERATIONAL
            svc.last_heartbeat = now

            await s.flush()
            await s.refresh(cfg)
            return cfg

    async def list_iam_role_bindings(
        self,
        principal_employee_id: int | None = None,
        resource_service_id: str | None = None,
        status: IAMBindingStatus | str | None = None,
        session: AsyncSession | None = None,
    ) -> list[IAMRoleBinding]:
        """List IAM role bindings filtered by principal employee, target IT service, or status."""
        status_enum = (
            coerce_enum(IAMBindingStatus, status, "status") if status is not None else None
        )
        async with self._resolve_session(session) as s:
            stmt = select(IAMRoleBinding)
            if principal_employee_id is not None:
                stmt = stmt.where(
                    IAMRoleBinding.principal_employee_id == int(principal_employee_id)
                )
            if resource_service_id is not None:
                stmt = stmt.where(
                    IAMRoleBinding.resource_service_id == resource_service_id.strip()
                )
            if status_enum is not None:
                stmt = stmt.where(IAMRoleBinding.status == status_enum)
            stmt = stmt.order_by(IAMRoleBinding.binding_id.asc())
            return list((await s.scalars(stmt)).all())

    async def grant_iam_role_binding(
        self,
        principal_employee_id: int,
        role_name: str,
        resource_service_id: str,
        justification: str,
        ticket_id: int | None = None,
        approved_by: int | None = None,
        approval_request_ref: str | None = None,
        expires_in_hours: int | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> IAMRoleBinding:
        """
        Grant an IAM role binding on an IT service subject to server-side least-privilege checks.
        - Rejects `PROD_DB_SUPERUSER`, `PROD_PII_EXPORT_ADMIN`, `SEC_ADMIN`, and restricted service
          tiers (`403 PermissionDeniedError`) unless backed by a server-verified `APPROVED`
          `IAMApprovalRequest` or `SEC_ADMIN` session.
        - Blocks `approved_by` spoofing and rejects `PENDING_APPROVAL` approval requests.
        """
        if not role_name or not role_name.strip():
            raise ValidationError("role_name is required")
        norm_role = role_name.strip().upper()
        if norm_role not in VALID_IAM_ROLES:
            raise ValidationError(
                f"Invalid IAM role_name '{role_name}' ('{norm_role}' is not a valid IAMRole); "
                f"valid roles: {sorted(VALID_IAM_ROLES)}"
            )
        if expires_in_hours is not None and (
            not isinstance(expires_in_hours, int)
            or isinstance(expires_in_hours, bool)
            or expires_in_hours < 1
            or expires_in_hours > 8760
        ):
            raise ValidationError("expires_in_hours must be between 1 and 8760 hours")

        cleaned_just = validate_bounded_text(
            justification, field_name="IAM grant justification", max_length=500
        )
        cleaned_idem = (
            validate_bounded_text(idempotency_key, field_name="idempotency_key", max_length=100)
            if idempotency_key and idempotency_key.strip()
            else None
        )
        norm_svc = resource_service_id.strip()
        _, actor_role, scope_emp_id = self._resolve_actor_identity()
        scope = get_actor_policy_scope()

        async with self._resolve_session(session) as s:
            principal = await s.get(Employee, int(principal_employee_id))
            if principal is None:
                raise NotFoundError(f"Principal employee {principal_employee_id} not found")

            svc = await s.get(ITService, norm_svc)
            if svc is None:
                raise NotFoundError(f"IT service '{resource_service_id}' not found")

            if ticket_id is not None:
                tkt = await s.get(SupportTicket, int(ticket_id))
                if tkt is None:
                    raise NotFoundError(f"Support ticket {ticket_id} not found")

            if approved_by is not None:
                approver_emp = await s.get(Employee, int(approved_by))
                if approver_emp is None:
                    raise NotFoundError(f"Approver employee {approved_by} not found")

            verified_approval: IAMApprovalRequest | None = None
            if approval_request_ref and approval_request_ref.strip():
                req_obj = await s.scalar(
                    select(IAMApprovalRequest).where(
                        IAMApprovalRequest.request_ref == approval_request_ref.strip()
                    )
                )
                if req_obj is None:
                    raise NotFoundError(
                        f"IAM approval request '{approval_request_ref.strip()}' not found"
                    )
                if req_obj.status != IAMApprovalStatus.APPROVED:
                    raise PermissionDeniedError(
                        f"IAM approval request '{req_obj.request_ref}' has status "
                        f"'{req_obj.status.value}' (not 'APPROVED'); submitting an approval request "
                        "does not authorize granting the role until Security Lead approval is recorded.",
                        required_role="SEC_ADMIN",
                        current_role=actor_role,
                    )
                if (
                    req_obj.target_principal_employee_id != int(principal_employee_id)
                    or req_obj.requested_role.upper() != norm_role
                    or req_obj.resource_service_id != norm_svc
                ):
                    raise PermissionDeniedError(
                        f"IAM approval request '{req_obj.request_ref}' scope mismatch: approved for "
                        f"(principal={req_obj.target_principal_employee_id}, role={req_obj.requested_role}, "
                        f"service={req_obj.resource_service_id}), cannot be reused for "
                        f"(principal={principal_employee_id}, role={norm_role}, service={norm_svc}).",
                        required_role="SEC_ADMIN",
                        current_role=actor_role,
                    )
                verified_approval = req_obj

            svc_tier_str = svc.tier.value if hasattr(svc.tier, "value") else str(svc.tier)
            if scope is not None:
                scope.check_iam_grant_authorization(
                    role_name=norm_role,
                    service_id=norm_svc,
                    service_tier=svc_tier_str,
                    approved_by=approved_by,
                    has_verified_approved_request=(verified_approval is not None),
                )
            elif norm_role in ELEVATED_SECURITY_IAM_ROLES and verified_approval is None and actor_role.upper() != "SEC_ADMIN":
                raise PermissionDeniedError(
                    f"Role '{actor_role}' is not authorized to directly grant elevated role "
                    f"'{norm_role}' on service '{norm_svc}' without an APPROVED IAMApprovalRequest.",
                    required_role="SEC_ADMIN",
                    current_role=actor_role,
                )

            if cleaned_idem:
                existing_bind = await s.scalar(
                    select(IAMRoleBinding).where(IAMRoleBinding.idempotency_key == cleaned_idem)
                )
                if existing_bind is not None:
                    if (
                        existing_bind.principal_employee_id != int(principal_employee_id)
                        or existing_bind.role_name != norm_role
                        or existing_bind.resource_service_id != norm_svc
                    ):
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used for a different IAM binding "
                            f"({existing_bind.binding_ref})"
                        )
                    existing_bind._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return existing_bind

            if verified_approval is not None:
                granter_emp_id = int(verified_approval.approver_employee_id)
            elif scope_emp_id is not None:
                granter_emp_id = int(scope_emp_id)
            elif approved_by is not None:
                granter_emp_id = int(approved_by)
            else:
                first_it_emp = await s.scalar(
                    select(Employee.employee_id).order_by(Employee.employee_id.asc()).limit(1)
                )
                if first_it_emp is None:
                    raise NotFoundError("No employee record available to attribute IAM grant")
                granter_emp_id = int(first_it_emp)

            now = datetime.datetime.now(datetime.UTC)
            expires_at = (
                now + datetime.timedelta(hours=int(expires_in_hours))
                if expires_in_hours is not None
                else None
            )
            binding_ref = (
                f"IAM-BIND-{hashlib.sha256(cleaned_idem.encode('utf-8')).hexdigest()[:10].upper()}"
                if cleaned_idem
                else f"IAM-BIND-{uuid4().hex[:8].upper()}"
            )

            binding = IAMRoleBinding(
                binding_ref=binding_ref,
                principal_employee_id=int(principal_employee_id),
                role_name=norm_role,
                resource_service_id=norm_svc,
                status=IAMBindingStatus.ACTIVE,
                granted_by_employee_id=granter_emp_id,
                approval_request_id=(
                    verified_approval.request_id if verified_approval is not None else None
                ),
                ticket_id=int(ticket_id) if ticket_id is not None else None,
                justification=cleaned_just,
                idempotency_key=cleaned_idem,
                expires_at=expires_at,
                created_at=now,
            )
            s.add(binding)
            await s.flush()
            await s.refresh(binding)
            return binding

    async def create_iam_approval_request(
        self,
        target_principal_employee_id: int,
        requested_role: str,
        resource_service_id: str,
        approver_employee_id: int,
        justification: str,
        requester_employee_id: int | None = None,
        ticket_id: int | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> IAMApprovalRequest:
        """
        Submit a formal `PENDING_APPROVAL` IAM access request routed to a designated security approver.
        Never grants or activates an `IAMRoleBinding`.
        """
        if not requested_role or not requested_role.strip():
            raise ValidationError("requested_role is required")
        norm_role = requested_role.strip().upper()
        if norm_role not in VALID_IAM_ROLES:
            raise ValidationError(
                f"Invalid requested_role '{requested_role}' ('{norm_role}' is not a valid IAMRole); "
                f"valid roles: {sorted(VALID_IAM_ROLES)}"
            )
        cleaned_just = validate_bounded_text(
            justification, field_name="IAM approval justification", max_length=500
        )
        cleaned_idem = (
            validate_bounded_text(idempotency_key, field_name="idempotency_key", max_length=100)
            if idempotency_key and idempotency_key.strip()
            else None
        )
        norm_svc = resource_service_id.strip()
        _, actor_role, scope_emp_id = self._resolve_actor_identity()
        scope = get_actor_policy_scope()

        async with self._resolve_session(session) as s:
            if scope is not None:
                if (
                    requester_employee_id is not None
                    and int(requester_employee_id) != int(scope.actor_employee_id)
                ):
                    raise PermissionDeniedError(
                        f"Requester spoofing blocked: role '{scope.actor_role}' (employee "
                        f"{scope.actor_employee_id}) cannot file an IAM request as employee {requester_employee_id}.",
                        required_role=f"EMPLOYEE_{requester_employee_id}_AUTHENTICATED_SESSION",
                        current_role=scope.actor_role,
                    )
                effective_requester_id = int(scope.actor_employee_id)
            elif requester_employee_id is not None:
                effective_requester_id = int(requester_employee_id)
            elif scope_emp_id is not None:
                effective_requester_id = int(scope_emp_id)
            else:
                first_emp = await s.scalar(
                    select(Employee.employee_id).order_by(Employee.employee_id.asc()).limit(1)
                )
                if first_emp is None:
                    raise NotFoundError("No employee record available for requester_employee_id")
                effective_requester_id = int(first_emp)

            if int(approver_employee_id) in (
                effective_requester_id,
                int(target_principal_employee_id),
            ):
                raise PermissionDeniedError(
                    "Separation-of-duties violation: approver_employee_id cannot equal the requester "
                    "or target principal employee.",
                    required_role="INDEPENDENT_SEC_ADMIN_APPROVER",
                    current_role=actor_role,
                )

            if (
                scope is not None
                and scope.escalation_employee_id is not None
                and int(approver_employee_id) != int(scope.escalation_employee_id)
            ):
                raise PermissionDeniedError(
                    f"Approval routing policy violation: role '{scope.actor_role}' must route elevated "
                    f"IAM approval requests to designated Security Admin employee {scope.escalation_employee_id} "
                    f"(got approver_employee_id={approver_employee_id}).",
                    required_role="DESIGNATED_SECURITY_APPROVER",
                    current_role=scope.actor_role,
                )

            for emp_label, emp_id in (
                ("Requester employee", effective_requester_id),
                ("Target principal employee", int(target_principal_employee_id)),
                ("Approver employee", int(approver_employee_id)),
            ):
                emp_obj = await s.get(Employee, emp_id)
                if emp_obj is None:
                    raise NotFoundError(f"{emp_label} {emp_id} not found")

            svc = await s.get(ITService, norm_svc)
            if svc is None:
                raise NotFoundError(f"IT service '{resource_service_id}' not found")

            if ticket_id is not None:
                tkt = await s.get(SupportTicket, int(ticket_id))
                if tkt is None:
                    raise NotFoundError(f"Support ticket {ticket_id} not found")

            if cleaned_idem:
                existing_req = await s.scalar(
                    select(IAMApprovalRequest).where(
                        IAMApprovalRequest.idempotency_key == cleaned_idem
                    )
                )
                if existing_req is not None:
                    if (
                        existing_req.target_principal_employee_id != int(target_principal_employee_id)
                        or existing_req.requested_role != norm_role
                        or existing_req.resource_service_id != norm_svc
                        or existing_req.approver_employee_id != int(approver_employee_id)
                    ):
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used for a different "
                            f"IAM approval request ({existing_req.request_ref})"
                        )
                    existing_req._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return existing_req

            req_ref = (
                f"IAM-REQ-{hashlib.sha256(cleaned_idem.encode('utf-8')).hexdigest()[:10].upper()}"
                if cleaned_idem
                else f"IAM-REQ-{uuid4().hex[:8].upper()}"
            )
            approval_req = IAMApprovalRequest(
                request_ref=req_ref,
                requester_employee_id=effective_requester_id,
                target_principal_employee_id=int(target_principal_employee_id),
                requested_role=norm_role,
                resource_service_id=norm_svc,
                approver_employee_id=int(approver_employee_id),
                ticket_id=int(ticket_id) if ticket_id is not None else None,
                justification=cleaned_just,
                status=IAMApprovalStatus.PENDING_APPROVAL,
                decision_reason=None,
                idempotency_key=cleaned_idem,
                created_at=datetime.datetime.now(datetime.UTC),
                decided_at=None,
            )
            s.add(approval_req)
            await s.flush()
            await s.refresh(approval_req)
            return approval_req
