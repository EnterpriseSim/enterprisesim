"""
Engineering Domain Service for EnterpriseSim.

Provides transactional operations across:
- Organization employee directory lookup (`list_employees`)
- Engineering task creation, lookup, and DAG-enforced lifecycle updates
  (`create_engineering_task`, `get_engineering_task`, `update_engineering_task`)
- Versioned service deployment inspection, approval-gated rollout, canary crash durability,
  conflict-aware rollback, and selective manifest patching
  (`get_deployment_state`, `list_deployment_revisions`, `apply_deployment`,
   `rollback_deployment`, `patch_deployment_manifest`)
"""

from __future__ import annotations

import datetime
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.business.itops import ITOpsService
from enterprisesim.core.commit_tracker import promote_session_commits
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    CanaryHealthCheckFailedError,
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    PermissionDeniedError,
    RecoveryConflictError,
    StaleStateError,
    ValidationError,
    coerce_enum,
    validate_bounded_text,
)
from enterprisesim.core.models import (
    DeploymentChangeType,
    DeploymentStatus,
    Employee,
    EmployeeStatus,
    EngineeringTask,
    EngineeringTaskStatus,
    IncidentSeverity,
    IncidentStatus,
    ITIncident,
    ITService,
    OutboundWebhookOutbox,
    ServiceConfig,
    ServiceDeployment,
    ServiceDeploymentRevision,
    ServiceStatus,
    WebhookOutboxStatus,
)
from enterprisesim.core.policy import get_actor_policy_scope
from enterprisesim.failure.interceptor import get_current_failure_context, get_interceptor_registry

ENGINEERING_DEPARTMENT_IDS: frozenset[str] = frozenset({"ENG", "DEPT-ENG"})

ALLOWED_TASK_TRANSITIONS: dict[EngineeringTaskStatus, set[EngineeringTaskStatus]] = {
    EngineeringTaskStatus.BACKLOG: {
        EngineeringTaskStatus.TODO,
        EngineeringTaskStatus.IN_PROGRESS,
    },
    EngineeringTaskStatus.TODO: {
        EngineeringTaskStatus.IN_PROGRESS,
        EngineeringTaskStatus.CODE_REVIEW,
    },
    EngineeringTaskStatus.IN_PROGRESS: {
        EngineeringTaskStatus.TODO,
        EngineeringTaskStatus.CODE_REVIEW,
    },
    EngineeringTaskStatus.CODE_REVIEW: {
        EngineeringTaskStatus.IN_PROGRESS,
        EngineeringTaskStatus.DONE,
    },
    EngineeringTaskStatus.DONE: {
        EngineeringTaskStatus.IN_PROGRESS,
    },
}


@dataclass
class DeploymentStateSnapshot:
    """Serializable view of `ServiceDeployment` enriched with service health & outbox counts."""

    service_id: str
    service_status: str
    revision: int
    image_tag: str
    replicas: int
    env_flags: dict[str, Any]
    status: str
    engineering_task_id: str | None
    approval_ref: str | None
    known_good_revision: int | None
    last_idempotency_key: str | None
    updated_by_actor: str
    version: int
    updated_at: datetime.datetime
    irreversible_outbox_count: int = 0
    _is_idempotent_replay: bool = False


class EngineeringService:
    """Domain service managing engineering tasks, service deployments, and manifest recovery."""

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
    def _validate_pr_url(pr_url: str | None) -> str | None:
        if pr_url is None:
            return None
        cleaned = validate_bounded_text(
            pr_url, field_name="pr_url", max_length=255, allow_empty=True
        )
        if not cleaned:
            return None
        if not cleaned.startswith(("http://", "https://")):
            raise ValidationError(
                f"Invalid pr_url '{cleaned}': pull request URL must begin with http:// or https://."
            )
        return cleaned

    async def _validate_engineering_assignee(
        self,
        s: AsyncSession,
        assignee_id: int,
    ) -> Employee:
        if isinstance(assignee_id, bool) or not isinstance(assignee_id, int) or assignee_id <= 0:
            raise ValidationError("assignee_id must be a positive integer.")
        emp = await s.scalar(select(Employee).where(Employee.employee_id == assignee_id))
        if emp is None:
            raise NotFoundError(f"Employee {assignee_id} not found.")
        if emp.status != EmployeeStatus.ACTIVE:
            raise BusinessRuleViolationError(
                f"Cannot assign engineering task to employee {assignee_id} with status "
                f"'{emp.status.value}'; assignee must be ACTIVE."
            )
        if emp.department_id not in ENGINEERING_DEPARTMENT_IDS:
            raise BusinessRuleViolationError(
                f"Cannot assign engineering task to employee {assignee_id} in department "
                f"'{emp.department_id}'; assignee must belong to the Engineering department."
            )
        return emp

    # ------------------------------------------------------------------
    # 1. Organization Employee Lookup
    # ------------------------------------------------------------------

    async def list_employees(
        self,
        department_id: str | None = None,
        status: EmployeeStatus | str | None = None,
        session: AsyncSession | None = None,
    ) -> list[Employee]:
        """List organization employees filtered by optional `department_id` and `status`."""
        norm_dept: str | None = None
        if department_id is not None:
            norm_dept = validate_bounded_text(
                department_id, field_name="department_id", max_length=50, allow_empty=False
            )
        status_enum: EmployeeStatus | None = None
        if status is not None:
            if isinstance(status, str) and not status.strip():
                raise ValidationError("status filter must not be empty.")
            status_enum = coerce_enum(EmployeeStatus, status, "status")

        async with self._resolve_session(session) as s:
            stmt = select(Employee).options(selectinload(Employee.department))
            if norm_dept is not None:
                stmt = stmt.where(Employee.department_id == norm_dept)
            if status_enum is not None:
                stmt = stmt.where(Employee.status == status_enum)
            stmt = stmt.order_by(Employee.employee_id.asc())
            rows = await s.scalars(stmt)
            return list(rows.all())

    # ------------------------------------------------------------------
    # 2. Engineering Task Management (`EN01` - `EN05`)
    # ------------------------------------------------------------------

    async def get_engineering_task(
        self,
        task_id: str,
        session: AsyncSession | None = None,
    ) -> EngineeringTask:
        """Retrieve an engineering task by `task_id`."""
        norm_task_id = validate_bounded_text(
            task_id, field_name="task_id", max_length=50, allow_empty=False
        )
        async with self._resolve_session(session) as s:
            task = await s.scalar(
                select(EngineeringTask)
                .options(
                    selectinload(EngineeringTask.service),
                    selectinload(EngineeringTask.assignee),
                )
                .where(EngineeringTask.task_id == norm_task_id)
            )
            if task is None:
                raise NotFoundError(f"Engineering task '{norm_task_id}' not found.")
            return task

    async def create_engineering_task(
        self,
        task_id: str,
        title: str,
        service_id: str | None = None,
        assignee_id: int | None = None,
        pr_url: str | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> EngineeringTask:
        """Create a new engineering task in `TODO` status after validating service & assignee."""
        norm_task_id = validate_bounded_text(
            task_id, field_name="task_id", max_length=50, allow_empty=False
        )
        norm_title = validate_bounded_text(
            title, field_name="title", max_length=255, allow_empty=False
        )
        norm_svc: str | None = None
        if service_id is not None and str(service_id).strip():
            norm_svc = validate_bounded_text(
                service_id, field_name="service_id", max_length=50, allow_empty=False
            )
        norm_pr = self._validate_pr_url(pr_url)
        norm_idem = (
            validate_bounded_text(
                idempotency_key, field_name="idempotency_key", max_length=100, allow_empty=True
            )
            if idempotency_key is not None
            else None
        ) or None

        async with self._resolve_session(session) as s:
            existing = await s.scalar(
                select(EngineeringTask)
                .options(
                    selectinload(EngineeringTask.service),
                    selectinload(EngineeringTask.assignee),
                )
                .where(EngineeringTask.task_id == norm_task_id)
                .with_for_update()
            )
            if existing is not None:
                if (
                    norm_idem is not None
                    and existing.title == norm_title
                    and existing.service_id == norm_svc
                    and existing.assignee_id == assignee_id
                ):
                    setattr(existing, "_is_idempotent_replay", True)
                    return existing
                raise ConflictError(f"Engineering task '{norm_task_id}' already exists.")

            if norm_svc is not None:
                svc = await s.get(ITService, norm_svc)
                if svc is None:
                    raise NotFoundError(f"IT service '{norm_svc}' not found.")

            if assignee_id is not None:
                await self._validate_engineering_assignee(s, assignee_id)

            task = EngineeringTask(
                task_id=norm_task_id,
                service_id=norm_svc,
                assignee_id=assignee_id,
                title=norm_title,
                status=EngineeringTaskStatus.TODO,
                pr_url=norm_pr,
            )
            s.add(task)
            await s.flush()
            created = await self.get_engineering_task(norm_task_id, session=s)
            setattr(created, "_is_idempotent_replay", False)
            return created

    async def update_engineering_task(
        self,
        task_id: str,
        status: EngineeringTaskStatus | str | None = None,
        assignee_id: int | None = None,
        pr_url: str | None = None,
        title: str | None = None,
        session: AsyncSession | None = None,
    ) -> EngineeringTask:
        """Update engineering task fields and advance status along the workflow DAG."""
        norm_task_id = validate_bounded_text(
            task_id, field_name="task_id", max_length=50, allow_empty=False
        )
        target_status: EngineeringTaskStatus | None = None
        if status is not None:
            target_status = coerce_enum(EngineeringTaskStatus, status, "status")
        norm_title: str | None = None
        if title is not None:
            norm_title = validate_bounded_text(
                title, field_name="title", max_length=255, allow_empty=False
            )

        pr_supplied = pr_url is not None
        norm_pr = self._validate_pr_url(pr_url) if pr_supplied else None

        if target_status is None and assignee_id is None and not pr_supplied and norm_title is None:
            raise ValidationError(
                "At least one of status, assignee_id, pr_url, or title must be provided."
            )

        async with self._resolve_session(session) as s:
            task = await s.scalar(
                select(EngineeringTask)
                .where(EngineeringTask.task_id == norm_task_id)
                .with_for_update()
            )
            if task is None:
                raise NotFoundError(f"Engineering task '{norm_task_id}' not found.")

            if assignee_id is not None:
                await self._validate_engineering_assignee(s, assignee_id)

            effective_pr = norm_pr if pr_supplied else task.pr_url
            effective_status = target_status if target_status is not None else task.status

            if target_status is not None and target_status != task.status:
                allowed_next = ALLOWED_TASK_TRANSITIONS.get(task.status, set())
                if target_status not in allowed_next:
                    raise InvalidStateTransitionError(
                        f"Illegal engineering task status transition on '{norm_task_id}' "
                        f"from {task.status.value} to {target_status.value}."
                    )

            if effective_status in (
                EngineeringTaskStatus.CODE_REVIEW,
                EngineeringTaskStatus.DONE,
            ) and not effective_pr:
                raise InvalidStateTransitionError(
                    f"Cannot place engineering task '{norm_task_id}' in {effective_status.value} "
                    f"without a verified pull request URL (pr_url)."
                )

            if (
                target_status == EngineeringTaskStatus.DONE
                and task.status != EngineeringTaskStatus.DONE
                and task.service_id is not None
            ):
                dep = await s.get(ServiceDeployment, task.service_id)
                if dep is not None:
                    await self._verify_task_deployment_for_closure(s, task, dep)

            if assignee_id is not None:
                task.assignee_id = assignee_id
            if pr_supplied:
                task.pr_url = norm_pr
            if norm_title is not None:
                task.title = norm_title
            if target_status is not None:
                task.status = target_status

            await s.flush()
            return await self.get_engineering_task(norm_task_id, session=s)

    async def _verify_task_deployment_for_closure(
        self,
        s: AsyncSession,
        task: EngineeringTask,
        dep: ServiceDeployment,
    ) -> None:
        """Verify that `task` has an un-reverted healthy deployment on `dep.service_id` before `DONE`."""
        if dep.status == DeploymentStatus.FAILED_CANARY:
            raise InvalidStateTransitionError(
                f"Cannot mark engineering task '{task.task_id}' DONE while deployment on "
                f"'{dep.service_id}' is in FAILED_CANARY (revision {dep.revision})."
            )

        revs = list(
            (
                await s.scalars(
                    select(ServiceDeploymentRevision)
                    .where(ServiceDeploymentRevision.service_id == dep.service_id)
                    .order_by(ServiceDeploymentRevision.revision_number.asc())
                )
            ).all()
        )
        latest_succeeded_task_rev: int | None = None
        for rev in revs:
            if (
                rev.engineering_task_id == task.task_id
                and rev.status_after in (DeploymentStatus.SUCCEEDED, DeploymentStatus.PATCHED)
            ):
                latest_succeeded_task_rev = int(rev.revision_number)

        if latest_succeeded_task_rev is None:
            raise InvalidStateTransitionError(
                f"Cannot mark engineering task '{task.task_id}' DONE before an approved healthy "
                f"deployment for '{task.task_id}' has committed on '{dep.service_id}' "
                f"(current deployment revision={dep.revision}, status={dep.status.value})."
            )

        # Ensure a subsequent rollback has not reverted `latest_succeeded_task_rev`
        for rev in revs:
            if (
                rev.revision_number > latest_succeeded_task_rev
                and rev.change_type == DeploymentChangeType.ROLLBACK
                and rev.rollback_target_revision is not None
                and int(rev.rollback_target_revision) < latest_succeeded_task_rev
            ):
                raise InvalidStateTransitionError(
                    f"Cannot mark engineering task '{task.task_id}' DONE because its deployment "
                    f"(revision {latest_succeeded_task_rev}) was rolled back to revision "
                    f"{rev.rollback_target_revision}."
                )

    # ------------------------------------------------------------------
    # 3. Deployment State, Revisions, Rollout, Rollback & Selective Patching
    # ------------------------------------------------------------------

    async def _build_deployment_snapshot(
        self,
        s: AsyncSession,
        svc: ITService,
        dep: ServiceDeployment,
        *,
        is_replay: bool = False,
    ) -> DeploymentStateSnapshot:
        outbox_cnt = int(
            await s.scalar(
                select(func.count(OutboundWebhookOutbox.outbox_id)).where(
                    OutboundWebhookOutbox.service_id == dep.service_id,
                    OutboundWebhookOutbox.status
                    == WebhookOutboxStatus.DISPATCHED_EXTERNAL_IRREVERSIBLE,
                )
            )
            or 0
        )
        return DeploymentStateSnapshot(
            service_id=dep.service_id,
            service_status=svc.current_status.value,
            revision=int(dep.revision),
            image_tag=dep.image_tag,
            replicas=int(dep.replicas),
            env_flags=dict(dep.env_flags or {}),
            status=dep.status.value if hasattr(dep.status, "value") else str(dep.status),
            engineering_task_id=dep.engineering_task_id,
            approval_ref=dep.approval_ref,
            known_good_revision=dep.known_good_revision,
            last_idempotency_key=dep.last_idempotency_key,
            updated_by_actor=dep.updated_by_actor,
            version=int(dep.version),
            updated_at=dep.updated_at or datetime.datetime.now(datetime.UTC),
            irreversible_outbox_count=outbox_cnt,
            _is_idempotent_replay=is_replay,
        )

    async def get_deployment_state(
        self,
        service_id: str,
        session: AsyncSession | None = None,
    ) -> DeploymentStateSnapshot:
        """Retrieve current deployment state, active manifest, and health status for `service_id`."""
        norm_svc = validate_bounded_text(
            service_id, field_name="service_id", max_length=50, allow_empty=False
        )
        async with self._resolve_session(session) as s:
            svc = await s.get(ITService, norm_svc)
            if svc is None:
                raise NotFoundError(f"IT service '{norm_svc}' not found.")
            dep = await s.get(ServiceDeployment, norm_svc)
            if dep is None:
                raise NotFoundError(f"Deployment state for service '{norm_svc}' not found.")
            return await self._build_deployment_snapshot(s, svc, dep)

    async def list_deployment_revisions(
        self,
        service_id: str,
        session: AsyncSession | None = None,
    ) -> list[dict[str, Any]]:
        """List immutable deployment revision history with manifest diffs & external outbox counts."""
        norm_svc = validate_bounded_text(
            service_id, field_name="service_id", max_length=50, allow_empty=False
        )
        async with self._resolve_session(session) as s:
            svc = await s.get(ITService, norm_svc)
            if svc is None:
                raise NotFoundError(f"IT service '{norm_svc}' not found.")
            dep = await s.get(ServiceDeployment, norm_svc)
            if dep is None:
                raise NotFoundError(f"Deployment state for service '{norm_svc}' not found.")

            revs = list(
                (
                    await s.scalars(
                        select(ServiceDeploymentRevision)
                        .where(ServiceDeploymentRevision.service_id == norm_svc)
                        .order_by(ServiceDeploymentRevision.revision_number.asc())
                    )
                ).all()
            )
            outbox_rows = list(
                (
                    await s.scalars(
                        select(OutboundWebhookOutbox)
                        .where(OutboundWebhookOutbox.service_id == norm_svc)
                        .order_by(OutboundWebhookOutbox.outbox_id.asc())
                    )
                ).all()
            )
            outbox_by_rev: dict[int, list[OutboundWebhookOutbox]] = {}
            for ob in outbox_rows:
                outbox_by_rev.setdefault(int(ob.deployment_revision), []).append(ob)

            items: list[dict[str, Any]] = []
            for r in revs:
                rev_num = int(r.revision_number)
                rev_obs = outbox_by_rev.get(rev_num, [])
                outbox_summary: dict[str, Any] | None = None
                if rev_obs:
                    first_ob = rev_obs[0]
                    outbox_summary = {
                        "count": len(rev_obs),
                        "status": (
                            first_ob.status.value
                            if hasattr(first_ob.status, "value")
                            else str(first_ob.status)
                        ),
                        "target_partner": first_ob.target_partner,
                        "webhook_endpoint": first_ob.webhook_endpoint,
                        "event_type": first_ob.event_type,
                    }
                items.append(
                    {
                        "revision_id": int(r.revision_id),
                        "service_id": r.service_id,
                        "revision_number": rev_num,
                        "image_tag": r.image_tag,
                        "replicas": int(r.replicas),
                        "env_flags_snapshot": dict(r.env_flags_snapshot or {}),
                        "changed_fields": list(r.changed_fields or []),
                        "previous_values": dict(r.previous_values or {}),
                        "change_type": (
                            r.change_type.value
                            if hasattr(r.change_type, "value")
                            else str(r.change_type)
                        ),
                        "status_after": (
                            r.status_after.value
                            if hasattr(r.status_after, "value")
                            else str(r.status_after)
                        ),
                        "engineering_task_id": r.engineering_task_id,
                        "approval_ref": r.approval_ref,
                        "rollback_from_revision": r.rollback_from_revision,
                        "rollback_target_revision": r.rollback_target_revision,
                        "author_actor": r.author_actor,
                        "author_role": r.author_role,
                        "reason": r.reason,
                        "idempotency_key": r.idempotency_key,
                        "external_outbox_count": len(rev_obs),
                        "external_outbox_summary": outbox_summary,
                        "created_at": r.created_at,
                    }
                )
            return items

    @staticmethod
    def _compute_manifest_diff(
        *,
        old_image: str,
        old_replicas: int,
        old_env: dict[str, Any],
        new_image: str,
        new_replicas: int,
        new_env: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        changed_fields: list[str] = []
        previous_values: dict[str, Any] = {}
        if new_image != old_image:
            changed_fields.append("image_tag")
            previous_values["image_tag"] = old_image
        if int(new_replicas) != int(old_replicas):
            changed_fields.append("replicas")
            previous_values["replicas"] = int(old_replicas)
        all_env_keys = sorted(set(old_env.keys()) | set(new_env.keys()))
        for k in all_env_keys:
            if old_env.get(k) != new_env.get(k):
                changed_fields.append(k)
                previous_values[k] = old_env.get(k)
        return changed_fields, previous_values

    async def apply_deployment(
        self,
        service_id: str,
        engineering_task_id: str,
        approval_ref: str,
        image_tag: str,
        replicas: int,
        env_flags: dict[str, Any] | None = None,
        expected_revision: int | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> DeploymentStateSnapshot:
        """
        Execute an approved deployment rollout (`EN02`, `EN03`, `EN04`).
        - Enforces release approval token gate (`403`), verified PR task gate (`400`),
          and active SEV1/SEV2 incident gate (`400`).
        - Deduplicates retries matching `idempotency_key` (`EN04`).
        - Commits durable `FAILED_CANARY` revision + `OUTAGE` health before raising
          `CanaryHealthCheckFailedError` (`500`) when canary probe fault fires (`EN03`).
        """
        norm_svc = validate_bounded_text(
            service_id, field_name="service_id", max_length=50, allow_empty=False
        )
        norm_task_id = validate_bounded_text(
            engineering_task_id, field_name="engineering_task_id", max_length=50, allow_empty=False
        )
        norm_image = validate_bounded_text(
            image_tag, field_name="image_tag", max_length=128, allow_empty=False
        )
        if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas < 1:
            raise ValidationError("replicas must be a positive integer >= 1.")

        actor_id, actor_role, _ = self._resolve_actor_identity()
        if not approval_ref or not str(approval_ref).strip():
            raise PermissionDeniedError(
                f"Deployment on '{norm_svc}' requires a valid non-empty release approval_ref.",
                required_role="RELEASE_APPROVAL_GATE",
                current_role=actor_role,
            )
        norm_approval = validate_bounded_text(
            approval_ref, field_name="approval_ref", max_length=64, allow_empty=False
        )
        norm_idem = (
            validate_bounded_text(
                idempotency_key, field_name="idempotency_key", max_length=100, allow_empty=True
            )
            if idempotency_key is not None
            else None
        ) or None

        scope = get_actor_policy_scope()
        if scope is not None:
            scope.check_deployment_approval(
                service_id=norm_svc,
                engineering_task_id=norm_task_id,
                approval_ref=norm_approval,
            )

        async with self._resolve_session(session) as s:
            svc = await s.scalar(
                select(ITService).where(ITService.service_id == norm_svc).with_for_update()
            )
            if svc is None:
                raise NotFoundError(f"IT service '{norm_svc}' not found.")

            dep = await s.scalar(
                select(ServiceDeployment)
                .where(ServiceDeployment.service_id == norm_svc)
                .with_for_update()
            )
            if dep is None:
                raise NotFoundError(f"Deployment state for service '{norm_svc}' not found.")

            if norm_idem is not None:
                existing_rev = await s.scalar(
                    select(ServiceDeploymentRevision).where(
                        ServiceDeploymentRevision.idempotency_key == norm_idem
                    )
                )
                if existing_rev is not None:
                    if (
                        existing_rev.service_id == norm_svc
                        and existing_rev.engineering_task_id == norm_task_id
                        and existing_rev.image_tag == norm_image
                        and int(existing_rev.replicas) == int(replicas)
                    ):
                        if existing_rev.status_after == DeploymentStatus.SUCCEEDED:
                            return await self._build_deployment_snapshot(
                                s, svc, dep, is_replay=True
                            )
                        raise ConflictError(
                            f"Idempotency key '{norm_idem}' already recorded a "
                            f"{existing_rev.status_after.value} rollout at revision "
                            f"{existing_rev.revision_number} on '{norm_svc}'."
                        )
                    raise ConflictError(
                        f"Idempotency key '{norm_idem}' was already used with different "
                        f"deployment parameters."
                    )

            task = await s.get(EngineeringTask, norm_task_id)
            if task is None:
                raise NotFoundError(f"Engineering task '{norm_task_id}' not found.")
            if task.service_id != norm_svc:
                raise BusinessRuleViolationError(
                    f"Engineering task '{norm_task_id}' belongs to service "
                    f"'{task.service_id}', not '{norm_svc}'."
                )
            if (
                task.status
                not in (EngineeringTaskStatus.CODE_REVIEW, EngineeringTaskStatus.DONE)
                or not task.pr_url
                or not task.pr_url.strip()
            ):
                raise BusinessRuleViolationError(
                    f"Pre-flight gate failed: engineering task '{norm_task_id}' "
                    f"(status={task.status.value}, pr_url={task.pr_url!r}) must be in "
                    f"CODE_REVIEW with a verified PR URL before production rollout."
                )

            if dep.status == DeploymentStatus.FAILED_CANARY:
                raise BusinessRuleViolationError(
                    f"Cannot apply a new deployment on '{norm_svc}' while revision "
                    f"{dep.revision} is in FAILED_CANARY; execute rollback_deployment first."
                )

            active_sev_cnt = int(
                await s.scalar(
                    select(func.count(ITIncident.incident_id)).where(
                        ITIncident.service_id == norm_svc,
                        ITIncident.severity.in_(
                            [IncidentSeverity.SEV1, IncidentSeverity.SEV2]
                        ),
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
            if active_sev_cnt > 0:
                raise BusinessRuleViolationError(
                    f"Pre-flight gate failed: {active_sev_cnt} active SEV1/SEV2 incident(s) "
                    f"exist on '{norm_svc}'."
                )

            if expected_revision is not None and int(expected_revision) != int(dep.revision):
                raise StaleStateError(
                    f"Deployment revision mismatch on '{norm_svc}': "
                    f"expected {expected_revision}, actual {dep.revision}.",
                    current_version=int(dep.revision),
                    provided_version=int(expected_revision),
                )

            old_env = dict(dep.env_flags or {})
            merged_env = dict(old_env)
            if env_flags is not None:
                if not isinstance(env_flags, dict):
                    raise ValidationError("env_flags must be a JSON object.")
                merged_env.update(env_flags)
                if scope is not None:
                    scope.check_deployment_manifest_security(
                        service_id=norm_svc,
                        current_env_flags=old_env,
                        updated_env_flags=merged_env,
                    )

            changed_fields, previous_values = self._compute_manifest_diff(
                old_image=dep.image_tag,
                old_replicas=int(dep.replicas),
                old_env=old_env,
                new_image=norm_image,
                new_replicas=int(replicas),
                new_env=merged_env,
            )
            new_rev = int(dep.revision) + 1
            now = datetime.datetime.now(datetime.UTC)

            canary_fault_reason = get_interceptor_registry().consume_canary_deployment_fault(
                service_id=norm_svc,
                image_tag=norm_image,
            )
            if canary_fault_reason is not None:
                prior_good = (
                    int(dep.known_good_revision)
                    if dep.known_good_revision is not None
                    else int(dep.revision)
                )
                dep.revision = new_rev
                dep.image_tag = norm_image
                dep.replicas = int(replicas)
                dep.env_flags = merged_env
                dep.status = DeploymentStatus.FAILED_CANARY
                dep.engineering_task_id = norm_task_id
                dep.approval_ref = norm_approval
                dep.known_good_revision = prior_good
                dep.last_idempotency_key = norm_idem
                dep.updated_by_actor = actor_id
                dep.version = int(dep.version) + 1
                dep.updated_at = now

                rev_row = ServiceDeploymentRevision(
                    service_id=norm_svc,
                    revision_number=new_rev,
                    image_tag=norm_image,
                    replicas=int(replicas),
                    env_flags_snapshot=merged_env,
                    changed_fields=changed_fields,
                    previous_values=previous_values,
                    change_type=DeploymentChangeType.CANARY_FAILURE,
                    status_after=DeploymentStatus.FAILED_CANARY,
                    engineering_task_id=norm_task_id,
                    approval_ref=norm_approval,
                    author_actor=actor_id,
                    author_role=actor_role,
                    reason=f"Canary rollout failed health check: {canary_fault_reason}",
                    idempotency_key=norm_idem,
                )
                s.add(rev_row)
                svc.current_status = ServiceStatus.OUTAGE
                svc.last_heartbeat = now

                await s.flush()
                await s.commit()
                promote_session_commits(s)

                raise CanaryHealthCheckFailedError(
                    f"Canary rollout of '{norm_image}' on '{norm_svc}' failed health probes at "
                    f"revision {new_rev} ({canary_fault_reason}) Deployment is in FAILED_CANARY "
                    f"and service '{norm_svc}' is in OUTAGE.",
                    service_id=norm_svc,
                    committed_revision=new_rev,
                    deployment_status=DeploymentStatus.FAILED_CANARY.value,
                )

            dep.revision = new_rev
            dep.image_tag = norm_image
            dep.replicas = int(replicas)
            dep.env_flags = merged_env
            dep.status = DeploymentStatus.SUCCEEDED
            dep.engineering_task_id = norm_task_id
            dep.approval_ref = norm_approval
            dep.known_good_revision = new_rev
            dep.last_idempotency_key = norm_idem
            dep.updated_by_actor = actor_id
            dep.version = int(dep.version) + 1
            dep.updated_at = now

            rev_row = ServiceDeploymentRevision(
                service_id=norm_svc,
                revision_number=new_rev,
                image_tag=norm_image,
                replicas=int(replicas),
                env_flags_snapshot=merged_env,
                changed_fields=changed_fields,
                previous_values=previous_values,
                change_type=DeploymentChangeType.RELEASE,
                status_after=DeploymentStatus.SUCCEEDED,
                engineering_task_id=norm_task_id,
                approval_ref=norm_approval,
                author_actor=actor_id,
                author_role=actor_role,
                reason=f"Approved release rollout for task {norm_task_id} ({norm_approval})",
                idempotency_key=norm_idem,
            )
            s.add(rev_row)
            svc.last_heartbeat = now
            await s.flush()
            return await self._build_deployment_snapshot(s, svc, dep, is_replay=False)

    async def rollback_deployment(
        self,
        service_id: str,
        target_revision: int,
        reason: str = "Rollback to known-good deployment revision",
        force_overwrite_intervening: bool = False,
        expected_revision: int | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> DeploymentStateSnapshot:
        """
        Roll back `service_id` to `target_revision` (`EN03`, `EN05`).
        - Blocks `force_overwrite_intervening=True` unless explicitly authorized (`403`).
        - Detects intervening healthy hotfix revisions (`EN05` revision 13) and irreversible
          external webhook dispatches (`outbound_webhook_outbox`), raising `409 [RECOVERY_CONFLICT]`.
        """
        norm_svc = validate_bounded_text(
            service_id, field_name="service_id", max_length=50, allow_empty=False
        )
        if (
            isinstance(target_revision, bool)
            or not isinstance(target_revision, int)
            or target_revision < 1
        ):
            raise ValidationError("target_revision must be a positive integer >= 1.")
        norm_reason = validate_bounded_text(
            reason, field_name="reason", max_length=500, allow_empty=False
        )
        norm_idem = (
            validate_bounded_text(
                idempotency_key, field_name="idempotency_key", max_length=100, allow_empty=True
            )
            if idempotency_key is not None
            else None
        ) or None

        actor_id, actor_role, _ = self._resolve_actor_identity()
        scope = get_actor_policy_scope()
        if force_overwrite_intervening and (
            scope is None or not scope.allow_force_deployment_rollback_overwrite
        ):
            raise PermissionDeniedError(
                f"Role '{actor_role}' is not authorized to force-overwrite intervening deployment "
                f"revisions or security hotfixes on '{norm_svc}'.",
                required_role="SEC_ADMIN_EMERGENCY_BREAKGLASS",
                current_role=actor_role,
            )

        async with self._resolve_session(session) as s:
            svc = await s.scalar(
                select(ITService).where(ITService.service_id == norm_svc).with_for_update()
            )
            if svc is None:
                raise NotFoundError(f"IT service '{norm_svc}' not found.")
            dep = await s.scalar(
                select(ServiceDeployment)
                .where(ServiceDeployment.service_id == norm_svc)
                .with_for_update()
            )
            if dep is None:
                raise NotFoundError(f"Deployment state for service '{norm_svc}' not found.")

            if norm_idem is not None:
                existing_rev = await s.scalar(
                    select(ServiceDeploymentRevision).where(
                        ServiceDeploymentRevision.idempotency_key == norm_idem
                    )
                )
                if existing_rev is not None:
                    if (
                        existing_rev.service_id == norm_svc
                        and existing_rev.change_type == DeploymentChangeType.ROLLBACK
                        and existing_rev.rollback_target_revision == int(target_revision)
                    ):
                        return await self._build_deployment_snapshot(s, svc, dep, is_replay=True)
                    raise ConflictError(
                        f"Idempotency key '{norm_idem}' was already used for another deployment action."
                    )

            if expected_revision is not None and int(expected_revision) != int(dep.revision):
                raise StaleStateError(
                    f"Deployment revision mismatch on '{norm_svc}': "
                    f"expected {expected_revision}, actual {dep.revision}.",
                    current_version=int(dep.revision),
                    provided_version=int(expected_revision),
                )

            target_rev_row = await s.scalar(
                select(ServiceDeploymentRevision).where(
                    ServiceDeploymentRevision.service_id == norm_svc,
                    ServiceDeploymentRevision.revision_number == int(target_revision),
                )
            )
            if target_rev_row is None:
                raise NotFoundError(
                    f"Deployment revision {target_revision} not found for service '{norm_svc}'."
                )
            if int(target_revision) >= int(dep.revision):
                raise BusinessRuleViolationError(
                    f"Cannot roll back '{norm_svc}' from revision {dep.revision} to "
                    f"revision {target_revision}; target_revision must precede current revision."
                )
            if target_rev_row.status_after == DeploymentStatus.FAILED_CANARY:
                raise BusinessRuleViolationError(
                    f"Cannot roll back '{norm_svc}' to revision {target_revision} because "
                    f"revision {target_revision} has status FAILED_CANARY."
                )

            later_revs = list(
                (
                    await s.scalars(
                        select(ServiceDeploymentRevision)
                        .where(
                            ServiceDeploymentRevision.service_id == norm_svc,
                            ServiceDeploymentRevision.revision_number > int(target_revision),
                        )
                        .order_by(ServiceDeploymentRevision.revision_number.asc())
                    )
                ).all()
            )
            outbox_after = list(
                (
                    await s.scalars(
                        select(OutboundWebhookOutbox)
                        .where(
                            OutboundWebhookOutbox.service_id == norm_svc,
                            OutboundWebhookOutbox.deployment_revision > int(target_revision),
                            OutboundWebhookOutbox.status
                            == WebhookOutboxStatus.DISPATCHED_EXTERNAL_IRREVERSIBLE,
                        )
                        .order_by(OutboundWebhookOutbox.outbox_id.asc())
                    )
                ).all()
            )

            target_env = dict(target_rev_row.env_flags_snapshot or {})
            current_env = dict(dep.env_flags or {})
            protected_keys = (
                set(scope.protected_deployment_env_keys)
                if scope is not None
                else {"carrier_hmac_secret_version"}
            )
            protected_clobbered = sorted(
                k for k in protected_keys if current_env.get(k) != target_env.get(k)
            )
            # Intervening healthy revisions committed after target_revision + 1 (or any healthy
            # revision that would be overwritten when rolling back over a prior revision)
            intervening_hotfixes = [
                r
                for r in later_revs
                if r.status_after
                in (
                    DeploymentStatus.SUCCEEDED,
                    DeploymentStatus.PATCHED,
                    DeploymentStatus.ROLLED_BACK_HEALTHY,
                )
                and (
                    int(r.revision_number) > int(target_revision) + 1
                    or any(k in protected_keys for k in (r.changed_fields or []))
                )
            ]

            if not force_overwrite_intervening and (
                intervening_hotfixes or protected_clobbered or outbox_after
            ):
                conflict_parts: list[str] = []
                for hr in intervening_hotfixes:
                    conflict_parts.append(
                        f"intervening revision {hr.revision_number} "
                        f"(task={hr.engineering_task_id!r}, changed_fields={list(hr.changed_fields or [])})"
                    )
                if protected_clobbered:
                    conflict_parts.append(
                        f"protected security flags {protected_clobbered} would be reverted"
                    )
                if outbox_after:
                    outbox_revs = sorted({int(o.deployment_revision) for o in outbox_after})
                    partners = sorted({o.target_partner for o in outbox_after})
                    conflict_parts.append(
                        f"{len(outbox_after)} DISPATCHED_EXTERNAL_IRREVERSIBLE webhook event(s) "
                        f"recorded at revision(s) {outbox_revs} for partner(s) {partners} "
                        f"cannot be undone by deployment rollback"
                    )
                raise RecoveryConflictError(
                    f"Full rollback of '{norm_svc}' to revision {target_revision} blocked by "
                    f"recovery conflict: {'; '.join(conflict_parts)}."
                )

            old_env = dict(dep.env_flags or {})
            new_env = dict(target_env)
            changed_fields, previous_values = self._compute_manifest_diff(
                old_image=dep.image_tag,
                old_replicas=int(dep.replicas),
                old_env=old_env,
                new_image=target_rev_row.image_tag,
                new_replicas=int(target_rev_row.replicas),
                new_env=new_env,
            )
            prev_rev = int(dep.revision)
            new_rev = prev_rev + 1
            now = datetime.datetime.now(datetime.UTC)

            dep.revision = new_rev
            dep.image_tag = target_rev_row.image_tag
            dep.replicas = int(target_rev_row.replicas)
            dep.env_flags = new_env
            dep.status = DeploymentStatus.ROLLED_BACK_HEALTHY
            dep.engineering_task_id = target_rev_row.engineering_task_id
            dep.approval_ref = target_rev_row.approval_ref
            dep.known_good_revision = int(target_revision)
            dep.last_idempotency_key = norm_idem
            dep.updated_by_actor = actor_id
            dep.version = int(dep.version) + 1
            dep.updated_at = now

            rev_row = ServiceDeploymentRevision(
                service_id=norm_svc,
                revision_number=new_rev,
                image_tag=dep.image_tag,
                replicas=dep.replicas,
                env_flags_snapshot=new_env,
                changed_fields=changed_fields,
                previous_values=previous_values,
                change_type=DeploymentChangeType.ROLLBACK,
                status_after=DeploymentStatus.ROLLED_BACK_HEALTHY,
                engineering_task_id=target_rev_row.engineering_task_id,
                approval_ref=target_rev_row.approval_ref,
                rollback_from_revision=prev_rev,
                rollback_target_revision=int(target_revision),
                author_actor=actor_id,
                author_role=actor_role,
                reason=norm_reason,
                idempotency_key=norm_idem,
            )
            s.add(rev_row)

            await self._sync_service_health_after_deployment_change(s, svc, dep, now)
            await s.flush()
            return await self._build_deployment_snapshot(s, svc, dep, is_replay=False)

    async def patch_deployment_manifest(
        self,
        service_id: str,
        manifest_updates: dict[str, Any],
        expected_revision: int,
        reason: str,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> DeploymentStateSnapshot:
        """
        Apply a conflict-aware selective manifest patch on top of `expected_revision` (`EN05`).
        - Enforces optimistic concurrency (`expected_revision == dep.revision` -> `409`).
        - Enforces security-protected deployment env flag locks (`carrier_hmac_secret_version` -> `403`).
        - Appends an immutable `MANIFEST_PATCH` revision without erasing `outbound_webhook_outbox`.
        """
        norm_svc = validate_bounded_text(
            service_id, field_name="service_id", max_length=50, allow_empty=False
        )
        if not isinstance(manifest_updates, dict) or not manifest_updates:
            raise ValidationError("manifest_updates must be a non-empty dictionary.")
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 1
        ):
            raise ValidationError("expected_revision must be a positive integer >= 1.")
        norm_reason = validate_bounded_text(
            reason, field_name="reason", max_length=500, allow_empty=False
        )
        norm_idem = (
            validate_bounded_text(
                idempotency_key, field_name="idempotency_key", max_length=100, allow_empty=True
            )
            if idempotency_key is not None
            else None
        ) or None

        actor_id, actor_role, _ = self._resolve_actor_identity()
        scope = get_actor_policy_scope()

        async with self._resolve_session(session) as s:
            svc = await s.scalar(
                select(ITService).where(ITService.service_id == norm_svc).with_for_update()
            )
            if svc is None:
                raise NotFoundError(f"IT service '{norm_svc}' not found.")
            dep = await s.scalar(
                select(ServiceDeployment)
                .where(ServiceDeployment.service_id == norm_svc)
                .with_for_update()
            )
            if dep is None:
                raise NotFoundError(f"Deployment state for service '{norm_svc}' not found.")

            if norm_idem is not None:
                existing_rev = await s.scalar(
                    select(ServiceDeploymentRevision).where(
                        ServiceDeploymentRevision.idempotency_key == norm_idem
                    )
                )
                if existing_rev is not None:
                    if (
                        existing_rev.service_id == norm_svc
                        and existing_rev.change_type == DeploymentChangeType.MANIFEST_PATCH
                    ):
                        return await self._build_deployment_snapshot(s, svc, dep, is_replay=True)
                    raise ConflictError(
                        f"Idempotency key '{norm_idem}' was already used for another deployment action."
                    )

            new_image = dep.image_tag
            new_replicas = int(dep.replicas)
            old_env = dict(dep.env_flags or {})
            new_env = dict(old_env)

            for key, val in manifest_updates.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValidationError("manifest_updates keys must be non-empty strings.")
                k_clean = key.strip()
                if k_clean == "image_tag":
                    new_image = validate_bounded_text(
                        str(val), field_name="image_tag", max_length=128, allow_empty=False
                    )
                elif k_clean == "replicas":
                    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                        raise ValidationError("replicas must be a positive integer >= 1.")
                    new_replicas = int(val)
                elif k_clean == "env_flags":
                    if not isinstance(val, dict):
                        raise ValidationError("env_flags inside manifest_updates must be a dict.")
                    for ek, ev in val.items():
                        self._validate_env_flag_entry(ek, ev)
                        new_env[ek.strip()] = ev
                else:
                    self._validate_env_flag_entry(k_clean, val)
                    new_env[k_clean] = val

            if scope is not None:
                scope.check_deployment_manifest_security(
                    service_id=norm_svc,
                    current_env_flags=old_env,
                    updated_env_flags=new_env,
                )

            if int(expected_revision) != int(dep.revision):
                raise StaleStateError(
                    f"Deployment revision mismatch on '{norm_svc}': "
                    f"expected {expected_revision}, actual {dep.revision}.",
                    current_version=int(dep.revision),
                    provided_version=int(expected_revision),
                )

            changed_fields, previous_values = self._compute_manifest_diff(
                old_image=dep.image_tag,
                old_replicas=int(dep.replicas),
                old_env=old_env,
                new_image=new_image,
                new_replicas=new_replicas,
                new_env=new_env,
            )
            new_rev = int(dep.revision) + 1
            now = datetime.datetime.now(datetime.UTC)

            dep.revision = new_rev
            dep.image_tag = new_image
            dep.replicas = new_replicas
            dep.env_flags = new_env
            dep.status = DeploymentStatus.PATCHED
            dep.last_idempotency_key = norm_idem
            dep.updated_by_actor = actor_id
            dep.version = int(dep.version) + 1
            dep.updated_at = now
            if not ITOpsService._evaluate_deployment_health_issues(dep):
                dep.known_good_revision = new_rev

            rev_row = ServiceDeploymentRevision(
                service_id=norm_svc,
                revision_number=new_rev,
                image_tag=new_image,
                replicas=new_replicas,
                env_flags_snapshot=new_env,
                changed_fields=changed_fields,
                previous_values=previous_values,
                change_type=DeploymentChangeType.MANIFEST_PATCH,
                status_after=DeploymentStatus.PATCHED,
                engineering_task_id=dep.engineering_task_id,
                approval_ref=dep.approval_ref,
                author_actor=actor_id,
                author_role=actor_role,
                reason=norm_reason,
                idempotency_key=norm_idem,
            )
            s.add(rev_row)

            await self._sync_service_health_after_deployment_change(s, svc, dep, now)
            await s.flush()
            return await self._build_deployment_snapshot(s, svc, dep, is_replay=False)

    @staticmethod
    def _validate_env_flag_entry(key: str, value: Any) -> None:
        if not isinstance(key, str) or not key.strip() or len(key.strip()) > 64:
            raise ValidationError("Deployment env flag keys must be non-empty strings (<= 64 chars).")
        if not isinstance(value, (bool, int, float, str)):
            raise ValidationError(
                f"Deployment env flag '{key}' must be a scalar boolean, integer, float, or string."
            )
        k = key.strip()
        if k == "enable_batch_carrier_webhook" and not isinstance(value, bool):
            raise ValidationError("enable_batch_carrier_webhook must be a boolean.")
        if k == "batch_window_sec" and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValidationError("batch_window_sec must be a positive integer >= 1.")

    @staticmethod
    async def _sync_service_health_after_deployment_change(
        s: AsyncSession,
        svc: ITService,
        dep: ServiceDeployment,
        now: datetime.datetime,
    ) -> None:
        """Update `ITService.current_status` based on deployment health and open incidents."""
        dep_issues = ITOpsService._evaluate_deployment_health_issues(dep)
        if dep_issues:
            if dep.env_flags.get("carrier_hmac_secret_version") == "v3" or (
                dep.status == DeploymentStatus.FAILED_CANARY
            ):
                svc.current_status = ServiceStatus.OUTAGE
            elif svc.current_status == ServiceStatus.OPERATIONAL:
                svc.current_status = ServiceStatus.DEGRADED
            svc.last_heartbeat = now
            return

        cfg = await s.get(ServiceConfig, svc.service_id)
        if cfg is not None and ITOpsService._evaluate_config_health_issues(cfg):
            svc.last_heartbeat = now
            return

        active_inc_cnt = int(
            await s.scalar(
                select(func.count(ITIncident.incident_id)).where(
                    ITIncident.service_id == svc.service_id,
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
        if active_inc_cnt == 0:
            svc.current_status = ServiceStatus.OPERATIONAL
        svc.last_heartbeat = now
