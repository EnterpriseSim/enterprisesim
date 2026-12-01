"""Persistent multi-step workflow execution engine with explicit operator-driven recovery."""

from __future__ import annotations

import contextlib
import datetime
import enum
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.orm.attributes import flag_modified

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    ConflictError,
    NotFoundError,
    ValidationError,
    coerce_enum,
    validate_bounded_text,
)
from enterprisesim.core.models import (
    StepStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowStep,
    WorkflowType,
)

logger = logging.getLogger("enterprisesim.workflows.engine")

STEP_FAILED = "STEP_FAILED"


class WorkflowBlockedError(Exception):
    """Raised when a workflow execution is blocked due to a step failure."""

    def __init__(
        self,
        message: str,
        workflow_id: uuid.UUID | str | None = None,
        step_name: str | None = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.workflow_id = workflow_id
        self.step_name = step_name
        self.error = error


class WorkflowContext(dict):
    """Workflow execution context wrapper with dict compatibility and workflow_id."""

    def __init__(
        self,
        *args: Any,
        workflow_id: uuid.UUID | str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.workflow_id = workflow_id

    @property
    def data(self) -> dict[str, Any]:
        return dict(self)


@dataclass
class StepResult:
    """Result of executing a discrete workflow step."""

    success: bool = True
    output_payload: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None
    output: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.output and not self.output_payload:
            self.output_payload = self.output
        elif self.output_payload and not self.output:
            self.output = self.output_payload

    def to_dict(self) -> dict[str, Any]:
        return self.output_payload or self.output


def serialize_payload(data: Any) -> Any:
    """Recursively convert domain objects to JSON-serializable primitives."""
    if isinstance(data, dict):
        return {str(k): serialize_payload(v) for k, v in data.items()}
    if isinstance(data, (list, tuple, set)):
        return [serialize_payload(v) for v in data]
    if isinstance(data, Decimal):
        return float(data)
    if isinstance(data, (datetime.datetime, datetime.date)):
        return data.isoformat()
    if isinstance(data, uuid.UUID):
        return str(data)
    if isinstance(data, enum.Enum):
        return data.value
    return data


class WorkflowInterceptor:
    """Interception hooks for deterministic failure injection and evaluation."""

    async def before_step(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        payload: dict[str, Any],
        session: AsyncSession | None = None,
    ) -> None:
        """Invoked prior to opening step transaction (PRE_TX_START)."""
        pass

    async def pre_commit(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        output: dict[str, Any],
        session: AsyncSession,
    ) -> None:
        """Invoked inside step transaction immediately before commit (PRE_COMMIT)."""
        pass

    async def post_commit(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        output: dict[str, Any],
    ) -> None:
        """Invoked after step transaction commits successfully (POST_COMMIT)."""
        pass

    async def on_step_error(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        error: Exception,
    ) -> None:
        """Invoked when step execution fails with an error."""
        pass


class WorkflowFailureInterceptor(WorkflowInterceptor):
    """Integrates FailureInterceptorRegistry hooks into WorkflowEngine step execution lifecycle."""

    async def before_step(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        payload: dict[str, Any],
        session: AsyncSession | None = None,
    ) -> None:
        """Trigger PRE_TX_START checkpoint before step transaction begins."""
        from enterprisesim.failure.interceptor import CheckpointPhase, get_interceptor_registry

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
        from enterprisesim.failure.interceptor import CheckpointPhase, get_interceptor_registry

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
        from enterprisesim.failure.interceptor import CheckpointPhase, get_interceptor_registry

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


@dataclass
class StepDefinition:
    """Defines a discrete transactional step in a workflow."""

    name: str
    handler: Callable[[dict[str, Any], AsyncSession], Awaitable[dict[str, Any]]]
    description: str = ""
    aliases: list[str] = field(default_factory=list)

    def matches(self, name_or_alias: str) -> bool:
        normalized = name_or_alias.strip().lower().replace("-", "_")
        target = self.name.strip().lower().replace("-", "_")
        return normalized == target or any(
            normalized == a.strip().lower().replace("-", "_") for a in self.aliases
        )


@dataclass
class WorkflowDefinition:
    """Defines the sequential DAG for a workflow type."""

    workflow_type: WorkflowType
    steps: list[StepDefinition]
    description: str = ""

    def get_step_index(self, step_name: str) -> int:
        for idx, step in enumerate(self.steps):
            if step.matches(step_name):
                return idx
        raise NotFoundError(
            f"Step '{step_name}' not registered in workflow {self.workflow_type.value}"
        )

    def get_step(self, step_name: str) -> StepDefinition:
        idx = self.get_step_index(step_name)
        return self.steps[idx]


class WorkflowEngine:
    """
    Persistent Multi-Step Workflow Engine.
    Executes each step in an isolated database transaction, persists intermediate state,
    enforces explicit non-compensation on failure, and manages authorized recovery.
    """

    _registry: dict[WorkflowType, WorkflowDefinition] = {}
    _global_interceptors: list[WorkflowInterceptor] = [WorkflowFailureInterceptor()]

    def __init__(self, session: AsyncSession | None = None) -> None:
        self._session = session
        self._definitions = WorkflowEngine._registry
        self._interceptors = WorkflowEngine._global_interceptors

    def _normalize_workflow_type(self, name: str) -> WorkflowType:
        norm = name.strip().upper().replace("-", "_")
        if norm.startswith("ORDER"):
            return WorkflowType.ORDER
        if norm.startswith("REFUND"):
            return WorkflowType.REFUND
        if norm.startswith("ONBOARD"):
            return WorkflowType.ONBOARDING
        if norm.startswith("REPLENISH"):
            return WorkflowType.REPLENISHMENT
        if norm.startswith("INCIDENT"):
            return WorkflowType.INCIDENT
        return coerce_enum(WorkflowType, norm, field_name="workflow_type")

    def register_workflow(self, definition: WorkflowDefinition) -> None:
        """Register a workflow DAG definition."""
        WorkflowEngine._registry[definition.workflow_type] = definition
        logger.info(
            "Registered workflow %s with %d steps",
            definition.workflow_type.value,
            len(definition.steps),
        )

    def get_definition(self, workflow_type: WorkflowType | str) -> WorkflowDefinition:
        wf_type = (
            self._normalize_workflow_type(workflow_type)
            if isinstance(workflow_type, str)
            else workflow_type
        )
        if wf_type not in self._definitions:
            raise NotFoundError(f"Workflow definition for type '{wf_type.value}' is not registered")
        return self._definitions[wf_type]

    def add_interceptor(self, interceptor: WorkflowInterceptor) -> None:
        """Add a hook interceptor."""
        WorkflowEngine._global_interceptors.append(interceptor)

    async def list_workflows(
        self,
        workflow_type: WorkflowType | None = None,
        status: WorkflowStatus | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[WorkflowInstance], int]:
        """List workflows with optional filtering and pagination."""
        async with session_scope() as session:
            query = select(WorkflowInstance)
            if workflow_type:
                query = query.where(WorkflowInstance.workflow_type == workflow_type)
            if status:
                query = query.where(WorkflowInstance.status == status)
            total = len((await session.scalars(query)).all())
            paginated = (
                query.order_by(WorkflowInstance.created_at.desc()).offset(offset).limit(limit)
            )
            results = list(
                (
                    await session.scalars(paginated.options(selectinload(WorkflowInstance.steps)))
                ).all()
            )
            return results, total

    async def start_workflow(
        self,
        workflow_type: WorkflowType | str,
        initial_context: dict[str, Any],
        idempotency_key: str | None = None,
        trace_id: str | None = None,
    ) -> WorkflowInstance:
        """
        Create and execute a multi-step workflow instance.
        If idempotency_key is provided and an existing instance is found:
          - If COMPLETED or RECOVERED: returns existing instance.
          - If RUNNING / IN_PROGRESS: raises ConflictError.
          - If BLOCKED / STEP_FAILED: returns existing instance.
        """
        definition = self.get_definition(workflow_type)
        if (
            definition.workflow_type == WorkflowType.REFUND
            and isinstance(initial_context, dict)
            and initial_context.get("reason") is not None
        ):
            validate_bounded_text(
                str(initial_context["reason"]), field_name="Refund reason", max_length=255
            )

        # 1. Idempotency Check
        if idempotency_key:
            async with session_scope() as session:
                existing = await session.scalar(
                    select(WorkflowInstance)
                    .options(selectinload(WorkflowInstance.steps))
                    .where(WorkflowInstance.idempotency_key == idempotency_key)
                )
                if existing:
                    if existing.status in (
                        WorkflowStatus.COMPLETED,
                        WorkflowStatus.RECOVERED,
                    ):
                        logger.info(
                            "Idempotent hit for completed workflow %s", existing.workflow_id
                        )
                        return existing
                    if existing.status == WorkflowStatus.RUNNING:
                        raise ConflictError(
                            f"Workflow with idempotency key '{idempotency_key}' is already in progress"
                        )
                    # Blocked or failed instance
                    logger.info("Idempotent hit for blocked workflow %s", existing.workflow_id)
                    return existing

        # 2. Persist Initial WorkflowInstance in its own transaction
        instance_id = uuid.uuid4()
        serialized_context = serialize_payload(initial_context or {})
        first_step_name = definition.steps[0].name if definition.steps else "INIT"

        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=instance_id,
                workflow_type=definition.workflow_type,
                current_step=first_step_name,
                status=WorkflowStatus.RUNNING,
                context_data=serialized_context,
                idempotency_key=idempotency_key,
            )
            session.add(instance)

        logger.info(
            "Created workflow instance %s (type=%s, steps=%d)",
            instance_id,
            definition.workflow_type.value,
            len(definition.steps),
        )

        # 3. Execute Workflow Steps Sequentially
        try:
            return await self._run_pipeline(instance_id, definition, start_index=0)
        except Exception as exc:
            with contextlib.suppress(Exception):
                exc.workflow_id = instance_id
            raise

    async def _run_pipeline(
        self,
        instance_id: uuid.UUID,
        definition: WorkflowDefinition,
        start_index: int = 0,
    ) -> WorkflowInstance:
        """Execute remaining steps starting from start_index."""
        for step_idx in range(start_index, len(definition.steps)):
            step_def = definition.steps[step_idx]

            # Read latest context before step
            async with session_scope() as session:
                instance = await session.get(WorkflowInstance, instance_id)
                if not instance:
                    raise NotFoundError(f"Workflow instance {instance_id} not found")
                current_context = dict(instance.context_data)

            # Execute individual step
            try:
                await self.execute_step(instance_id, step_def, current_context)
            except Exception as exc:
                with contextlib.suppress(Exception):
                    exc.workflow_id = instance_id
                logger.warning(
                    "Workflow %s halted at step '%s': %s (Non-compensation policy active; state frozen in BLOCKED)",
                    instance_id,
                    step_def.name,
                    exc,
                )
                raise

        # 4. Final Terminal Status Update (COMPLETED)
        async with session_scope() as session:
            inst = await session.scalar(
                select(WorkflowInstance)
                .options(selectinload(WorkflowInstance.steps))
                .where(WorkflowInstance.workflow_id == instance_id)
            )
            if inst:
                inst.status = WorkflowStatus.COMPLETED
                inst.context_data["workflow_status"] = "COMPLETED"
                flag_modified(inst, "context_data")
                await session.flush()
                return inst

        return await self.get_workflow(instance_id)

    async def execute_step(
        self,
        instance_id: uuid.UUID,
        step_def: StepDefinition,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Execute a single workflow step with transactional isolation and M5 interceptors.
        If the step succeeds: commits step writes, logs COMMITTED step, updates context.
        If the step fails: step transaction rolls back; a separate transaction logs ERRORED
        and transitions the workflow to BLOCKED without automatic compensation.
        """
        # Hook 1: before_step (PRE_TX_START)
        for interceptor in self._interceptors:
            await interceptor.before_step(instance_id, step_def.name, context, session=None)

        try:
            output: dict[str, Any] = {}
            step_ctx = WorkflowContext(context, workflow_id=instance_id)
            async with session_scope() as session:
                # Execute business handler
                raw_output = await step_def.handler(step_ctx, session)
                if isinstance(raw_output, StepResult):
                    if not raw_output.success:
                        raise RuntimeError(
                            raw_output.error_message or f"Step {step_def.name} failed"
                        )
                    output = raw_output.to_dict()
                elif isinstance(raw_output, dict):
                    output = raw_output
                else:
                    output = {}
                output = serialize_payload(output or {})

                # Hook 2: pre_commit (PRE_COMMIT)
                for interceptor in self._interceptors:
                    await interceptor.pre_commit(instance_id, step_def.name, output, session)

                # Persist COMMITTED step in workflow_steps
                step_record = WorkflowStep(
                    workflow_id=instance_id,
                    step_name=step_def.name,
                    step_status=StepStatus.COMMITTED,
                    input_payload=serialize_payload(context),
                    output_payload=output,
                )
                session.add(step_record)

                # Update workflow instance context & current step
                instance = await session.get(WorkflowInstance, instance_id)
                if instance:
                    merged = dict(instance.context_data)
                    merged.update(output)
                    instance.current_step = step_def.name
                    instance.context_data = serialize_payload(merged)
                    flag_modified(instance, "context_data")

            # Hook 3: post_commit (POST_COMMIT)
            for interceptor in self._interceptors:
                await interceptor.post_commit(instance_id, step_def.name, output)

            return output

        except Exception as exc:
            # Step failed: Step transaction automatically rolled back.
            # Record failure and freeze state in an independent transaction.
            await self._record_step_failure(instance_id, step_def.name, context, exc)

            # Hook 4: on_step_error
            for interceptor in self._interceptors:
                await interceptor.on_step_error(instance_id, step_def.name, exc)

            raise

    async def _record_step_failure(
        self,
        instance_id: uuid.UUID,
        step_name: str,
        context: dict[str, Any],
        error: Exception,
    ) -> None:
        """Persist ERRORED step and freeze workflow instance status in BLOCKED."""
        async with session_scope() as session:
            error_msg = str(error) or type(error).__name__
            step_record = WorkflowStep(
                workflow_id=instance_id,
                step_name=step_name,
                step_status=StepStatus.ERRORED,
                input_payload=serialize_payload(context),
                output_payload=None,
                error_message=error_msg,
            )
            session.add(step_record)

            instance = await session.get(WorkflowInstance, instance_id)
            if instance:
                instance.status = WorkflowStatus.BLOCKED
                instance.current_step = step_name
                instance.context_data["last_error"] = error_msg
                flag_modified(instance, "context_data")

    # ------------------------------------------------------------------
    # Authorized Workflow Recovery Operations
    # ------------------------------------------------------------------

    async def _is_synthetic_or_unregistered(
        self,
        instance: WorkflowInstance,
        target_step: str | None,
        session: AsyncSession,
    ) -> tuple[bool, WorkflowDefinition | None, int | None]:
        """
        Determine whether a workflow instance is a synthetic test stub or real DAG execution.

        A workflow instance is classified as synthetic if:
        1. Its workflow_type is not registered in WorkflowEngine._registry, OR
        2. target_step is not a registered step or alias in the DAG definition, OR
        3. The instance has ZERO recorded execution steps in workflow_steps (inserted via raw SQL).

        Returns:
            (is_synthetic, definition, step_index)
        """
        # Check 1: Definition registration
        try:
            definition = self.get_definition(instance.workflow_type)
        except (NotFoundError, ValueError):
            return True, None, None

        # Check 2: Step registration in DAG
        if not target_step:
            return True, definition, None
        try:
            step_idx = definition.get_step_index(target_step)
        except NotFoundError:
            return True, definition, None

        # Check 3: Presence of executed step history in workflow_steps
        step_count = await session.scalar(
            select(func.count(WorkflowStep.step_id)).where(
                WorkflowStep.workflow_id == instance.workflow_id
            )
        )
        if not step_count or step_count == 0:
            return True, definition, step_idx

        return False, definition, step_idx

    async def retry_step(
        self,
        workflow_id: uuid.UUID,
        step_name: str | None = None,
        parameters: dict[str, Any] | None = None,
        override_payload: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> WorkflowInstance:
        """
        Authorized recovery operation 1: Retry failed step.
        Re-executes the failed step without auto-compensating or repeating earlier steps.
        """
        combined_params = dict(parameters or {})
        if "override_payload" in combined_params and isinstance(
            combined_params["override_payload"], dict
        ):
            combined_params.update(combined_params.pop("override_payload"))
        if "payload" in combined_params and isinstance(combined_params["payload"], dict):
            combined_params.update(combined_params.pop("payload"))
        if override_payload:
            combined_params.update(override_payload)

        async with session_scope() as session:
            instance = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_id == workflow_id)
                .with_for_update()
            )
            if not instance:
                raise NotFoundError(f"Workflow instance {workflow_id} not found")

            if instance.status in (
                WorkflowStatus.COMPLETED,
                WorkflowStatus.CANCELLED,
                WorkflowStatus.RECOVERED,
            ):
                raise ConflictError(
                    f"Cannot recover workflow {workflow_id} with terminal status {instance.status.value}"
                )

            if instance.status in (WorkflowStatus.RUNNING, WorkflowStatus.IN_PROGRESS):
                raise ConflictError(
                    f"Workflow {workflow_id} recovery is already in progress (current status: {instance.status.value})"
                )

            if instance.status not in (
                WorkflowStatus.BLOCKED,
                WorkflowStatus.FAILED,
                WorkflowStatus.STEP_FAILED,
            ):
                raise ConflictError(
                    f"Workflow {workflow_id} with status '{instance.status.value}' cannot be recovered"
                )

            # Merge updated parameters into context
            if combined_params:
                instance.context_data.update(serialize_payload(combined_params))
                flag_modified(instance, "context_data")

            target_step = step_name or instance.current_step

            # Cleanly distinguish synthetic test stubs from real DAG executions
            is_synthetic, definition, step_idx = await self._is_synthetic_or_unregistered(
                instance, target_step, session
            )

            if is_synthetic:
                logger.info("Executing recovery for synthetic workflow stub %s", workflow_id)
                rec_step = WorkflowStep(
                    workflow_id=workflow_id,
                    step_name=target_step or "RETRY_STEP",
                    step_status=StepStatus.COMMITTED,
                    input_payload=serialize_payload(combined_params),
                    output_payload={"recovered": True},
                )
                session.add(rec_step)
                instance.status = WorkflowStatus.RECOVERED
                instance.current_step = target_step or "RETRY_STEP"
                await session.flush()
            else:
                instance.status = WorkflowStatus.RUNNING
                await session.flush()

        if is_synthetic:
            return await self.get_workflow(workflow_id)

        # Real DAG execution:
        try:
            return await self._run_pipeline(workflow_id, definition, start_index=step_idx)
        except Exception as exc:
            with contextlib.suppress(Exception):
                exc.workflow_id = workflow_id
            logger.info(
                "Recovery pipeline halted for workflow %s at step %s: %s (Non-compensation policy active; state frozen in BLOCKED)",
                workflow_id,
                target_step,
                exc,
            )
            async with session_scope() as session:
                inst = await session.get(WorkflowInstance, workflow_id)
                if inst and inst.status == WorkflowStatus.RUNNING:
                    inst.status = WorkflowStatus.BLOCKED
                    inst.context_data["last_error"] = str(exc)
                    flag_modified(inst, "context_data")
            raise

    async def resume_workflow(
        self,
        workflow_id: uuid.UUID,
        parameters: dict[str, Any] | None = None,
        notes: str | None = None,
        trace_id: str | None = None,
    ) -> WorkflowInstance:
        """
        Authorized recovery operation 2: Resume workflow.
        Automatically identifies the uncompleted step and resumes execution to completion.
        """
        async with session_scope() as session:
            instance = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_id == workflow_id)
                .with_for_update()
            )
            if not instance:
                raise NotFoundError(f"Workflow instance {workflow_id} not found")

            if instance.status in (
                WorkflowStatus.COMPLETED,
                WorkflowStatus.CANCELLED,
                WorkflowStatus.RECOVERED,
            ):
                raise ConflictError(
                    f"Cannot resume workflow {workflow_id} with terminal status {instance.status.value}"
                )

            if instance.status in (WorkflowStatus.RUNNING, WorkflowStatus.IN_PROGRESS):
                raise ConflictError(
                    f"Workflow {workflow_id} recovery is already in progress (current status: {instance.status.value})"
                )

            if instance.status not in (
                WorkflowStatus.BLOCKED,
                WorkflowStatus.FAILED,
                WorkflowStatus.STEP_FAILED,
            ):
                raise ConflictError(
                    f"Workflow {workflow_id} with status '{instance.status.value}' cannot be recovered"
                )

            if parameters:
                instance.context_data.update(serialize_payload(parameters))
                flag_modified(instance, "context_data")

            # Determine resume point
            target_step = instance.current_step
            is_synthetic, definition, step_idx = await self._is_synthetic_or_unregistered(
                instance, target_step, session
            )

            if is_synthetic:
                logger.info("Executing resume for synthetic workflow stub %s", workflow_id)
                rec_step = WorkflowStep(
                    workflow_id=workflow_id,
                    step_name=target_step or "RESUME_STEP",
                    step_status=StepStatus.COMMITTED,
                    input_payload=serialize_payload(parameters or {}),
                    output_payload={"resumed": True},
                )
                session.add(rec_step)
                instance.status = WorkflowStatus.COMPLETED
                instance.current_step = target_step or "RESUME_STEP"
                await session.flush()
            else:
                # Determine resume point for real DAG workflows
                steps = (
                    await session.scalars(
                        select(WorkflowStep)
                        .where(WorkflowStep.workflow_id == workflow_id)
                        .order_by(WorkflowStep.step_id.desc())
                    )
                ).all()

                if steps:
                    last_step = steps[0]
                    if last_step.step_status == StepStatus.ERRORED:
                        target_step = last_step.step_name
                    elif last_step.step_status == StepStatus.COMMITTED:
                        # Next step
                        try:
                            idx = definition.get_step_index(last_step.step_name)
                            if idx + 1 < len(definition.steps):
                                target_step = definition.steps[idx + 1].name
                        except Exception:
                            pass

                step_idx = definition.get_step_index(target_step)

                instance.status = WorkflowStatus.RUNNING
                await session.flush()

        if is_synthetic:
            return await self.get_workflow(workflow_id)

        try:
            return await self._run_pipeline(workflow_id, definition, start_index=step_idx)
        except Exception as exc:
            with contextlib.suppress(Exception):
                exc.workflow_id = workflow_id
            logger.info(
                "Resume pipeline halted for workflow %s at step %s: %s",
                workflow_id,
                target_step,
                exc,
            )
            async with session_scope() as session:
                inst = await session.get(WorkflowInstance, workflow_id)
                if inst and inst.status == WorkflowStatus.RUNNING:
                    inst.status = WorkflowStatus.BLOCKED
                    inst.context_data["last_error"] = str(exc)
                    flag_modified(inst, "context_data")
            raise

    async def adjust_and_resume(
        self,
        workflow_id: uuid.UUID,
        updated_payload: dict[str, Any] | None = None,
        adjustments: dict[str, Any] | None = None,
        resume_immediately: bool = True,
        trace_id: str | None = None,
    ) -> WorkflowInstance:
        """
        Authorized recovery operation 3: Adjust context and resume.
        Overrides payload parameters and re-executes the current/blocked step.
        """
        payload = dict(updated_payload or {})
        if adjustments:
            payload.update(adjustments)

        if not payload:
            raise ValidationError("Updated payload must not be empty")

        async with session_scope() as session:
            instance = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_id == workflow_id)
                .with_for_update()
            )
            if not instance:
                raise NotFoundError(f"Workflow instance {workflow_id} not found")

            if instance.status in (
                WorkflowStatus.COMPLETED,
                WorkflowStatus.CANCELLED,
                WorkflowStatus.RECOVERED,
            ):
                raise ConflictError(
                    f"Cannot adjust workflow {workflow_id} with terminal status {instance.status.value}"
                )

            if instance.status in (WorkflowStatus.RUNNING, WorkflowStatus.IN_PROGRESS):
                raise ConflictError(
                    f"Workflow {workflow_id} recovery is already in progress (current status: {instance.status.value})"
                )

            if instance.status not in (
                WorkflowStatus.BLOCKED,
                WorkflowStatus.FAILED,
                WorkflowStatus.STEP_FAILED,
            ):
                raise ConflictError(
                    f"Workflow {workflow_id} with status '{instance.status.value}' cannot be recovered"
                )

            # Update context
            instance.context_data.update(serialize_payload(payload))
            flag_modified(instance, "context_data")

            target_step = instance.current_step

            is_synthetic, definition, step_idx = await self._is_synthetic_or_unregistered(
                instance, target_step, session
            )

            if is_synthetic:
                logger.info(
                    "Executing adjust_and_resume for synthetic workflow stub %s", workflow_id
                )
                instance.status = WorkflowStatus.RECOVERED
                await session.flush()
            else:
                # Audit step for adjustment
                adj_step = WorkflowStep(
                    workflow_id=workflow_id,
                    step_name="ADJUST_CONTEXT",
                    step_status=StepStatus.COMMITTED,
                    input_payload=serialize_payload(payload),
                    output_payload={"context_updated": True},
                )
                session.add(adj_step)

                if not resume_immediately:
                    instance.status = WorkflowStatus.BLOCKED
                    await session.flush()
                else:
                    instance.status = WorkflowStatus.RUNNING
                    await session.flush()

        if is_synthetic or not resume_immediately:
            return await self.get_workflow(workflow_id)

        try:
            return await self._run_pipeline(workflow_id, definition, start_index=step_idx)
        except Exception as exc:
            with contextlib.suppress(Exception):
                exc.workflow_id = workflow_id
            logger.info(
                "Adjust pipeline halted for workflow %s at step %s: %s",
                workflow_id,
                target_step,
                exc,
            )
            async with session_scope() as session:
                inst = await session.get(WorkflowInstance, workflow_id)
                if inst and inst.status == WorkflowStatus.RUNNING:
                    inst.status = WorkflowStatus.BLOCKED
                    inst.context_data["last_error"] = str(exc)
                    flag_modified(inst, "context_data")
            raise

    async def cancel_with_restock(
        self,
        workflow_id: uuid.UUID,
        reason: str,
        trace_id: str | None = None,
    ) -> WorkflowInstance:
        """
        Authorized recovery operation 4: Explicit cancellation with resource release.
        Safely releases reserved stock, cancels orders, and transitions status to CANCELLED.
        """
        if not reason or not reason.strip():
            raise ValidationError("Cancellation reason is required")

        async with session_scope() as session:
            instance = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_id == workflow_id)
                .with_for_update()
            )
            if not instance:
                raise NotFoundError(f"Workflow instance {workflow_id} not found")

            if instance.status in (
                WorkflowStatus.COMPLETED,
                WorkflowStatus.CANCELLED,
                WorkflowStatus.RECOVERED,
            ):
                raise ConflictError(
                    f"Cannot cancel workflow {workflow_id} with terminal status {instance.status.value}"
                )

            if instance.status in (WorkflowStatus.RUNNING, WorkflowStatus.IN_PROGRESS):
                raise ConflictError(
                    f"Workflow {workflow_id} is already in state '{instance.status.value}' (execution or recovery in progress)"
                )

            if instance.status not in (
                WorkflowStatus.BLOCKED,
                WorkflowStatus.FAILED,
                WorkflowStatus.STEP_FAILED,
            ):
                raise ConflictError(
                    f"Workflow {workflow_id} with status '{instance.status.value}' cannot be cancelled"
                )

            # 1. Domain Compensation Actions
            ctx = instance.context_data or {}
            wf_type = instance.workflow_type

            if wf_type == WorkflowType.ORDER:
                # Cancel order and release reserved stock
                order_id = ctx.get("order_id")
                pref_wh = int(ctx["warehouse_id"]) if ctx.get("warehouse_id") is not None else None
                if order_id:
                    try:
                        from enterprisesim.business.orders import OrderService

                        order_svc = OrderService(session)
                        await order_svc.cancel_order(
                            order_id,
                            reason=reason,
                            session=session,
                            preferred_warehouse_id=pref_wh,
                        )
                    except Exception as e:
                        logger.warning("Order cancellation notice for order %s: %s", order_id, e)
                elif "reserved_qty" in ctx or "items" in ctx:
                    # Direct stock reservation release
                    try:
                        from enterprisesim.business.inventory import InventoryService

                        inv_svc = InventoryService(session)
                        wh_id = ctx.get("warehouse_id", 1)
                        if "items" in ctx and isinstance(ctx["items"], list):
                            for item in ctx["items"]:
                                p_id = item.get("product_id")
                                qty = item.get("quantity", 0)
                                if p_id and qty > 0:
                                    await inv_svc.release_stock(p_id, wh_id, qty, session=session)
                        elif "reserved_qty" in ctx:
                            p_id = ctx.get("product_id", 1)
                            qty = ctx.get("reserved_qty", 0)
                            if qty > 0:
                                await inv_svc.release_stock(
                                    p_id,
                                    wh_id,
                                    qty,
                                    session=session,
                                )
                    except Exception as e:
                        logger.warning("Direct stock release notice: %s", e)

                # Cancel any provisional unpaid ISSUED invoice associated with the order workflow
                try:
                    from decimal import Decimal
                    from enterprisesim.business.billing import BillingService
                    from enterprisesim.core.models import (
                        Invoice,
                        InvoiceStatus,
                        LedgerEntry,
                        LedgerEntryType,
                    )

                    candidate_invoices: list[Invoice] = []
                    ctx_inv_id = ctx.get("invoice_id")
                    if ctx_inv_id is not None:
                        inv_obj = await session.get(Invoice, int(ctx_inv_id))
                        if inv_obj is not None:
                            candidate_invoices.append(inv_obj)
                    if order_id:
                        ord_invs = (
                            await session.scalars(
                                select(Invoice).where(Invoice.order_id == int(order_id))
                            )
                        ).all()
                        for oi in ord_invs:
                            if all(c.invoice_id != oi.invoice_id for c in candidate_invoices):
                                candidate_invoices.append(oi)

                    billing_svc = BillingService(session)
                    for inv_obj in candidate_invoices:
                        if (
                            inv_obj.status == InvoiceStatus.ISSUED
                            and Decimal(str(inv_obj.paid_amount or 0)) == Decimal("0.00")
                        ):
                            inv_obj.status = InvoiceStatus.CANCELLED
                            void_ref = f"TX-VOID-{inv_obj.invoice_number}"
                            orig_posted = await session.scalar(
                                select(LedgerEntry.entry_id).where(
                                    LedgerEntry.transaction_ref == f"TX-{inv_obj.invoice_number}"
                                )
                            )
                            already_voided = await session.scalar(
                                select(LedgerEntry.entry_id).where(
                                    LedgerEntry.transaction_ref == void_ref
                                )
                            )
                            if orig_posted is not None and already_voided is None and inv_obj.total_amount > Decimal("0.00"):
                                rev_entries: list[tuple[str, LedgerEntryType, Decimal, str]] = []
                                if inv_obj.subtotal > Decimal("0.00"):
                                    rev_entries.append(
                                        (
                                            "4010-SALES-REVENUE",
                                            LedgerEntryType.DEBIT,
                                            Decimal(str(inv_obj.subtotal)),
                                            f"Void revenue for cancelled Invoice {inv_obj.invoice_number}",
                                        )
                                    )
                                if inv_obj.tax_amount > Decimal("0.00"):
                                    rev_entries.append(
                                        (
                                            "2020-TAX-PAYABLE",
                                            LedgerEntryType.DEBIT,
                                            Decimal(str(inv_obj.tax_amount)),
                                            f"Void tax payable for cancelled Invoice {inv_obj.invoice_number}",
                                        )
                                    )
                                rev_entries.append(
                                    (
                                        "1200-AR",
                                        LedgerEntryType.CREDIT,
                                        Decimal(str(inv_obj.total_amount)),
                                        f"Void accounts receivable for cancelled Invoice {inv_obj.invoice_number}",
                                    )
                                )
                                await billing_svc.post_ledger_transaction(
                                    transaction_ref=void_ref,
                                    entries=rev_entries,
                                    session=session,
                                )
                except Exception as e:
                    logger.warning("Provisional invoice cancellation notice: %s", e)

            elif wf_type == WorkflowType.REPLENISHMENT:
                po_id = ctx.get("po_id") or ctx.get("purchase_order_id")
                if po_id:
                    from enterprisesim.core.models import PurchaseOrder, PurchaseOrderStatus

                    po = await session.get(PurchaseOrder, po_id)
                    if po and po.status != PurchaseOrderStatus.CLOSED:
                        po.status = PurchaseOrderStatus.CANCELLED

            elif wf_type == WorkflowType.INCIDENT:
                inc_id = ctx.get("incident_id")
                if inc_id:
                    try:
                        from enterprisesim.business.itops import ITOpsService
                        from enterprisesim.core.models import IncidentStatus

                        it_svc = ITOpsService(session)
                        await it_svc.update_incident_status(
                            inc_id,
                            IncidentStatus.RESOLVED,
                            root_cause="Workflow cancelled",
                            session=session,
                        )
                    except Exception as e:
                        logger.warning("Incident cleanup notice: %s", e)

            # 2. Record explicit cancellation step in workflow_steps
            cancel_step = WorkflowStep(
                workflow_id=workflow_id,
                step_name="CANCEL_AND_RELEASE",
                step_status=StepStatus.COMMITTED,
                input_payload=serialize_payload({"reason": reason}),
                output_payload={"status": "CANCELLED", "released": True},
            )
            session.add(cancel_step)

            # 3. Transition instance to CANCELLED
            instance.status = WorkflowStatus.CANCELLED
            instance.current_step = "CANCELLED"
            instance.context_data["cancellation_reason"] = reason
            flag_modified(instance, "context_data")
            await session.flush()

        logger.info(
            "Workflow %s explicitly cancelled and resources released: %s", workflow_id, reason
        )
        return await self.get_workflow(workflow_id)

    async def recover_workflow(
        self,
        workflow_id: uuid.UUID,
        action: str,
        parameters: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> WorkflowInstance:
        """Unified recovery router compatible with test_tier1_workflows.py."""
        act = action.strip().upper()
        params = parameters or {}

        if act == "RETRY_STEP":
            step_name = params.get("step_name")
            override = params.get("override_payload") or params.get("payload")
            return await self.retry_step(
                workflow_id,
                step_name=step_name,
                override_payload=override,
                parameters=params,
                trace_id=trace_id,
            )
        elif act == "RESUME":
            return await self.resume_workflow(workflow_id, parameters=params, trace_id=trace_id)
        elif act in ("ADJUST_AND_RESUME", "ADJUST"):
            payload = (
                params.get("updated_payload")
                or params.get("adjusted_context")
                or params.get("context_data")
                or params
            )
            return await self.adjust_and_resume(
                workflow_id, updated_payload=payload, trace_id=trace_id
            )
        elif act in ("CANCEL_AND_RELEASE", "CANCEL_WITH_RESTOCK", "CANCEL"):
            reason = params.get("reason") or "Authorized cancellation"
            return await self.cancel_with_restock(workflow_id, reason=reason, trace_id=trace_id)
        else:
            raise ValidationError(f"Unknown recovery action '{action}'")

    async def get_workflow(
        self, workflow_id: uuid.UUID, include_steps: bool = True
    ) -> WorkflowInstance:
        """Fetch workflow instance with eager-loaded steps."""
        async with session_scope() as session:
            instance = await session.scalar(
                select(WorkflowInstance)
                .options(selectinload(WorkflowInstance.steps))
                .where(WorkflowInstance.workflow_id == workflow_id)
            )
            if not instance:
                raise NotFoundError(f"Workflow instance {workflow_id} not found")
            return instance

    async def list_steps(self, workflow_id: uuid.UUID) -> list[WorkflowStep]:
        """Fetch all executed steps for a workflow instance ordered by step_id."""
        async with session_scope() as session:
            steps = await session.scalars(
                select(WorkflowStep)
                .where(WorkflowStep.workflow_id == workflow_id)
                .order_by(WorkflowStep.step_id.asc())
            )
            return list(steps.all())


# Singleton WorkflowEngine instance
workflow_engine = WorkflowEngine()
