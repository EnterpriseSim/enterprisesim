"""
IT Incident Management Multi-Step Workflow (4 Steps).

DAG Sequence:
1. declare_incident: declares incident, reactively degrades service health to OUTAGE/DEGRADED.
2. triage_severity: confirms blast radius and advances incident to INVESTIGATING.
3. assign_oncall_engineer: assigns active incident commander and advances to ACKNOWLEDGED.
4. mitigate_and_resolve: executes operational mitigation, resolves incident, restores service to OPERATIONAL.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.business.itops import ITOpsService
from enterprisesim.core.exceptions import (
    NotFoundError,
    ValidationError,
)
from enterprisesim.core.models import (
    Employee,
    IncidentSeverity,
    IncidentStatus,
    ITService,
    WorkflowType,
)
from enterprisesim.workflows.engine import (
    StepDefinition,
    WorkflowDefinition,
    workflow_engine,
)

logger = logging.getLogger("enterprisesim.workflows.incident")


async def step_declare_incident(context: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Step 1: Declare incident against service and reactively degrade service status."""
    raw_service_id = context.get("service_id", 1)
    summary = context.get("summary", "System service incident declared")
    severity_str = context.get("severity", "SEV2")

    try:
        severity = IncidentSeverity(severity_str)
    except ValueError:
        severity = IncidentSeverity.SEV2

    commander_id = context.get("commander_employee_id") or context.get("commander_id")

    # Resolve service_id: verify that service_id exists in it_services
    service_key = str(raw_service_id).strip()
    svc = await session.scalar(select(ITService).where(ITService.service_id == service_key))
    if not svc and (isinstance(raw_service_id, int) or str(raw_service_id).strip().isdigit()):
        services = (await session.scalars(select(ITService).order_by(ITService.service_id))).all()
        idx = int(str(raw_service_id).strip())
        if 0 < idx <= len(services):
            svc = services[idx - 1]
            service_key = svc.service_id

    if not svc:
        raise NotFoundError(f"IT Service '{raw_service_id}' not found")

    it_svc = ITOpsService(session)
    incident = await it_svc.declare_incident(
        service_id=service_key,
        severity=severity,
        summary=summary,
        commander_id=commander_id,
        session=session,
    )

    return {
        "incident_id": incident.incident_id,
        "incident_number": incident.incident_number,
        "service_id": service_key,
        "severity": incident.severity.value,
        "incident_status": incident.status.value,
        "service_status": svc.current_status.value,
    }


async def step_triage_severity(context: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Step 2: Assess impact and advance incident status to INVESTIGATING."""
    incident_id = context.get("incident_id")
    if not incident_id:
        raise ValidationError("incident_id missing from workflow context")

    it_svc = ITOpsService(session)
    incident = await it_svc.update_incident_status(
        incident_id=int(incident_id),
        new_status=IncidentStatus.INVESTIGATING,
        session=session,
    )

    return {
        "incident_id": incident.incident_id,
        "incident_status": incident.status.value,
        "triaged": True,
    }


async def step_assign_oncall_engineer(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 3: Assign active incident commander and advance status to ACKNOWLEDGED."""
    incident_id = int(context["incident_id"])
    commander_id = context.get("commander_employee_id") or context.get("commander_id")

    if not commander_id:
        # Pick first active employee
        emp = await session.scalar(select(Employee).order_by(Employee.employee_id))
        commander_id = emp.employee_id if emp else None

    it_svc = ITOpsService(session)
    if commander_id:
        incident = await it_svc.assign_incident(
            incident_id=incident_id,
            commander_id=commander_id,
            session=session,
        )
    else:
        incident = await it_svc.update_incident_status(
            incident_id=incident_id,
            new_status=IncidentStatus.ACKNOWLEDGED,
            session=session,
        )

    return {
        "incident_id": incident.incident_id,
        "commander_id": incident.commander_id,
        "incident_status": incident.status.value,
    }


async def step_mitigate_and_resolve(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 4: Execute operational mitigation, resolve incident, and restore service to OPERATIONAL."""
    incident_id = int(context["incident_id"])
    mitigation_steps = (
        context.get("mitigation_steps")
        or "Applied automated service mitigation and verified operational metrics"
    )
    root_cause = context.get("root_cause") or "Transient operational threshold breach"

    it_svc = ITOpsService(session)

    # 1. Update to MITIGATED
    await it_svc.update_incident_status(
        incident_id=incident_id,
        new_status=IncidentStatus.MITIGATED,
        mitigation_steps=mitigation_steps,
        session=session,
    )

    # 2. Update to RESOLVED (auto-restores affected service to OPERATIONAL)
    incident = await it_svc.update_incident_status(
        incident_id=incident_id,
        new_status=IncidentStatus.RESOLVED,
        root_cause=root_cause,
        session=session,
    )

    svc = await session.get(ITService, incident.service_id)
    svc_status = svc.current_status.value if svc else "OPERATIONAL"

    return {
        "incident_id": incident.incident_id,
        "incident_status": incident.status.value,
        "service_status": svc_status,
        "workflow_status": "COMPLETED",
    }


incident_workflow_def = WorkflowDefinition(
    workflow_type=WorkflowType.INCIDENT,
    description="IT Incident Management Workflow (4 Steps: declare_incident -> triage_severity -> assign_oncall_engineer -> mitigate_and_resolve)",
    steps=[
        StepDefinition(
            name="declare_incident",
            handler=step_declare_incident,
            aliases=["DECLARE_INCIDENT", "TRIGGER_INCIDENT", "INIT"],
            description="Declare incident and degrade affected service status",
        ),
        StepDefinition(
            name="triage_severity",
            handler=step_triage_severity,
            aliases=["TRIAGE_SEVERITY", "TRIAGE_INCIDENT"],
            description="Triage incident severity and transition to INVESTIGATING",
        ),
        StepDefinition(
            name="assign_oncall_engineer",
            handler=step_assign_oncall_engineer,
            aliases=["ASSIGN_COMMANDER", "ASSIGN_ENGINEER", "ACKNOWLEDGE"],
            description="Assign incident commander and transition to ACKNOWLEDGED",
        ),
        StepDefinition(
            name="mitigate_and_resolve",
            handler=step_mitigate_and_resolve,
            aliases=["MITIGATE_AND_RESOLVE", "RESOLVE_INCIDENT", "RESTORE_SERVICE"],
            description="Execute operational mitigation and restore service to OPERATIONAL",
        ),
    ],
)

workflow_engine.register_workflow(incident_workflow_def)


def get_incident_workflow_definition() -> WorkflowDefinition:
    return incident_workflow_def
