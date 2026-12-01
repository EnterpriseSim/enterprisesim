"""
EnterpriseSim Persistent Multi-Step Workflow Engine & Core Workflows Package.

Exports:
- WorkflowEngine, workflow_engine (singleton)
- WorkflowDefinition, StepDefinition, WorkflowInterceptor
- STEP_FAILED, WorkflowBlockedError, WorkflowContext, StepResult
- WorkflowType, WorkflowStatus, StepStatus
- order_workflow_def (Customer Order Workflow, 5 steps)
- refund_workflow_def (Customer Refund Workflow, 4 steps)
- onboarding_workflow_def (Customer Onboarding Workflow, 4 steps)
- replenishment_workflow_def (Inventory Replenishment Workflow, 4 steps)
- incident_workflow_def (IT Incident Management Workflow, 4 steps)
"""

from __future__ import annotations

from enterprisesim.core.models import (
    StepStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowStep,
    WorkflowType,
)
from enterprisesim.workflows.engine import (
    STEP_FAILED,
    StepDefinition,
    StepResult,
    WorkflowBlockedError,
    WorkflowContext,
    WorkflowDefinition,
    WorkflowEngine,
    WorkflowInterceptor,
    serialize_payload,
    workflow_engine,
)
from enterprisesim.workflows.incident_workflow import (
    get_incident_workflow_definition,
    incident_workflow_def,
)
from enterprisesim.workflows.onboarding_workflow import (
    get_onboarding_workflow_definition,
    onboarding_workflow_def,
)
from enterprisesim.workflows.order_workflow import (
    get_order_workflow_definition,
    order_workflow_def,
)
from enterprisesim.workflows.refund_workflow import (
    get_refund_workflow_definition,
    refund_workflow_def,
)
from enterprisesim.workflows.replenishment_workflow import (
    get_replenishment_workflow_definition,
    replenishment_workflow_def,
)

__all__ = [
    "STEP_FAILED",
    "StepDefinition",
    "StepResult",
    "StepStatus",
    "WorkflowBlockedError",
    "WorkflowContext",
    "WorkflowDefinition",
    "WorkflowEngine",
    "WorkflowInstance",
    "WorkflowInterceptor",
    "WorkflowStatus",
    "WorkflowStep",
    "WorkflowType",
    "get_incident_workflow_definition",
    "get_onboarding_workflow_definition",
    "get_order_workflow_definition",
    "get_refund_workflow_definition",
    "get_replenishment_workflow_definition",
    "incident_workflow_def",
    "onboarding_workflow_def",
    "order_workflow_def",
    "refund_workflow_def",
    "replenishment_workflow_def",
    "serialize_payload",
    "workflow_engine",
]
