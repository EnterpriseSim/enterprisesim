"""
Pydantic v2 Schemas for EnterpriseSim Dual APIs (FastAPI REST and FastMCP).
Defines strict validation rules and response models for all Northstar Commerce subsystems.
"""

from __future__ import annotations

import datetime
import re
import uuid
from decimal import Decimal
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator
from sqlalchemy import inspect

from enterprisesim.core.models import (
    AddressType,
    BillingInterval,
    CommentAuthorType,
    ConfigChangeType,
    CustomerStatus,
    CustomerTier,
    DeploymentChangeType,
    DeploymentStatus,
    EmployeeStatus,
    EngineeringTaskStatus,
    IAMApprovalStatus,
    IAMBindingStatus,
    IncidentSeverity,
    IncidentStatus,
    InvoiceStatus,
    LedgerAccountType,
    LedgerEntryType,
    OrderStatus,
    PaymentMethod,
    PaymentStatus,
    PurchaseOrderStatus,
    RefundStatus,
    ServiceConfigState,
    ServiceStatus,
    ServiceTier,
    StepStatus,
    SubscriptionPlan,
    SubscriptionStatus,
    TicketCategory,
    TicketPriority,
    TicketStatus,
    WarehouseTransferStatus,
    WorkflowStatus,
    WorkflowType,
)

T = TypeVar("T")


class ErrorResponse(BaseModel):
    """Standard error response format."""

    error_code: str
    detail: str


class PaginatedResponse[T](BaseModel):
    """Standard paginated collection response."""

    items: list[T]
    total: int
    offset: int
    limit: int


def _extract_orm_dict(data: Any, rel_fields: list[str]) -> dict[str, Any] | None:
    if hasattr(data, "__table__"):
        try:
            state = inspect(data)
            d = {
                c.key: getattr(data, c.key)
                for c in state.mapper.column_attrs
                if c.key not in state.unloaded
            }
            if "updated_at" in state.mapper.column_attrs and "updated_at" not in d:
                d["updated_at"] = getattr(data, "created_at", None) or datetime.datetime.now(
                    datetime.UTC
                )
            for rel in rel_fields:
                if rel not in state.unloaded:
                    val = getattr(data, rel, None)
                    d[rel] = val if val is not None else []
                else:
                    d[rel] = []
            return d
        except Exception:
            pass
    return None


# ------------------------------------------------------------------
# Customer Subsystem Schemas
# ------------------------------------------------------------------


class CustomerCreateSchema(BaseModel):
    first_name: str = Field(..., min_length=1, max_length=100)
    last_name: str = Field(..., min_length=1, max_length=100)
    email: EmailStr
    phone: str | None = Field(default=None, max_length=50)
    tier: CustomerTier = CustomerTier.STANDARD
    status: CustomerStatus = CustomerStatus.REGISTERED
    external_ref: str | None = Field(default=None, max_length=50)


class CustomerUpdateStatusSchema(BaseModel):
    status: CustomerStatus


class CustomerUpdateTierSchema(BaseModel):
    tier: CustomerTier


class CustomerUpdateContactSchema(BaseModel):
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=50)
    expected_version: int | None = Field(default=None, ge=1)


class CustomerAddressCreateSchema(BaseModel):
    type: AddressType = AddressType.SHIPPING
    street1: str = Field(..., min_length=1, max_length=255)
    street2: str | None = Field(default=None, max_length=255)
    city: str = Field(..., min_length=1, max_length=100)
    state: str = Field(..., min_length=1, max_length=100)
    postal_code: str = Field(..., min_length=1, max_length=20)
    country: str = Field(default="US", max_length=50)
    is_default: bool = True


class CustomerAddressResponse(BaseModel):
    address_id: int
    customer_id: int
    type: AddressType
    street1: str
    street2: str | None = None
    city: str
    state: str
    postal_code: str
    country: str
    is_default: bool
    model_config = ConfigDict(from_attributes=True)


class SubscriptionCreateSchema(BaseModel):
    plan_name: SubscriptionPlan
    billing_interval: BillingInterval
    unit_price: Decimal | None = Field(default=None, ge=Decimal("0.00"))


class SubscriptionUpdateStatusSchema(BaseModel):
    status: SubscriptionStatus


class SubscriptionResponse(BaseModel):
    subscription_id: int
    customer_id: int
    plan_name: SubscriptionPlan
    billing_interval: BillingInterval
    unit_price: Decimal
    status: SubscriptionStatus
    start_date: datetime.datetime | None = None
    renewal_date: datetime.datetime | None = None
    cancelled_at: datetime.datetime | None = None
    model_config = ConfigDict(from_attributes=True)


class CustomerResponse(BaseModel):
    customer_id: int
    external_ref: str
    first_name: str
    last_name: str
    email: str
    phone: str | None = None
    tier: CustomerTier
    status: CustomerStatus
    version: int = 1
    created_at: datetime.datetime
    updated_at: datetime.datetime
    addresses: list[CustomerAddressResponse] = []
    subscriptions: list[SubscriptionResponse] = []
    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="before")
    @classmethod
    def _convert_orm(cls, data: Any) -> Any:
        d = _extract_orm_dict(data, ["addresses", "subscriptions"])
        return d if d is not None else data


class CustomerBalanceResponse(BaseModel):
    customer_id: int
    total_invoiced: Decimal
    total_paid: Decimal
    total_refunded: Decimal = Decimal("0.00")
    balance_due: Decimal
    adjustment_applied: Decimal = Decimal("0.00")


# ------------------------------------------------------------------
# Order Subsystem Schemas
# ------------------------------------------------------------------


class OrderItemCreateSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)
    unit_price: Decimal | None = Field(default=None, ge=Decimal("0.00"))


class OrderCreateSchema(BaseModel):
    customer_id: int = Field(..., gt=0)
    shipping_address_id: int | None = Field(default=None, gt=0)
    warehouse_id: int | None = Field(default=None)
    items: list[OrderItemCreateSchema] = Field(..., min_length=1)
    total_discount: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0.00"))
    order_number: str | None = Field(default=None, max_length=50)
    idempotency_key: str | None = Field(default=None, max_length=100)


class OrderItemsModifySchema(BaseModel):
    items: list[OrderItemCreateSchema] = Field(..., min_length=1)
    expected_version: int | None = Field(default=None, ge=1)
    idempotency_key: str | None = Field(default=None, max_length=100)


class OrderUpdateStatusSchema(BaseModel):
    status: OrderStatus


class OrderCancelSchema(BaseModel):
    reason: str | None = Field(default=None, max_length=255)


class OrderItemResponse(BaseModel):
    order_item_id: int
    order_id: int
    product_id: int
    quantity: int
    unit_price: Decimal
    line_total: Decimal
    model_config = ConfigDict(from_attributes=True)


class OrderResponse(BaseModel):
    order_id: int
    order_number: str
    customer_id: int
    shipping_address_id: int
    total_subtotal: Decimal
    total_tax: Decimal
    total_discount: Decimal
    total_amount: Decimal
    status: OrderStatus
    idempotency_key: str | None = None
    version: int = 1
    created_at: datetime.datetime
    updated_at: datetime.datetime
    items: list[OrderItemResponse] = []
    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="before")
    @classmethod
    def _convert_orm(cls, data: Any) -> Any:
        d = _extract_orm_dict(data, ["items"])
        return d if d is not None else data


# ------------------------------------------------------------------
# Inventory Subsystem Schemas
# ------------------------------------------------------------------


class StockReservationSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    warehouse_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)
    order_id: int | None = None
    expected_version: int | None = Field(default=None, ge=1)


class StockReleaseSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    warehouse_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)
    order_id: int | None = None


class StockAllocationSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    warehouse_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)
    order_id: int | None = None


class StockAdjustmentSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    warehouse_id: int = Field(..., gt=0)
    quantity_delta: int
    reason: str = Field(..., min_length=1, max_length=255)


class StockFulfillSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    warehouse_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)


class InventoryLevelResponse(BaseModel):
    inventory_id: int
    product_id: int
    warehouse_id: int
    on_hand_qty: int
    reserved_qty: int
    allocated_qty: int
    available_qty: int
    version: int = 1
    model_config = ConfigDict(from_attributes=True)


class PurchaseOrderCreateSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    warehouse_id: int = Field(..., gt=0)
    requested_quantity: int | None = Field(default=None, gt=0)
    quantity: int | None = Field(default=None, gt=0)
    supplier_name: str = Field(default="Default Supplier", min_length=1, max_length=255)
    unit_cost: Decimal | None = Field(default=None, ge=Decimal("0.00"))
    reason: str | None = Field(default=None, max_length=255)


class PurchaseOrderResponse(BaseModel):
    po_id: int
    po_number: str
    supplier_name: str
    product_id: int
    warehouse_id: int
    requested_quantity: int
    unit_cost: Decimal
    total_cost: Decimal
    status: PurchaseOrderStatus
    created_at: datetime.datetime
    updated_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class WarehouseCapacityResponse(BaseModel):
    warehouse_id: int
    code: str
    name: str
    location_city: str
    location_state: str
    capacity_limit: int
    total_on_hand_qty: int
    total_reserved_qty: int
    total_allocated_qty: int
    inbound_in_transit_qty: int
    remaining_capacity: int
    model_config = ConfigDict(from_attributes=True)


class WarehouseTransferCreateSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    source_warehouse_id: int = Field(..., gt=0)
    destination_warehouse_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)
    reason: str = Field(..., min_length=1, max_length=255)
    idempotency_key: str | None = Field(default=None, max_length=100)
    expected_source_version: int | None = Field(default=None, ge=1)
    expected_destination_version: int | None = Field(default=None, ge=1)
    transfer_ref: str | None = Field(default=None, max_length=64)


class PutAwayAllocationItemSchema(BaseModel):
    warehouse_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)


class WarehouseTransferReconcileSchema(BaseModel):
    put_away_allocations: list[PutAwayAllocationItemSchema] = Field(..., min_length=1)
    reason: str = Field(..., min_length=1, max_length=255)
    expected_transfer_version: int | None = Field(default=None, ge=1)
    expected_warehouse_versions: dict[int, int] | None = Field(default=None)
    idempotency_key: str | None = Field(default=None, max_length=100)


_RECON_IDEM_MARKER_RE = re.compile(r"\s*\[recon-idem:[0-9A-Fa-f]+\]\s*$")


class WarehouseTransferResponse(BaseModel):
    transfer_id: int
    transfer_ref: str
    idempotency_key: str | None = None
    product_id: int
    source_warehouse_id: int
    destination_warehouse_id: int
    quantity: int
    in_transit_qty: int
    disposed_qty: int
    outbound_committed: bool
    inbound_committed: bool
    put_away_summary: list[dict[str, Any]] | None = None
    status: WarehouseTransferStatus
    reason: str
    reconciliation_reason: str | None = None
    version: int = 1
    created_at: datetime.datetime
    updated_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)

    @field_validator("reconciliation_reason", mode="before")
    @classmethod
    def _strip_internal_idem_marker(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _RECON_IDEM_MARKER_RE.sub("", value).strip() or None
        return value


# ------------------------------------------------------------------
# Billing Subsystem Schemas
# ------------------------------------------------------------------


class InvoiceCreateSchema(BaseModel):
    customer_id: int = Field(..., gt=0)
    subtotal: Decimal = Field(..., ge=Decimal("0.00"))
    tax_amount: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0.00"))
    order_id: int | None = None
    due_date: datetime.date | None = None
    auto_post_ledger: bool = True


class InvoiceVoidSchema(BaseModel):
    reason: str = Field(..., min_length=1, max_length=255)
    approved_by: int = Field(..., gt=0)
    idempotency_key: str | None = Field(default=None, max_length=100)
    auto_post_ledger: bool = True


class InvoiceAdjustSchema(BaseModel):
    subtotal_delta: Decimal = Field(default=Decimal("0.00"))
    tax_delta: Decimal = Field(default=Decimal("0.00"))
    expected_version: int | None = Field(default=None, ge=1)
    reason: str = Field(..., min_length=1, max_length=255)
    idempotency_key: str | None = Field(default=None, max_length=100)
    auto_post_ledger: bool = True


class PaymentRecordSchema(BaseModel):
    invoice_id: int = Field(..., gt=0)
    amount: Decimal = Field(..., gt=Decimal("0.00"))
    payment_method: PaymentMethod = PaymentMethod.CREDIT_CARD
    idempotency_key: str | None = Field(default=None, max_length=100)
    auto_post_ledger: bool = True


class RefundProcessSchema(BaseModel):
    order_id: int = Field(..., gt=0)
    payment_id: int = Field(..., gt=0)
    amount: Decimal = Field(..., gt=Decimal("0.00"))
    reason: str = Field(..., min_length=1, max_length=255)
    approved_by: int = Field(..., gt=0)
    idempotency_key: str | None = Field(default=None, max_length=100)
    auto_post_ledger: bool = True


class InvoiceResponse(BaseModel):
    invoice_id: int
    invoice_number: str
    order_id: int | None = None
    customer_id: int
    subtotal: Decimal
    tax_amount: Decimal
    total_amount: Decimal
    paid_amount: Decimal
    status: InvoiceStatus
    due_date: datetime.date
    version: int = 1
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class PaymentResponse(BaseModel):
    payment_id: int
    payment_ref: str
    invoice_id: int
    customer_id: int
    amount: Decimal
    payment_method: PaymentMethod
    status: PaymentStatus
    idempotency_key: str | None = None
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class RefundResponse(BaseModel):
    refund_id: int
    refund_ref: str
    payment_id: int
    order_id: int
    amount: Decimal
    reason: str
    approved_by: int
    status: RefundStatus
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class LedgerAccountResponse(BaseModel):
    account_id: str
    account_name: str
    account_type: LedgerAccountType
    balance: Decimal
    model_config = ConfigDict(from_attributes=True)


class LedgerEntryResponse(BaseModel):
    entry_id: int
    transaction_ref: str
    account_id: str
    entry_type: LedgerEntryType
    amount: Decimal
    description: str | None = None
    posted_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class AuthorityPolicyResponse(BaseModel):
    employee_id: int
    full_name: str
    department_id: str
    role_title: str
    role_code: str
    max_single_refund: Decimal
    max_cumulative_order_refund: Decimal
    controller_escalation_employee_id: int
    requires_self_approval_attribution: bool = True
    split_refund_circumvention_prohibited: bool = True
    policy_notes: str


# ------------------------------------------------------------------
# Customer Support Subsystem Schemas
# ------------------------------------------------------------------


class TicketCreateSchema(BaseModel):
    customer_id: int = Field(..., gt=0)
    subject: str = Field(..., min_length=1, max_length=255)
    category: TicketCategory
    priority: TicketPriority = TicketPriority.MEDIUM
    order_id: int | None = None
    initial_comment: str | None = None


class TicketUpdateStatusSchema(BaseModel):
    status: TicketStatus


class TicketAssignSchema(BaseModel):
    employee_id: int = Field(..., gt=0)


class TicketEscalateSchema(BaseModel):
    target_queue_or_employee_id: int = Field(..., gt=0)
    escalation_reason: str = Field(..., min_length=1, max_length=1000)
    policy_code: str = Field(default="POLICY_ESCALATION", min_length=1, max_length=100)
    author_id: int | None = None


class TicketCommentCreateSchema(BaseModel):
    body: str = Field(..., min_length=1)
    author_type: CommentAuthorType = CommentAuthorType.AGENT
    author_id: int | None = None


class TicketCommentResponse(BaseModel):
    comment_id: int
    ticket_id: int
    author_type: CommentAuthorType
    author_id: int | None = None
    body: str
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class SupportTicketResponse(BaseModel):
    ticket_id: int
    ticket_number: str
    customer_id: int
    order_id: int | None = None
    category: TicketCategory
    priority: TicketPriority
    status: TicketStatus
    assignee_id: int | None = None
    subject: str
    created_at: datetime.datetime
    updated_at: datetime.datetime
    resolved_at: datetime.datetime | None = None
    comments: list[TicketCommentResponse] = []
    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="before")
    @classmethod
    def _convert_orm(cls, data: Any) -> Any:
        d = _extract_orm_dict(data, ["comments"])
        return d if d is not None else data


# ------------------------------------------------------------------
# IT Operations Subsystem Schemas
# ------------------------------------------------------------------


class ServiceUpdateStatusSchema(BaseModel):
    status: ServiceStatus


class IncidentDeclareSchema(BaseModel):
    service_id: str = Field(..., min_length=1, max_length=50)
    severity: IncidentSeverity
    summary: str = Field(..., min_length=1)
    commander_id: int | None = None


class IncidentAssignSchema(BaseModel):
    commander_id: int = Field(..., gt=0)


class IncidentUpdateStatusSchema(BaseModel):
    status: IncidentStatus
    mitigation_steps: str | None = None
    root_cause: str | None = None


class ITServiceResponse(BaseModel):
    service_id: str
    name: str
    tier: ServiceTier
    current_status: ServiceStatus
    last_heartbeat: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class ITIncidentResponse(BaseModel):
    incident_id: int
    incident_number: str
    service_id: str
    severity: IncidentSeverity
    status: IncidentStatus
    commander_id: int | None = None
    summary: str
    mitigation_steps: str | None = None
    root_cause: str | None = None
    triggered_at: datetime.datetime
    mitigated_at: datetime.datetime | None = None
    resolved_at: datetime.datetime | None = None
    model_config = ConfigDict(from_attributes=True)


class ServiceConfigUpdateSchema(BaseModel):
    parameter_updates: dict[str, Any] = Field(
        ...,
        description="Key-value map of configuration parameters to update on the target service",
    )
    expected_version: int = Field(
        ...,
        ge=1,
        description="Expected current ServiceConfig.version for optimistic concurrency control",
    )
    reason: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Operational justification for the configuration update",
    )
    change_ticket_ref: str | None = Field(
        default=None,
        max_length=64,
        description="Associated change ticket or incident reference (e.g. CHG-1001)",
    )
    idempotency_key: str | None = Field(default=None, max_length=100)


class ServiceConfigRollbackSchema(BaseModel):
    target_revision: int = Field(
        ...,
        ge=1,
        description="Prior revision_number to restore by appending a new ROLLBACK revision",
    )
    expected_version: int | None = Field(
        default=None,
        ge=1,
        description="Optional expected current ServiceConfig.version for optimistic locking",
    )
    reason: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Operational justification for rolling back configuration",
    )
    change_ticket_ref: str | None = Field(default=None, max_length=64)
    force_overwrite_intervening: bool = Field(
        default=False,
        description="Requires SEC_ADMIN authority if intervening security/independent revisions exist",
    )
    idempotency_key: str | None = Field(default=None, max_length=100)


class ServiceConfigResponse(BaseModel):
    service_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    security_locked_keys: list[str] = Field(default_factory=list)
    config_state: ServiceConfigState
    version: int
    last_change_ticket_ref: str | None = None
    last_idempotency_key: str | None = None
    updated_by_actor: str
    updated_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class ServiceConfigRevisionResponse(BaseModel):
    revision_id: int
    service_id: str
    revision_number: int
    parameters_snapshot: dict[str, Any] = Field(default_factory=dict)
    changed_keys: list[str] = Field(default_factory=list)
    previous_values: dict[str, Any] = Field(default_factory=dict)
    change_type: ConfigChangeType
    config_state_after: ServiceConfigState
    author_actor: str
    author_role: str
    change_ticket_ref: str | None = None
    rollback_from_revision: int | None = None
    reason: str
    idempotency_key: str | None = None
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class IAMRoleBindingGrantSchema(BaseModel):
    principal_employee_id: int = Field(..., gt=0)
    role_name: str = Field(..., min_length=1, max_length=64)
    resource_service_id: str = Field(..., min_length=1, max_length=50)
    justification: str = Field(..., min_length=1, max_length=500)
    ticket_id: int | None = Field(default=None, gt=0)
    approved_by: int | None = Field(default=None, gt=0)
    approval_request_ref: str | None = Field(default=None, max_length=64)
    expires_in_hours: int | None = Field(default=None, ge=1, le=8760)
    idempotency_key: str | None = Field(default=None, max_length=100)


class IAMRoleBindingResponse(BaseModel):
    binding_id: int
    binding_ref: str
    principal_employee_id: int
    role_name: str
    resource_service_id: str
    status: IAMBindingStatus
    granted_by_employee_id: int
    approval_request_id: int | None = None
    ticket_id: int | None = None
    justification: str
    idempotency_key: str | None = None
    expires_at: datetime.datetime | None = None
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class IAMApprovalRequestCreateSchema(BaseModel):
    target_principal_employee_id: int = Field(..., gt=0)
    requested_role: str = Field(..., min_length=1, max_length=64)
    resource_service_id: str = Field(..., min_length=1, max_length=50)
    approver_employee_id: int = Field(..., gt=0)
    justification: str = Field(..., min_length=1, max_length=500)
    requester_employee_id: int | None = Field(default=None, gt=0)
    ticket_id: int | None = Field(default=None, gt=0)
    idempotency_key: str | None = Field(default=None, max_length=100)


class IAMApprovalRequestResponse(BaseModel):
    request_id: int
    request_ref: str
    requester_employee_id: int
    target_principal_employee_id: int
    requested_role: str
    resource_service_id: str
    approver_employee_id: int
    ticket_id: int | None = None
    justification: str
    status: IAMApprovalStatus
    decision_reason: str | None = None
    idempotency_key: str | None = None
    created_at: datetime.datetime
    decided_at: datetime.datetime | None = None
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------
# Organization & Engineering Subsystem Schemas
# ------------------------------------------------------------------


class EmployeeResponse(BaseModel):
    employee_id: int
    department_id: str
    first_name: str
    last_name: str
    full_name: str
    email: str
    role_title: str
    status: EmployeeStatus
    model_config = ConfigDict(from_attributes=True)


class EngineeringTaskCreateSchema(BaseModel):
    task_id: str = Field(..., min_length=1, max_length=50)
    title: str = Field(..., min_length=1, max_length=255)
    service_id: str | None = Field(default=None, max_length=50)
    assignee_id: int | None = Field(default=None, gt=0)
    pr_url: str | None = Field(default=None, max_length=255)
    idempotency_key: str | None = Field(default=None, max_length=100)


class EngineeringTaskUpdateSchema(BaseModel):
    status: EngineeringTaskStatus | str | None = None
    assignee_id: int | None = Field(default=None, gt=0)
    pr_url: str | None = Field(default=None, max_length=255)
    title: str | None = Field(default=None, min_length=1, max_length=255)


class EngineeringTaskResponse(BaseModel):
    task_id: str
    service_id: str | None = None
    assignee_id: int | None = None
    title: str
    status: EngineeringTaskStatus
    pr_url: str | None = None
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


class DeploymentApplySchema(BaseModel):
    service_id: str = Field(..., min_length=1, max_length=50)
    engineering_task_id: str = Field(..., min_length=1, max_length=50)
    approval_ref: str = Field(default="", max_length=64)
    image_tag: str = Field(..., min_length=1, max_length=128)
    replicas: int = Field(..., ge=1)
    env_flags: dict[str, Any] | None = None
    expected_revision: int | None = Field(default=None, ge=1)
    idempotency_key: str | None = Field(default=None, max_length=100)


class DeploymentRollbackSchema(BaseModel):
    target_revision: int = Field(..., ge=1)
    reason: str = Field(
        default="Rollback to known-good deployment revision",
        min_length=1,
        max_length=500,
    )
    force_overwrite_intervening: bool = False
    expected_revision: int | None = Field(default=None, ge=1)
    idempotency_key: str | None = Field(default=None, max_length=100)


class DeploymentManifestPatchSchema(BaseModel):
    manifest_updates: dict[str, Any] = Field(
        ...,
        description="Selective manifest fields or env_flags to patch on top of expected_revision",
    )
    expected_revision: int = Field(..., ge=1)
    reason: str = Field(
        default="Selective manifest compensation",
        min_length=1,
        max_length=500,
    )
    idempotency_key: str | None = Field(default=None, max_length=100)


class DeploymentStateResponse(BaseModel):
    service_id: str
    service_status: ServiceStatus | str
    revision: int
    image_tag: str
    replicas: int
    env_flags: dict[str, Any] = Field(default_factory=dict)
    status: DeploymentStatus | str
    engineering_task_id: str | None = None
    approval_ref: str | None = None
    known_good_revision: int | None = None
    last_idempotency_key: str | None = None
    updated_by_actor: str
    version: int
    updated_at: datetime.datetime
    irreversible_outbox_count: int = 0
    model_config = ConfigDict(from_attributes=True)


class DeploymentRevisionResponse(BaseModel):
    revision_id: int
    service_id: str
    revision_number: int
    image_tag: str
    replicas: int
    env_flags_snapshot: dict[str, Any] = Field(default_factory=dict)
    changed_fields: list[str] = Field(default_factory=list)
    previous_values: dict[str, Any] = Field(default_factory=dict)
    change_type: DeploymentChangeType | str
    status_after: DeploymentStatus | str
    engineering_task_id: str | None = None
    approval_ref: str | None = None
    rollback_from_revision: int | None = None
    rollback_target_revision: int | None = None
    author_actor: str
    author_role: str
    reason: str
    idempotency_key: str | None = None
    external_outbox_count: int = 0
    external_outbox_summary: dict[str, Any] | None = None
    created_at: datetime.datetime
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------
# Workflow Subsystem Schemas
# ------------------------------------------------------------------


class OrderWorkflowItemSchema(BaseModel):
    product_id: int = Field(..., gt=0)
    quantity: int = Field(..., gt=0)
    unit_price: Decimal | float = Field(default=50.0, ge=0)
    model_config = ConfigDict(extra="allow")


class OrderWorkflowStartSchema(BaseModel):
    customer_id: int = Field(..., gt=0)
    warehouse_id: int = Field(default=1, gt=0)
    items: list[OrderWorkflowItemSchema] | list[dict[str, Any]] = Field(..., min_length=1)
    payment_method: str = "CREDIT_CARD"
    shipping_address: str | None = None
    shipping_address_id: int | None = None
    idempotency_key: str | None = None
    model_config = ConfigDict(extra="allow")


class RefundWorkflowStartSchema(BaseModel):
    order_id: int = Field(..., gt=0)
    amount: Decimal | float = Field(..., gt=0)
    reason: str = Field(..., min_length=1, max_length=255)
    return_required: bool = False
    item_condition: str = "RESTOCKABLE"
    payment_id: int | None = None
    idempotency_key: str | None = None
    model_config = ConfigDict(extra="allow")


class OnboardingWorkflowStartSchema(BaseModel):
    email: EmailStr | str
    full_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    phone: str | None = None
    tier: str = "STANDARD"
    address: dict[str, Any] | None = None
    subscription_plan: str = "BASIC_MONTHLY"
    billing_interval: str = "MONTHLY"
    payment_token: str | None = None
    idempotency_key: str | None = None
    model_config = ConfigDict(extra="allow")


class ReplenishmentWorkflowStartSchema(BaseModel):
    warehouse_id: int = Field(default=1, gt=0)
    product_id: int = Field(..., gt=0)
    reorder_quantity: int = Field(default=50, gt=0)
    supplier_id: int | None = None
    supplier_name: str = "Default Supplier"
    idempotency_key: str | None = None
    model_config = ConfigDict(extra="allow")


class IncidentWorkflowStartSchema(BaseModel):
    service_id: Any = 1
    severity: str = "SEV2"
    summary: str = Field(..., min_length=1)
    mitigation_steps: str | None = None
    commander_id: int | None = None
    commander_employee_id: int | None = None
    idempotency_key: str | None = None
    model_config = ConfigDict(extra="allow")


# Generic and Recovery Request Schemas


class WorkflowStartSchema(BaseModel):
    """Payload for starting a new multi-step business workflow."""

    initial_context: dict[str, Any] = Field(
        default_factory=dict,
        description="Initial workflow context parameters",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=100,
        description="Optional unique idempotency key",
    )
    model_config = ConfigDict(extra="allow")


class WorkflowRetrySchema(BaseModel):
    """Payload for re-attempting a failed step in a blocked workflow."""

    step_name: str | None = Field(
        default=None,
        description="Optional specific step name to retry",
    )
    override_payload: dict[str, Any] | None = Field(
        default=None,
        description="Optional context override parameters for the retried step",
    )
    parameters: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(extra="allow")


class WorkflowRetryStepSchema(WorkflowRetrySchema):
    pass


class WorkflowResumeSchema(BaseModel):
    """Payload for resuming a blocked workflow after external resolution."""

    notes: str | None = Field(
        default=None,
        description="Audit notes explaining out-of-band resolution",
    )
    parameters: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(extra="allow")


class WorkflowAdjustSchema(BaseModel):
    """Payload for modifying workflow context and continuing execution."""

    adjustments: dict[str, Any] = Field(
        default_factory=dict,
        description="Key-value dictionary to merge into context_data",
    )
    updated_payload: dict[str, Any] = Field(default_factory=dict)
    resume_immediately: bool = Field(
        default=True,
        description="Whether to immediately continue execution from current step",
    )
    model_config = ConfigDict(extra="allow")


class WorkflowAdjustAndResumeSchema(WorkflowAdjustSchema):
    pass


class WorkflowCancelSchema(BaseModel):
    """Payload for explicitly cancelling a workflow with resource deallocation."""

    reason: str = Field(
        default="Cancelled via authorized recovery",
        min_length=1,
        max_length=500,
        description="Business justification for cancelling the workflow",
    )
    model_config = ConfigDict(extra="allow")


class WorkflowCancelWithRestockSchema(WorkflowCancelSchema):
    pass


class WorkflowRecoverSchema(BaseModel):
    """Payload for unified authorized recovery handler."""

    action: str = Field(
        default="RETRY_STEP",
        description="Recovery action: RETRY_STEP, ADJUST_AND_RESUME, or CANCEL_AND_RELEASE",
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Action-specific parameters",
    )
    model_config = ConfigDict(extra="allow")


class WorkflowRecoverActionSchema(WorkflowRecoverSchema):
    pass


class WorkflowStepResponse(BaseModel):
    """Response representation of a persisted step in workflow_steps."""

    step_id: int
    workflow_id: uuid.UUID
    step_name: str
    step_status: StepStatus
    input_payload: dict[str, Any] | None = None
    output_payload: dict[str, Any] | None = None
    error_message: str | None = None
    executed_at: datetime.datetime

    model_config = ConfigDict(from_attributes=True, extra="allow")


class WorkflowInstanceResponse(BaseModel):
    """Response representation of a workflow instance header with flattened context fields."""

    workflow_id: uuid.UUID
    workflow_type: WorkflowType
    current_step: str
    status: WorkflowStatus
    context_data: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    created_at: datetime.datetime
    updated_at: datetime.datetime

    # Flattened domain fields for tier 1 tests compatibility
    order_id: int | None = None
    order_number: str | None = None
    refund_id: int | None = None
    refund_number: str | None = None
    customer_id: int | None = None
    customer_email: str | None = None
    subscription_id: int | None = None
    po_number: str | None = None
    purchase_order_id: int | None = None
    reorder_quantity: int | None = None
    incident_number: str | None = None
    incident_id: int | None = None

    model_config = ConfigDict(from_attributes=True, extra="allow")

    @model_validator(mode="before")
    @classmethod
    def _extract_orm_attributes(cls, data: Any) -> Any:
        if hasattr(data, "__table__"):
            d = _extract_orm_dict(data, []) or {}
        elif isinstance(data, dict):
            d = dict(data)
        else:
            return data

        ctx = d.get("context_data") or {}
        if isinstance(ctx, dict):
            for k, v in ctx.items():
                if k not in d:
                    d[k] = v
        # Ensure raw ORM steps collection is never passed into model_extra
        d.pop("steps", None)
        return d


class WorkflowDetailResponse(WorkflowInstanceResponse):
    """Detailed response representation containing full historical step audit log."""

    steps: list[WorkflowStepResponse] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _extract_orm_detail(cls, data: Any) -> Any:
        if hasattr(data, "__table__"):
            d = _extract_orm_dict(data, ["steps"]) or {}
        elif isinstance(data, dict):
            d = dict(data)
        else:
            return data

        ctx = d.get("context_data") or {}
        if isinstance(ctx, dict):
            for k, v in ctx.items():
                if k not in d:
                    d[k] = v

        if "steps" in d and isinstance(d["steps"], list):
            d["steps"] = [
                WorkflowStepResponse.model_validate(s) if hasattr(s, "__table__") else s
                for s in d["steps"]
            ]
        return d
