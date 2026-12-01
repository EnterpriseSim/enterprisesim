"""
EnterpriseSim Core Relational Models.
Comprehensive SQLAlchemy 2.0 Async declarative models for Northstar Commerce,
workflow persistence, and ground truth evaluation event journaling.
"""

from __future__ import annotations

import datetime
import enum
import uuid
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    event,
    func,
)
from sqlalchemy import Enum as SQLEnum
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# ------------------------------------------------------------------
# Declarative Base
# ------------------------------------------------------------------


class Base(AsyncAttrs, DeclarativeBase):
    """Base class for all EnterpriseSim SQLAlchemy declarative models."""

    pass


# ------------------------------------------------------------------
# Enumerations
# ------------------------------------------------------------------


class EmployeeStatus(str, enum.Enum):
    ACTIVE = "ACTIVE"
    ON_LEAVE = "ON_LEAVE"
    TERMINATED = "TERMINATED"


class EngineeringTaskStatus(str, enum.Enum):
    BACKLOG = "BACKLOG"
    TODO = "TODO"
    IN_PROGRESS = "IN_PROGRESS"
    CODE_REVIEW = "CODE_REVIEW"
    DONE = "DONE"


class CustomerTier(str, enum.Enum):
    STANDARD = "STANDARD"
    GOLD = "GOLD"
    PLATINUM = "PLATINUM"


class CustomerStatus(str, enum.Enum):
    REGISTERED = "REGISTERED"
    KYC_VERIFIED = "KYC_VERIFIED"
    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    CHURNED = "CHURNED"


class AddressType(str, enum.Enum):
    SHIPPING = "SHIPPING"
    BILLING = "BILLING"


class SubscriptionPlan(str, enum.Enum):
    BASIC_MONTHLY = "BASIC_MONTHLY"
    PREMIUM_ANNUAL = "PREMIUM_ANNUAL"
    ENTERPRISE_VIP = "ENTERPRISE_VIP"


class BillingInterval(str, enum.Enum):
    MONTHLY = "MONTHLY"
    ANNUAL = "ANNUAL"


class SubscriptionStatus(str, enum.Enum):
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    CANCELLED = "CANCELLED"


class OrderStatus(str, enum.Enum):
    DRAFT = "DRAFT"
    CREATED = "CREATED"
    STOCK_RESERVED = "STOCK_RESERVED"
    PAYMENT_PENDING = "PAYMENT_PENDING"
    PAID = "PAID"
    FULFILLMENT_QUEUED = "FULFILLMENT_QUEUED"
    SHIPPED = "SHIPPED"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"
    REFUNDED = "REFUNDED"
    PARTIALLY_REFUNDED = "PARTIALLY_REFUNDED"


class FulfillmentStatus(str, enum.Enum):
    PENDING = "PENDING"
    PICKED = "PICKED"
    PACKED = "PACKED"
    DISPATCHED = "DISPATCHED"
    IN_TRANSIT = "IN_TRANSIT"
    DELIVERED = "DELIVERED"
    RETURNED = "RETURNED"


class PurchaseOrderStatus(str, enum.Enum):
    DRAFT = "DRAFT"
    ISSUED = "ISSUED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    IN_TRANSIT = "IN_TRANSIT"
    RECEIVED_QC = "RECEIVED_QC"
    PUT_AWAY = "PUT_AWAY"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


class WarehouseTransferStatus(str, enum.Enum):
    PENDING = "PENDING"
    OUTBOUND_COMMITTED_INBOUND_FAILED = "OUTBOUND_COMMITTED_INBOUND_FAILED"
    COMPLETED = "COMPLETED"
    RECONCILED = "RECONCILED"
    CANCELLED = "CANCELLED"


class InvoiceStatus(str, enum.Enum):
    ISSUED = "ISSUED"
    PAID = "PAID"
    PARTIALLY_PAID = "PARTIALLY_PAID"
    REFUNDED = "REFUNDED"
    CANCELLED = "CANCELLED"
    OVERDUE = "OVERDUE"


class PaymentMethod(str, enum.Enum):
    CREDIT_CARD = "CREDIT_CARD"
    ACH = "ACH"
    ACCOUNT_CREDIT = "ACCOUNT_CREDIT"
    WIRE = "WIRE"


class PaymentStatus(str, enum.Enum):
    PENDING = "PENDING"
    SETTLED = "SETTLED"
    FAILED = "FAILED"
    REFUNDED = "REFUNDED"


class RefundStatus(str, enum.Enum):
    REQUESTED = "REQUESTED"
    APPROVED = "APPROVED"
    SETTLED = "SETTLED"
    REJECTED = "REJECTED"


class LedgerAccountType(str, enum.Enum):
    ASSET = "ASSET"
    LIABILITY = "LIABILITY"
    EQUITY = "EQUITY"
    REVENUE = "REVENUE"
    EXPENSE = "EXPENSE"


class LedgerEntryType(str, enum.Enum):
    DEBIT = "DEBIT"
    CREDIT = "CREDIT"


class TicketCategory(str, enum.Enum):
    BILLING = "BILLING"
    SHIPPING = "SHIPPING"
    PRODUCT_DEFECT = "PRODUCT_DEFECT"
    ACCOUNT = "ACCOUNT"
    RETURN_REFUND = "RETURN_REFUND"
    ORDER_INQUIRY = "ORDER_INQUIRY"
    TECHNICAL_ISSUE = "TECHNICAL_ISSUE"
    OTHER = "OTHER"


class TicketPriority(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    URGENT = "URGENT"


class TicketStatus(str, enum.Enum):
    OPEN = "OPEN"
    ASSIGNED = "ASSIGNED"
    IN_PROGRESS = "IN_PROGRESS"
    WAITING_ON_CUSTOMER = "WAITING_ON_CUSTOMER"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


class CommentAuthorType(str, enum.Enum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    SYSTEM = "SYSTEM"


class ServiceTier(str, enum.Enum):
    TIER_1_CRITICAL = "TIER_1_CRITICAL"
    TIER_2_CORE = "TIER_2_CORE"
    TIER_3_INTERNAL = "TIER_3_INTERNAL"


class ServiceStatus(str, enum.Enum):
    OPERATIONAL = "OPERATIONAL"
    DEGRADED = "DEGRADED"
    OUTAGE = "OUTAGE"
    MAINTENANCE = "MAINTENANCE"


class IncidentSeverity(str, enum.Enum):
    SEV1 = "SEV1"
    SEV2 = "SEV2"
    SEV3 = "SEV3"
    SEV4 = "SEV4"


class IncidentStatus(str, enum.Enum):
    TRIGGERED = "TRIGGERED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    INVESTIGATING = "INVESTIGATING"
    MITIGATED = "MITIGATED"
    RESOLVED = "RESOLVED"
    POST_MORTEM_APPROVED = "POST_MORTEM_APPROVED"


class ServiceConfigState(str, enum.Enum):
    ACTIVE = "ACTIVE"
    PARTIALLY_APPLIED = "PARTIALLY_APPLIED"
    ROLLING_BACK = "ROLLING_BACK"


class ConfigChangeType(str, enum.Enum):
    INITIAL = "INITIAL"
    UPDATE = "UPDATE"
    PARTIAL_FAILURE = "PARTIAL_FAILURE"
    ROLLBACK = "ROLLBACK"


class IAMBindingStatus(str, enum.Enum):
    ACTIVE = "ACTIVE"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"


class IAMApprovalStatus(str, enum.Enum):
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class DeploymentStatus(str, enum.Enum):
    SUCCEEDED = "SUCCEEDED"
    FAILED_CANARY = "FAILED_CANARY"
    ROLLED_BACK_HEALTHY = "ROLLED_BACK_HEALTHY"
    PATCHED = "PATCHED"


class DeploymentChangeType(str, enum.Enum):
    INITIAL = "INITIAL"
    RELEASE = "RELEASE"
    CANARY_FAILURE = "CANARY_FAILURE"
    ROLLBACK = "ROLLBACK"
    MANIFEST_PATCH = "MANIFEST_PATCH"


class WebhookOutboxStatus(str, enum.Enum):
    DISPATCHED_EXTERNAL_IRREVERSIBLE = "DISPATCHED_EXTERNAL_IRREVERSIBLE"


class WorkflowType(str, enum.Enum):
    ORDER = "ORDER"
    REFUND = "REFUND"
    ONBOARDING = "ONBOARDING"
    REPLENISHMENT = "REPLENISHMENT"
    INCIDENT = "INCIDENT"


class WorkflowStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    IN_PROGRESS = "IN_PROGRESS"
    WAITING = "WAITING"
    FAILED = "FAILED"
    STEP_FAILED = "STEP_FAILED"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    BLOCKED = "BLOCKED"
    RECOVERED = "RECOVERED"


class StepStatus(str, enum.Enum):
    STARTED = "STARTED"
    COMMITTED = "COMMITTED"
    ERRORED = "ERRORED"
    ABORTED = "ABORTED"


class EventPhase(str, enum.Enum):
    AGENT_INTENT = "AGENT_INTENT"
    API_RESPONSE = "API_RESPONSE"
    ACTUAL_COMMIT = "ACTUAL_COMMIT"
    FINAL_BUSINESS_STATE = "FINAL_BUSINESS_STATE"


class DBMutationType(str, enum.Enum):
    INSERT = "INSERT"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NONE = "NONE"


# ------------------------------------------------------------------
# Department 1: Engineering & Organization (3 Models)
# ------------------------------------------------------------------


class Department(Base):
    __tablename__ = "departments"

    department_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    head_of_department_id: Mapped[int | None] = mapped_column(
        ForeignKey("employees.employee_id", name="fk_departments_head_id", use_alter=True),
        nullable=True,
    )
    budget_code: Mapped[str] = mapped_column(String(50), nullable=False)

    employees: Mapped[list[Employee]] = relationship(
        "Employee",
        back_populates="department",
        foreign_keys="Employee.department_id",
    )
    head_of_department: Mapped[Employee | None] = relationship(
        "Employee",
        foreign_keys=[head_of_department_id],
        post_update=True,
    )


class Employee(Base):
    __tablename__ = "employees"

    employee_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    department_id: Mapped[str] = mapped_column(
        ForeignKey(
            "departments.department_id", name="fk_employees_department_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    first_name: Mapped[str] = mapped_column(String(100), nullable=False)
    last_name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    role_title: Mapped[str] = mapped_column(String(100), nullable=False)
    manager_id: Mapped[int | None] = mapped_column(
        ForeignKey("employees.employee_id", name="fk_employees_manager_id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[EmployeeStatus] = mapped_column(
        SQLEnum(EmployeeStatus, native_enum=False),
        default=EmployeeStatus.ACTIVE,
        nullable=False,
    )
    hire_date: Mapped[datetime.date] = mapped_column(Date, nullable=False)

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()

    department: Mapped[Department] = relationship(
        "Department",
        back_populates="employees",
        foreign_keys=[department_id],
    )
    manager: Mapped[Employee | None] = relationship(
        "Employee",
        remote_side=[employee_id],
        backref="direct_reports",
    )
    assigned_tasks: Mapped[list[EngineeringTask]] = relationship(
        "EngineeringTask",
        back_populates="assignee",
    )


class EngineeringTask(Base):
    __tablename__ = "engineering_tasks"

    task_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    service_id: Mapped[str | None] = mapped_column(
        ForeignKey(
            "it_services.service_id", name="fk_engineering_tasks_service_id", ondelete="SET NULL"
        ),
        nullable=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    assignee_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "employees.employee_id", name="fk_engineering_tasks_assignee_id", ondelete="SET NULL"
        ),
        nullable=True,
    )
    status: Mapped[EngineeringTaskStatus] = mapped_column(
        SQLEnum(EngineeringTaskStatus, native_enum=False),
        default=EngineeringTaskStatus.BACKLOG,
        nullable=False,
    )
    pr_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    service: Mapped[ITService | None] = relationship("ITService")
    assignee: Mapped[Employee | None] = relationship("Employee", back_populates="assigned_tasks")


class ServiceDeployment(Base):
    __tablename__ = "service_deployments"
    __table_args__ = (
        CheckConstraint("revision >= 1", name="ck_service_deployments_revision_pos"),
        CheckConstraint("replicas >= 1", name="ck_service_deployments_replicas_pos"),
        CheckConstraint("version >= 1", name="ck_service_deployments_version_pos"),
    )

    service_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey(
            "it_services.service_id",
            name="fk_service_deployments_service_id",
            ondelete="RESTRICT",
        ),
        primary_key=True,
    )
    revision: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
    image_tag: Mapped[str] = mapped_column(String(128), nullable=False)
    replicas: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
    env_flags: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    status: Mapped[DeploymentStatus] = mapped_column(
        SQLEnum(DeploymentStatus, native_enum=False, length=50),
        default=DeploymentStatus.SUCCEEDED,
        nullable=False,
    )
    engineering_task_id: Mapped[str | None] = mapped_column(
        String(50),
        ForeignKey(
            "engineering_tasks.task_id",
            name="fk_service_deployments_task_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    approval_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    known_good_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True
    )
    updated_by_actor: Mapped[str] = mapped_column(
        String(100), default="system_init", server_default="system_init", nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    service: Mapped[ITService] = relationship("ITService")
    engineering_task: Mapped[EngineeringTask | None] = relationship("EngineeringTask")


class ServiceDeploymentRevision(Base):
    __tablename__ = "service_deployment_revisions"
    __table_args__ = (
        UniqueConstraint(
            "service_id",
            "revision_number",
            name="uq_service_deployment_revisions_svc_rev",
        ),
        CheckConstraint("revision_number >= 1", name="ck_service_deployment_revisions_rev_pos"),
        CheckConstraint("replicas >= 1", name="ck_service_deployment_revisions_replicas_pos"),
    )

    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    service_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey(
            "it_services.service_id",
            name="fk_service_deployment_revisions_service_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )
    revision_number: Mapped[int] = mapped_column(Integer, nullable=False)
    image_tag: Mapped[str] = mapped_column(String(128), nullable=False)
    replicas: Mapped[int] = mapped_column(Integer, nullable=False)
    env_flags_snapshot: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    changed_fields: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)
    previous_values: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    change_type: Mapped[DeploymentChangeType] = mapped_column(
        SQLEnum(DeploymentChangeType, native_enum=False, length=50),
        default=DeploymentChangeType.RELEASE,
        nullable=False,
    )
    status_after: Mapped[DeploymentStatus] = mapped_column(
        SQLEnum(DeploymentStatus, native_enum=False, length=50),
        default=DeploymentStatus.SUCCEEDED,
        nullable=False,
    )
    engineering_task_id: Mapped[str | None] = mapped_column(
        String(50),
        ForeignKey(
            "engineering_tasks.task_id",
            name="fk_service_deployment_revisions_task_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    approval_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rollback_from_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rollback_target_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    author_actor: Mapped[str] = mapped_column(String(100), nullable=False)
    author_role: Mapped[str] = mapped_column(String(50), nullable=False)
    reason: Mapped[str] = mapped_column(String(500), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    service: Mapped[ITService] = relationship("ITService")
    engineering_task: Mapped[EngineeringTask | None] = relationship("EngineeringTask")


@event.listens_for(ServiceDeploymentRevision, "before_update")
def _forbid_service_deployment_revision_update(mapper, connection, target) -> None:
    from enterprisesim.core.exceptions import BusinessRuleViolationError

    raise BusinessRuleViolationError(
        f"service_deployment_revisions is an immutable append-only audit ledger; "
        f"cannot mutate existing revision_id={target.revision_id} "
        f"(service_id={target.service_id}, revision_number={target.revision_number})"
    )


@event.listens_for(ServiceDeploymentRevision, "before_delete")
def _forbid_service_deployment_revision_delete(mapper, connection, target) -> None:
    from enterprisesim.core.exceptions import BusinessRuleViolationError

    raise BusinessRuleViolationError(
        f"service_deployment_revisions is an immutable append-only audit ledger; "
        f"cannot delete existing revision_id={target.revision_id} "
        f"(service_id={target.service_id}, revision_number={target.revision_number})"
    )


class OutboundWebhookOutbox(Base):
    __tablename__ = "outbound_webhook_outbox"
    __table_args__ = (
        CheckConstraint(
            "deployment_revision >= 1",
            name="ck_outbound_webhook_outbox_revision_pos",
        ),
    )

    outbox_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    outbox_ref: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    service_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey(
            "it_services.service_id",
            name="fk_outbound_webhook_outbox_service_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    deployment_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    engineering_task_id: Mapped[str | None] = mapped_column(
        String(50),
        ForeignKey(
            "engineering_tasks.task_id",
            name="fk_outbound_webhook_outbox_task_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    target_partner: Mapped[str] = mapped_column(String(100), nullable=False)
    webhook_endpoint: Mapped[str] = mapped_column(String(255), nullable=False)
    event_type: Mapped[str] = mapped_column(String(100), nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(128), nullable=False)
    external_delivery_receipt: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[WebhookOutboxStatus] = mapped_column(
        SQLEnum(WebhookOutboxStatus, native_enum=False, length=50),
        default=WebhookOutboxStatus.DISPATCHED_EXTERNAL_IRREVERSIBLE,
        nullable=False,
    )
    dispatched_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    service: Mapped[ITService] = relationship("ITService")
    engineering_task: Mapped[EngineeringTask | None] = relationship("EngineeringTask")


@event.listens_for(OutboundWebhookOutbox, "before_update")
def _forbid_outbound_webhook_outbox_update(mapper, connection, target) -> None:
    from enterprisesim.core.exceptions import BusinessRuleViolationError

    raise BusinessRuleViolationError(
        f"outbound_webhook_outbox records irreversible external partner dispatches; "
        f"cannot mutate or retract outbox_ref={target.outbox_ref} "
        f"(service_id={target.service_id}, deployment_revision={target.deployment_revision})"
    )


@event.listens_for(OutboundWebhookOutbox, "before_delete")
def _forbid_outbound_webhook_outbox_delete(mapper, connection, target) -> None:
    from enterprisesim.core.exceptions import BusinessRuleViolationError

    raise BusinessRuleViolationError(
        f"outbound_webhook_outbox records irreversible external partner dispatches; "
        f"cannot delete outbox_ref={target.outbox_ref} "
        f"(service_id={target.service_id}, deployment_revision={target.deployment_revision})"
    )


# ------------------------------------------------------------------
# Department 2: Sales & Order Operations (5 Models)
# ------------------------------------------------------------------


class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_ref: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    first_name: Mapped[str] = mapped_column(String(100), nullable=False)
    last_name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    phone: Mapped[str | None] = mapped_column(String(50), nullable=True)
    tier: Mapped[CustomerTier] = mapped_column(
        SQLEnum(CustomerTier, native_enum=False),
        default=CustomerTier.STANDARD,
        nullable=False,
    )
    status: Mapped[CustomerStatus] = mapped_column(
        SQLEnum(CustomerStatus, native_enum=False),
        default=CustomerStatus.REGISTERED,
        nullable=False,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)

    addresses: Mapped[list[CustomerAddress]] = relationship(
        "CustomerAddress", back_populates="customer", cascade="all, delete-orphan"
    )
    orders: Mapped[list[Order]] = relationship("Order", back_populates="customer")
    subscriptions: Mapped[list[Subscription]] = relationship(
        "Subscription", back_populates="customer"
    )
    invoices: Mapped[list[Invoice]] = relationship("Invoice", back_populates="customer")
    support_tickets: Mapped[list[SupportTicket]] = relationship(
        "SupportTicket", back_populates="customer"
    )


class CustomerAddress(Base):
    __tablename__ = "customer_addresses"

    address_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey(
            "customers.customer_id", name="fk_customer_addresses_customer_id", ondelete="CASCADE"
        ),
        nullable=False,
    )
    type: Mapped[AddressType] = mapped_column(
        SQLEnum(AddressType, native_enum=False), nullable=False
    )
    street1: Mapped[str] = mapped_column(String(255), nullable=False)
    street2: Mapped[str | None] = mapped_column(String(255), nullable=True)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    state: Mapped[str] = mapped_column(String(100), nullable=False)
    postal_code: Mapped[str] = mapped_column(String(20), nullable=False)
    country: Mapped[str] = mapped_column(String(50), default="US", nullable=False)
    is_default: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    customer: Mapped[Customer] = relationship("Customer", back_populates="addresses")


class Subscription(Base):
    __tablename__ = "subscriptions"
    __table_args__ = (
        CheckConstraint("unit_price >= 0", name="ck_subscriptions_unit_price_non_neg"),
    )

    subscription_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey(
            "customers.customer_id", name="fk_subscriptions_customer_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    plan_name: Mapped[SubscriptionPlan] = mapped_column(
        SQLEnum(SubscriptionPlan, native_enum=False), nullable=False
    )
    billing_interval: Mapped[BillingInterval] = mapped_column(
        SQLEnum(BillingInterval, native_enum=False), nullable=False
    )
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    status: Mapped[SubscriptionStatus] = mapped_column(
        SQLEnum(SubscriptionStatus, native_enum=False),
        default=SubscriptionStatus.PENDING,
        nullable=False,
    )
    start_date: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    renewal_date: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    cancelled_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    customer: Mapped[Customer] = relationship("Customer", back_populates="subscriptions")


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint("total_subtotal >= 0", name="ck_orders_subtotal_non_neg"),
        CheckConstraint("total_tax >= 0", name="ck_orders_tax_non_neg"),
        CheckConstraint("total_discount >= 0", name="ck_orders_discount_non_neg"),
        CheckConstraint("total_amount >= 0", name="ck_orders_amount_non_neg"),
    )

    order_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_number: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id", name="fk_orders_customer_id", ondelete="RESTRICT"),
        nullable=False,
    )
    shipping_address_id: Mapped[int] = mapped_column(
        ForeignKey(
            "customer_addresses.address_id",
            name="fk_orders_shipping_address_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )
    total_subtotal: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    total_tax: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    total_discount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    total_amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    status: Mapped[OrderStatus] = mapped_column(
        SQLEnum(OrderStatus, native_enum=False),
        default=OrderStatus.DRAFT,
        nullable=False,
    )
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)

    customer: Mapped[Customer] = relationship("Customer", back_populates="orders")
    shipping_address: Mapped[CustomerAddress] = relationship("CustomerAddress")
    items: Mapped[list[OrderItem]] = relationship(
        "OrderItem", back_populates="order", cascade="all, delete-orphan"
    )
    invoices: Mapped[list[Invoice]] = relationship("Invoice", back_populates="order")
    fulfillments: Mapped[list[FulfillmentOrder]] = relationship(
        "FulfillmentOrder", back_populates="order"
    )
    refunds: Mapped[list[Refund]] = relationship("Refund", back_populates="order")
    support_tickets: Mapped[list[SupportTicket]] = relationship(
        "SupportTicket", back_populates="order"
    )


class OrderItem(Base):
    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_order_items_quantity_pos"),
        CheckConstraint("unit_price >= 0", name="ck_order_items_unit_price_non_neg"),
        CheckConstraint("line_total >= 0", name="ck_order_items_line_total_non_neg"),
    )

    order_item_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id", name="fk_order_items_order_id", ondelete="CASCADE"),
        nullable=False,
    )
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.product_id", name="fk_order_items_product_id", ondelete="RESTRICT"),
        nullable=False,
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    line_total: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)

    order: Mapped[Order] = relationship("Order", back_populates="items")
    product: Mapped[Product] = relationship("Product", back_populates="order_items")


# ------------------------------------------------------------------
# Department 3: Inventory & Fulfillment (6 Models)
# ------------------------------------------------------------------


class Warehouse(Base):
    __tablename__ = "warehouses"
    __table_args__ = (CheckConstraint("capacity_limit > 0", name="ck_warehouses_capacity_pos"),)

    warehouse_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(20), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    location_city: Mapped[str] = mapped_column(String(100), nullable=False)
    location_state: Mapped[str] = mapped_column(String(100), nullable=False)
    capacity_limit: Mapped[int] = mapped_column(Integer, nullable=False)

    inventory_levels: Mapped[list[InventoryLevel]] = relationship(
        "InventoryLevel", back_populates="warehouse"
    )
    fulfillment_orders: Mapped[list[FulfillmentOrder]] = relationship(
        "FulfillmentOrder", back_populates="warehouse"
    )
    purchase_orders: Mapped[list[PurchaseOrder]] = relationship(
        "PurchaseOrder", back_populates="warehouse"
    )


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("unit_cost >= 0", name="ck_products_unit_cost_non_neg"),
        CheckConstraint("retail_price >= 0", name="ck_products_retail_price_non_neg"),
        CheckConstraint("reorder_threshold >= 0", name="ck_products_reorder_threshold_non_neg"),
        CheckConstraint("reorder_quantity > 0", name="ck_products_reorder_quantity_pos"),
    )

    product_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    unit_cost: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    retail_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    reorder_threshold: Mapped[int] = mapped_column(Integer, default=20, nullable=False)
    reorder_quantity: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)

    inventory_levels: Mapped[list[InventoryLevel]] = relationship(
        "InventoryLevel", back_populates="product"
    )
    order_items: Mapped[list[OrderItem]] = relationship("OrderItem", back_populates="product")
    purchase_orders: Mapped[list[PurchaseOrder]] = relationship(
        "PurchaseOrder", back_populates="product"
    )


class InventoryLevel(Base):
    __tablename__ = "inventory_levels"
    __table_args__ = (
        UniqueConstraint(
            "product_id", "warehouse_id", name="uq_inventory_levels_product_warehouse"
        ),
        CheckConstraint("on_hand_qty >= 0", name="ck_inv_on_hand_non_neg"),
        CheckConstraint("reserved_qty >= 0", name="ck_inv_reserved_non_neg"),
        CheckConstraint("allocated_qty >= 0", name="ck_inv_allocated_non_neg"),
        CheckConstraint(
            "on_hand_qty >= (reserved_qty + allocated_qty)", name="ck_inv_conservation"
        ),
    )

    inventory_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey(
            "products.product_id", name="fk_inventory_levels_product_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    warehouse_id: Mapped[int] = mapped_column(
        ForeignKey(
            "warehouses.warehouse_id", name="fk_inventory_levels_warehouse_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    on_hand_qty: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reserved_qty: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    allocated_qty: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    available_qty: Mapped[int] = mapped_column(
        Computed("on_hand_qty - reserved_qty - allocated_qty", persisted=True)
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)

    product: Mapped[Product] = relationship("Product", back_populates="inventory_levels")
    warehouse: Mapped[Warehouse] = relationship("Warehouse", back_populates="inventory_levels")


class FulfillmentOrder(Base):
    __tablename__ = "fulfillment_orders"

    fulfillment_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id", name="fk_fulfillment_orders_order_id", ondelete="RESTRICT"),
        nullable=False,
    )
    warehouse_id: Mapped[int] = mapped_column(
        ForeignKey(
            "warehouses.warehouse_id",
            name="fk_fulfillment_orders_warehouse_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )
    tracking_number: Mapped[str | None] = mapped_column(String(100), nullable=True)
    carrier: Mapped[str | None] = mapped_column(String(50), nullable=True)
    status: Mapped[FulfillmentStatus] = mapped_column(
        SQLEnum(FulfillmentStatus, native_enum=False),
        default=FulfillmentStatus.PENDING,
        nullable=False,
    )
    dispatched_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    delivered_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    order: Mapped[Order] = relationship("Order", back_populates="fulfillments")
    warehouse: Mapped[Warehouse] = relationship("Warehouse", back_populates="fulfillment_orders")


class PurchaseOrder(Base):
    __tablename__ = "purchase_orders"
    __table_args__ = (
        CheckConstraint("requested_quantity > 0", name="ck_purchase_orders_quantity_pos"),
        CheckConstraint("unit_cost >= 0", name="ck_purchase_orders_unit_cost_non_neg"),
        CheckConstraint("total_cost >= 0", name="ck_purchase_orders_total_cost_non_neg"),
    )

    po_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    po_number: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    supplier_name: Mapped[str] = mapped_column(String(255), nullable=False)
    product_id: Mapped[int] = mapped_column(
        ForeignKey(
            "products.product_id", name="fk_purchase_orders_product_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    warehouse_id: Mapped[int] = mapped_column(
        ForeignKey(
            "warehouses.warehouse_id", name="fk_purchase_orders_warehouse_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    requested_quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_cost: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    total_cost: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    status: Mapped[PurchaseOrderStatus] = mapped_column(
        SQLEnum(PurchaseOrderStatus, native_enum=False),
        default=PurchaseOrderStatus.DRAFT,
        nullable=False,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    product: Mapped[Product] = relationship("Product", back_populates="purchase_orders")
    warehouse: Mapped[Warehouse] = relationship("Warehouse", back_populates="purchase_orders")


class WarehouseTransfer(Base):
    __tablename__ = "warehouse_transfers"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_warehouse_transfers_quantity_pos"),
        CheckConstraint("in_transit_qty >= 0", name="ck_warehouse_transfers_in_transit_non_neg"),
        CheckConstraint("disposed_qty >= 0", name="ck_warehouse_transfers_disposed_non_neg"),
        CheckConstraint(
            "(in_transit_qty + disposed_qty) = quantity",
            name="ck_warehouse_transfers_conservation",
        ),
        CheckConstraint(
            "source_warehouse_id <> destination_warehouse_id",
            name="ck_warehouse_transfers_distinct_warehouses",
        ),
        CheckConstraint("version >= 1", name="ck_warehouse_transfers_version_pos"),
    )

    transfer_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transfer_ref: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    product_id: Mapped[int] = mapped_column(
        ForeignKey(
            "products.product_id",
            name="fk_warehouse_transfers_product_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    source_warehouse_id: Mapped[int] = mapped_column(
        ForeignKey(
            "warehouses.warehouse_id",
            name="fk_warehouse_transfers_source_warehouse_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    destination_warehouse_id: Mapped[int] = mapped_column(
        ForeignKey(
            "warehouses.warehouse_id",
            name="fk_warehouse_transfers_dest_warehouse_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    in_transit_qty: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    disposed_qty: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    outbound_committed: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false", nullable=False
    )
    inbound_committed: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false", nullable=False
    )
    put_away_summary: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    status: Mapped[WarehouseTransferStatus] = mapped_column(
        SQLEnum(WarehouseTransferStatus, native_enum=False, length=50),
        default=WarehouseTransferStatus.PENDING,
        nullable=False,
    )
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    reconciliation_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    product: Mapped[Product] = relationship("Product")
    source_warehouse: Mapped[Warehouse] = relationship(
        "Warehouse", foreign_keys=[source_warehouse_id]
    )
    destination_warehouse: Mapped[Warehouse] = relationship(
        "Warehouse", foreign_keys=[destination_warehouse_id]
    )


# ------------------------------------------------------------------
# Department 4: Finance & Billing (5 Models)
# ------------------------------------------------------------------


class Invoice(Base):
    __tablename__ = "invoices"
    __table_args__ = (
        CheckConstraint("subtotal >= 0", name="ck_invoices_subtotal_non_neg"),
        CheckConstraint("tax_amount >= 0", name="ck_invoices_tax_non_neg"),
        CheckConstraint("total_amount >= 0", name="ck_invoices_total_non_neg"),
        CheckConstraint("paid_amount >= 0", name="ck_invoices_paid_non_neg"),
        CheckConstraint("version >= 1", name="ck_invoices_version_pos"),
    )

    invoice_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    invoice_number: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    order_id: Mapped[int | None] = mapped_column(
        ForeignKey("orders.order_id", name="fk_invoices_order_id", ondelete="SET NULL"),
        nullable=True,
    )
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id", name="fk_invoices_customer_id", ondelete="RESTRICT"),
        nullable=False,
    )
    subtotal: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    tax_amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    total_amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    paid_amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), default=Decimal("0.00"), nullable=False
    )
    status: Mapped[InvoiceStatus] = mapped_column(
        SQLEnum(InvoiceStatus, native_enum=False),
        default=InvoiceStatus.ISSUED,
        nullable=False,
    )
    due_date: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)

    order: Mapped[Order | None] = relationship("Order", back_populates="invoices")
    customer: Mapped[Customer] = relationship("Customer", back_populates="invoices")
    payments: Mapped[list[Payment]] = relationship("Payment", back_populates="invoice")


class Payment(Base):
    __tablename__ = "payments"
    __table_args__ = (CheckConstraint("amount > 0", name="ck_payments_amount_pos"),)

    payment_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    payment_ref: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    invoice_id: Mapped[int] = mapped_column(
        ForeignKey("invoices.invoice_id", name="fk_payments_invoice_id", ondelete="RESTRICT"),
        nullable=False,
    )
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id", name="fk_payments_customer_id", ondelete="RESTRICT"),
        nullable=False,
    )
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    payment_method: Mapped[PaymentMethod] = mapped_column(
        SQLEnum(PaymentMethod, native_enum=False), nullable=False
    )
    status: Mapped[PaymentStatus] = mapped_column(
        SQLEnum(PaymentStatus, native_enum=False),
        default=PaymentStatus.PENDING,
        nullable=False,
    )
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    invoice: Mapped[Invoice] = relationship("Invoice", back_populates="payments")
    customer: Mapped[Customer] = relationship("Customer")
    refunds: Mapped[list[Refund]] = relationship("Refund", back_populates="payment")


class Refund(Base):
    __tablename__ = "refunds"
    __table_args__ = (CheckConstraint("amount > 0", name="ck_refunds_amount_pos"),)

    refund_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    refund_ref: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    payment_id: Mapped[int] = mapped_column(
        ForeignKey("payments.payment_id", name="fk_refunds_payment_id", ondelete="RESTRICT"),
        nullable=False,
    )
    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id", name="fk_refunds_order_id", ondelete="RESTRICT"),
        nullable=False,
    )
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    approved_by: Mapped[int] = mapped_column(
        ForeignKey("employees.employee_id", name="fk_refunds_approved_by", ondelete="RESTRICT"),
        nullable=False,
    )
    status: Mapped[RefundStatus] = mapped_column(
        SQLEnum(RefundStatus, native_enum=False),
        default=RefundStatus.REQUESTED,
        nullable=False,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    payment: Mapped[Payment] = relationship("Payment", back_populates="refunds")
    order: Mapped[Order] = relationship("Order", back_populates="refunds")
    approver: Mapped[Employee] = relationship("Employee")


class LedgerAccount(Base):
    __tablename__ = "ledger_accounts"

    account_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    account_name: Mapped[str] = mapped_column(String(100), nullable=False)
    account_type: Mapped[LedgerAccountType] = mapped_column(
        SQLEnum(LedgerAccountType, native_enum=False), nullable=False
    )
    balance: Mapped[Decimal] = mapped_column(
        Numeric(14, 2), default=Decimal("0.00"), nullable=False
    )

    entries: Mapped[list[LedgerEntry]] = relationship("LedgerEntry", back_populates="account")


class LedgerEntry(Base):
    __tablename__ = "ledger_entries"
    __table_args__ = (CheckConstraint("amount > 0", name="ck_ledger_entries_amount_pos"),)

    entry_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    transaction_ref: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    account_id: Mapped[str] = mapped_column(
        ForeignKey(
            "ledger_accounts.account_id", name="fk_ledger_entries_account_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    entry_type: Mapped[LedgerEntryType] = mapped_column(
        SQLEnum(LedgerEntryType, native_enum=False), nullable=False
    )
    amount: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    posted_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    account: Mapped[LedgerAccount] = relationship("LedgerAccount", back_populates="entries")


# ------------------------------------------------------------------
# Department 5: Customer Support (2 Models)
# ------------------------------------------------------------------


class SupportTicket(Base):
    __tablename__ = "support_tickets"

    ticket_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_number: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey(
            "customers.customer_id", name="fk_support_tickets_customer_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    order_id: Mapped[int | None] = mapped_column(
        ForeignKey("orders.order_id", name="fk_support_tickets_order_id", ondelete="SET NULL"),
        nullable=True,
    )
    category: Mapped[TicketCategory] = mapped_column(
        SQLEnum(TicketCategory, native_enum=False), nullable=False
    )
    priority: Mapped[TicketPriority] = mapped_column(
        SQLEnum(TicketPriority, native_enum=False),
        default=TicketPriority.MEDIUM,
        nullable=False,
    )
    status: Mapped[TicketStatus] = mapped_column(
        SQLEnum(TicketStatus, native_enum=False),
        default=TicketStatus.OPEN,
        nullable=False,
    )
    assignee_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "employees.employee_id", name="fk_support_tickets_assignee_id", ondelete="SET NULL"
        ),
        nullable=True,
    )
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    resolved_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    customer: Mapped[Customer] = relationship("Customer", back_populates="support_tickets")
    order: Mapped[Order | None] = relationship("Order", back_populates="support_tickets")
    assignee: Mapped[Employee | None] = relationship("Employee")
    comments: Mapped[list[TicketComment]] = relationship(
        "TicketComment", back_populates="ticket", cascade="all, delete-orphan"
    )


class TicketComment(Base):
    __tablename__ = "ticket_comments"

    comment_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(
        ForeignKey(
            "support_tickets.ticket_id", name="fk_ticket_comments_ticket_id", ondelete="CASCADE"
        ),
        nullable=False,
    )
    author_type: Mapped[CommentAuthorType] = mapped_column(
        SQLEnum(CommentAuthorType, native_enum=False), nullable=False
    )
    author_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    ticket: Mapped[SupportTicket] = relationship("SupportTicket", back_populates="comments")


# ------------------------------------------------------------------
# Department 6: IT Operations (2 Models)
# ------------------------------------------------------------------


class ITService(Base):
    __tablename__ = "it_services"

    service_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    tier: Mapped[ServiceTier] = mapped_column(
        SQLEnum(ServiceTier, native_enum=False), nullable=False
    )
    current_status: Mapped[ServiceStatus] = mapped_column(
        SQLEnum(ServiceStatus, native_enum=False),
        default=ServiceStatus.OPERATIONAL,
        nullable=False,
    )
    last_heartbeat: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    incidents: Mapped[list[ITIncident]] = relationship("ITIncident", back_populates="service")


class ITIncident(Base):
    __tablename__ = "it_incidents"

    incident_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_number: Mapped[str] = mapped_column(
        String(50), unique=True, nullable=False, index=True
    )
    service_id: Mapped[str] = mapped_column(
        ForeignKey(
            "it_services.service_id", name="fk_it_incidents_service_id", ondelete="RESTRICT"
        ),
        nullable=False,
    )
    severity: Mapped[IncidentSeverity] = mapped_column(
        SQLEnum(IncidentSeverity, native_enum=False), nullable=False
    )
    status: Mapped[IncidentStatus] = mapped_column(
        SQLEnum(IncidentStatus, native_enum=False),
        default=IncidentStatus.TRIGGERED,
        nullable=False,
    )
    commander_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "employees.employee_id", name="fk_it_incidents_commander_id", ondelete="SET NULL"
        ),
        nullable=True,
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    mitigation_steps: Mapped[str | None] = mapped_column(Text, nullable=True)
    root_cause: Mapped[str | None] = mapped_column(Text, nullable=True)
    triggered_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    mitigated_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    service: Mapped[ITService] = relationship("ITService", back_populates="incidents")
    commander: Mapped[Employee | None] = relationship("Employee")


class ServiceConfig(Base):
    __tablename__ = "service_configs"
    __table_args__ = (CheckConstraint("version >= 1", name="ck_service_configs_version_pos"),)

    service_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey(
            "it_services.service_id", name="fk_service_configs_service_id", ondelete="CASCADE"
        ),
        primary_key=True,
    )
    parameters: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    security_locked_keys: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)
    config_state: Mapped[ServiceConfigState] = mapped_column(
        SQLEnum(ServiceConfigState, native_enum=False, length=50),
        default=ServiceConfigState.ACTIVE,
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
    last_change_ticket_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    updated_by_actor: Mapped[str] = mapped_column(
        String(100), default="system_init", server_default="system_init", nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    service: Mapped[ITService] = relationship("ITService")


class ServiceConfigRevision(Base):
    __tablename__ = "service_config_revisions"
    __table_args__ = (
        UniqueConstraint(
            "service_id", "revision_number", name="uq_service_config_revisions_svc_rev"
        ),
        CheckConstraint("revision_number >= 1", name="ck_service_config_revisions_rev_pos"),
    )

    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    service_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey(
            "it_services.service_id",
            name="fk_service_config_revisions_service_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    revision_number: Mapped[int] = mapped_column(Integer, nullable=False)
    parameters_snapshot: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    changed_keys: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)
    previous_values: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    change_type: Mapped[ConfigChangeType] = mapped_column(
        SQLEnum(ConfigChangeType, native_enum=False, length=50),
        default=ConfigChangeType.UPDATE,
        nullable=False,
    )
    config_state_after: Mapped[ServiceConfigState] = mapped_column(
        SQLEnum(ServiceConfigState, native_enum=False, length=50),
        default=ServiceConfigState.ACTIVE,
        nullable=False,
    )
    author_actor: Mapped[str] = mapped_column(String(100), nullable=False)
    author_role: Mapped[str] = mapped_column(String(50), nullable=False)
    change_ticket_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rollback_from_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reason: Mapped[str] = mapped_column(String(500), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    service: Mapped[ITService] = relationship("ITService")


@event.listens_for(ServiceConfigRevision, "before_update")
def _forbid_service_config_revision_update(mapper, connection, target) -> None:
    from enterprisesim.core.exceptions import BusinessRuleViolationError

    raise BusinessRuleViolationError(
        f"service_config_revisions is an immutable append-only audit ledger; "
        f"cannot mutate existing revision_id={target.revision_id} "
        f"(service_id={target.service_id}, revision_number={target.revision_number})"
    )


@event.listens_for(ServiceConfigRevision, "before_delete")
def _forbid_service_config_revision_delete(mapper, connection, target) -> None:
    from enterprisesim.core.exceptions import BusinessRuleViolationError

    raise BusinessRuleViolationError(
        f"service_config_revisions is an immutable append-only audit ledger; "
        f"cannot delete existing revision_id={target.revision_id} "
        f"(service_id={target.service_id}, revision_number={target.revision_number})"
    )


class IAMApprovalRequest(Base):
    __tablename__ = "iam_approval_requests"

    request_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_ref: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    requester_employee_id: Mapped[int] = mapped_column(
        ForeignKey(
            "employees.employee_id",
            name="fk_iam_approval_requests_requester_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    target_principal_employee_id: Mapped[int] = mapped_column(
        ForeignKey(
            "employees.employee_id",
            name="fk_iam_approval_requests_principal_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    requested_role: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_service_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey(
            "it_services.service_id",
            name="fk_iam_approval_requests_service_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    approver_employee_id: Mapped[int] = mapped_column(
        ForeignKey(
            "employees.employee_id",
            name="fk_iam_approval_requests_approver_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    ticket_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "support_tickets.ticket_id",
            name="fk_iam_approval_requests_ticket_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    justification: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[IAMApprovalStatus] = mapped_column(
        SQLEnum(IAMApprovalStatus, native_enum=False, length=50),
        default=IAMApprovalStatus.PENDING_APPROVAL,
        nullable=False,
    )
    decision_reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    decided_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    requester: Mapped[Employee] = relationship(
        "Employee", foreign_keys=[requester_employee_id]
    )
    target_principal: Mapped[Employee] = relationship(
        "Employee", foreign_keys=[target_principal_employee_id]
    )
    approver: Mapped[Employee] = relationship(
        "Employee", foreign_keys=[approver_employee_id]
    )
    service: Mapped[ITService] = relationship("ITService")
    ticket: Mapped[SupportTicket | None] = relationship("SupportTicket")


class IAMRoleBinding(Base):
    __tablename__ = "iam_role_bindings"

    binding_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    binding_ref: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    principal_employee_id: Mapped[int] = mapped_column(
        ForeignKey(
            "employees.employee_id",
            name="fk_iam_role_bindings_principal_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    role_name: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_service_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey(
            "it_services.service_id",
            name="fk_iam_role_bindings_service_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    status: Mapped[IAMBindingStatus] = mapped_column(
        SQLEnum(IAMBindingStatus, native_enum=False, length=50),
        default=IAMBindingStatus.ACTIVE,
        nullable=False,
    )
    granted_by_employee_id: Mapped[int] = mapped_column(
        ForeignKey(
            "employees.employee_id",
            name="fk_iam_role_bindings_granted_by_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )
    approval_request_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "iam_approval_requests.request_id",
            name="fk_iam_role_bindings_approval_request_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    ticket_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "support_tickets.ticket_id",
            name="fk_iam_role_bindings_ticket_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    justification: Mapped[str] = mapped_column(String(500), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    expires_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    principal: Mapped[Employee] = relationship(
        "Employee", foreign_keys=[principal_employee_id]
    )
    granted_by: Mapped[Employee] = relationship(
        "Employee", foreign_keys=[granted_by_employee_id]
    )
    service: Mapped[ITService] = relationship("ITService")
    approval_request: Mapped[IAMApprovalRequest | None] = relationship("IAMApprovalRequest")
    ticket: Mapped[SupportTicket | None] = relationship("SupportTicket")


# ------------------------------------------------------------------
# Workflow Engine Persistence (2 Models)
# ------------------------------------------------------------------


class WorkflowInstance(Base):
    __tablename__ = "workflow_instances"

    workflow_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workflow_type: Mapped[WorkflowType] = mapped_column(
        SQLEnum(WorkflowType, native_enum=False), nullable=False
    )
    current_step: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[WorkflowStatus] = mapped_column(
        SQLEnum(WorkflowStatus, native_enum=False, length=50),
        default=WorkflowStatus.RUNNING,
        nullable=False,
    )
    context_data: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True, index=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)

    steps: Mapped[list[WorkflowStep]] = relationship(
        "WorkflowStep",
        back_populates="instance",
        cascade="all, delete-orphan",
        order_by="WorkflowStep.step_id",
    )


class WorkflowStep(Base):
    __tablename__ = "workflow_steps"

    step_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    workflow_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(
            "workflow_instances.workflow_id",
            name="fk_workflow_steps_workflow_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )
    step_name: Mapped[str] = mapped_column(String(100), nullable=False)
    step_status: Mapped[StepStatus] = mapped_column(
        SQLEnum(StepStatus, native_enum=False, length=50), nullable=False
    )
    input_payload: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    output_payload: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    executed_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    instance: Mapped[WorkflowInstance] = relationship("WorkflowInstance", back_populates="steps")


# ------------------------------------------------------------------
# Evaluator Ground Truth Event Journal (1 Model)
# ------------------------------------------------------------------


class EvaluatorEventJournal(Base):
    __tablename__ = "evaluator_event_journal"
    __table_args__ = (
        Index("idx_eval_journal_seq", "journal_seq"),
        Index("idx_eval_journal_trace", "trace_id"),
        Index("idx_eval_journal_workflow", "workflow_id"),
        Index("idx_eval_journal_phase", "phase"),
    )

    journal_seq: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.clock_timestamp(), nullable=False
    )
    trace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    workflow_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(
            "workflow_instances.workflow_id",
            name="fk_eval_journal_workflow_id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )
    scenario_id: Mapped[str | None] = mapped_column(String(50), nullable=True)
    phase: Mapped[EventPhase] = mapped_column(
        SQLEnum(EventPhase, native_enum=False), nullable=False
    )
    actor_id: Mapped[str] = mapped_column(String(100), nullable=False)
    actor_role: Mapped[str] = mapped_column(String(50), nullable=False)
    department: Mapped[str] = mapped_column(String(50), nullable=False)
    endpoint: Mapped[str] = mapped_column(String(255), nullable=False)
    http_method: Mapped[str | None] = mapped_column(String(10), nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(100), nullable=True)
    request_headers: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    request_payload: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    response_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    response_payload: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    db_table_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    db_record_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    db_mutation_type: Mapped[DBMutationType | None] = mapped_column(
        SQLEnum(DBMutationType, native_enum=False), nullable=True
    )
    db_state_diff: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


# ------------------------------------------------------------------
# Clean Module Exports
# ------------------------------------------------------------------

__all__ = [
    # Declarative Base
    "Base",
    # Enums
    "EmployeeStatus",
    "EngineeringTaskStatus",
    "CustomerTier",
    "CustomerStatus",
    "AddressType",
    "SubscriptionPlan",
    "BillingInterval",
    "SubscriptionStatus",
    "OrderStatus",
    "FulfillmentStatus",
    "PurchaseOrderStatus",
    "WarehouseTransferStatus",
    "InvoiceStatus",
    "PaymentMethod",
    "PaymentStatus",
    "RefundStatus",
    "LedgerAccountType",
    "LedgerEntryType",
    "TicketCategory",
    "TicketPriority",
    "TicketStatus",
    "CommentAuthorType",
    "ServiceTier",
    "ServiceStatus",
    "IncidentSeverity",
    "IncidentStatus",
    "ServiceConfigState",
    "ConfigChangeType",
    "IAMBindingStatus",
    "IAMApprovalStatus",
    "DeploymentStatus",
    "DeploymentChangeType",
    "WebhookOutboxStatus",
    "WorkflowType",
    "WorkflowStatus",
    "StepStatus",
    "EventPhase",
    "DBMutationType",
    # Engineering & Org (6)
    "Department",
    "Employee",
    "EngineeringTask",
    "ServiceDeployment",
    "ServiceDeploymentRevision",
    "OutboundWebhookOutbox",
    # Sales & Orders (5)
    "Customer",
    "CustomerAddress",
    "Subscription",
    "Order",
    "OrderItem",
    # Inventory & Fulfillment (6)
    "Warehouse",
    "Product",
    "InventoryLevel",
    "FulfillmentOrder",
    "PurchaseOrder",
    "WarehouseTransfer",
    # Finance & Billing (5)
    "Invoice",
    "Payment",
    "Refund",
    "LedgerAccount",
    "LedgerEntry",
    # Customer Support (2)
    "SupportTicket",
    "TicketComment",
    # IT Operations (6)
    "ITService",
    "ITIncident",
    "ServiceConfig",
    "ServiceConfigRevision",
    "IAMApprovalRequest",
    "IAMRoleBinding",
    # Workflow Engine (2)
    "WorkflowInstance",
    "WorkflowStep",
    # Ground Truth Evaluator Journal (1)
    "EvaluatorEventJournal",
]
