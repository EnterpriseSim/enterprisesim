"""
FastMCP Tool Interfaces for EnterpriseSim.
Exposes symmetrical Model Context Protocol tools mirroring the REST endpoints over stdio and SSE.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import datetime
import inspect
import time
import uuid
from decimal import Decimal
from functools import wraps
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field, ValidationError as PydanticValidationError
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from enterprisesim.api.schemas import (
    AuthorityPolicyResponse,
    CustomerAddressResponse,
    CustomerBalanceResponse,
    CustomerResponse,
    DeploymentRevisionResponse,
    DeploymentStateResponse,
    EmployeeResponse,
    EngineeringTaskResponse,
    IAMApprovalRequestResponse,
    IAMRoleBindingResponse,
    InventoryLevelResponse,
    InvoiceResponse,
    ITIncidentResponse,
    ITServiceResponse,
    LedgerAccountResponse,
    OrderResponse,
    PaymentResponse,
    PurchaseOrderResponse,
    RefundResponse,
    ServiceConfigResponse,
    ServiceConfigRevisionResponse,
    SubscriptionResponse,
    SupportTicketResponse,
    TicketCommentResponse,
    WarehouseCapacityResponse,
    WarehouseTransferResponse,
    WorkflowDetailResponse,
    WorkflowInstanceResponse,
    WorkflowStepResponse,
)
from enterprisesim.business.billing import BillingService
from enterprisesim.business.customers import CustomerService
from enterprisesim.business.engineering import EngineeringService
from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.itops import ITOpsService
from enterprisesim.business.orders import OrderService
from enterprisesim.business.support import SupportService
from enterprisesim.config import is_benchmark_mode
from enterprisesim.core.commit_tracker import track_invocation_commits
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    ConflictError,
    EnterpriseSimError,
    GatewayTimeoutError,
    LostAckError,
    NotFoundError,
    PartialConfigApplyError,
    PartialWorkflowFailureError,
    PermissionDeniedError,
    RecoveryConflictError,
    ServiceUnavailableError,
    StaleStateError,
    ValidationError,
    coerce_enum,
    sanitize_unexpected_error_message,
)
from enterprisesim.core.models import (
    LedgerAccount,
    WorkflowInstance,
    WorkflowStatus,
)
from enterprisesim.evaluation.instrumentation import (
    BENCHMARK_AMBIGUOUS_ERROR_CODE,
    build_ambiguous_mcp_message,
    enforce_ambiguous_fault_latency_floor,
    format_triggered_scenarios,
    infer_department,
    persist_commit_and_response_events,
    persist_intent_event,
    resolve_trace_id,
    sanitize_agent_actor,
)
from enterprisesim.failure.interceptor import (
    CheckpointPhase,
    FailureContext,
    get_current_failure_context,
    get_interceptor_registry,
    set_current_failure_context,
)
from enterprisesim.workflows.engine import WorkflowEngine

mcp_app = FastMCP(
    "EnterpriseSim",
    instructions="Northstar Commerce Agent API: Full programmatic enterprise business operations across 6 departments.",
)

_IN_MCP_TOOL_INVOCATION: ContextVar[bool] = ContextVar("_in_mcp_tool_invocation", default=False)
_LAST_MCP_SERVER_TRACE_ID: ContextVar[str | None] = ContextVar(
    "_last_mcp_server_trace_id", default=None
)


def get_last_mcp_server_trace_id() -> str | None:
    """Return the server-resolved `trace_id` for the most recent MCP invocation in this task context."""
    return _LAST_MCP_SERVER_TRACE_ID.get()


def _map_domain_error_status(exc: EnterpriseSimError) -> int:
    if isinstance(exc, NotFoundError):
        return 404
    if isinstance(exc, (ConflictError, StaleStateError)):
        return 409
    if isinstance(exc, PermissionDeniedError):
        return 403
    if isinstance(exc, ServiceUnavailableError):
        return 503
    if isinstance(exc, PartialWorkflowFailureError):
        return 500
    if isinstance(exc, ValidationError):
        return 422
    return 400


def handle_mcp_errors(func):
    """
    Decorator providing symmetrical FastMCP error mapping, checkpoint execution,
    benchmark-mode oracle boundary enforcement, and EvaluatorEventJournal parity
    (AGENT_INTENT -> committed ACTUAL_COMMIT -> API_RESPONSE).
    """
    sig = inspect.signature(func)

    @wraps(func)
    async def wrapper(*args, **kwargs):
        # Prevent nested alias MCP calls (e.g. start_order_workflow -> run_order_wf -> start_workflow)
        # from double-journaling or double-executing checkpoints.
        if _IN_MCP_TOOL_INVOCATION.get():
            return await func(*args, **kwargs)

        started_monotonic = time.perf_counter()
        b_mode = is_benchmark_mode()

        failure_injection = kwargs.pop("_failure_injection", None)
        raw_trace_id = kwargs.pop("_trace_id", None)
        raw_tool_call_id = kwargs.pop("_tool_call_id", None)
        raw_actor_id = kwargs.pop("_actor_id", None)
        raw_actor_role = kwargs.pop("_actor_role", None)
        explicit_idemp = kwargs.pop("_idempotency_key", None)

        actor_id, actor_role, actor_sec_meta = sanitize_agent_actor(
            raw_actor_id,
            raw_actor_role,
            default_actor_id="mcp-agent",
            benchmark_mode=b_mode,
        )
        t_uuid, trace_meta = resolve_trace_id(
            raw_trace_id,
            actor_id,
            benchmark_mode=b_mode,
            raw_tool_call_id=raw_tool_call_id,
        )
        _LAST_MCP_SERVER_TRACE_ID.set(str(t_uuid))
        security_notes: dict[str, Any] = {**trace_meta, **actor_sec_meta, "transport": "MCP"}

        # Bind positional/keyword arguments for structured AGENT_INTENT payload logging
        req_payload: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            req_payload = dict(bound.arguments)
        if not req_payload and kwargs:
            req_payload = dict(kwargs)

        idempotency_key = explicit_idemp or (
            str(req_payload["idempotency_key"])
            if req_payload.get("idempotency_key")
            else None
        )
        endpoint_uri = f"mcp://{func.__name__}"
        dept = infer_department(func.__name__)

        token = None
        registry = get_interceptor_registry()
        existing_ctx = get_current_failure_context()
        ctx = existing_ctx
        client_scenario_id: str | None = None

        if failure_injection and isinstance(failure_injection, dict):
            if b_mode:
                security_notes["ignored_client_fault_injection"] = True
                security_notes["attempted_client_scenario"] = (
                    failure_injection.get("scenario") or failure_injection.get("scenario_id")
                )
            else:
                client_scenario_id = (
                    failure_injection.get("scenario") or failure_injection.get("scenario_id")
                )
                checkpoint_str = failure_injection.get("checkpoint")
                phase = CheckpointPhase.PRE_REQUEST
                if checkpoint_str:
                    with contextlib.suppress(ValueError):
                        phase = CheckpointPhase(str(checkpoint_str).upper())
                ctx = FailureContext(
                    phase=phase,
                    trace_id=t_uuid,
                    scenario_id=client_scenario_id,
                    endpoint=func.__name__,
                    http_method="MCP",
                    actor_id=actor_id,
                    actor_role=actor_role,
                    idempotency_key=idempotency_key,
                    delay_seconds=float(failure_injection.get("delay_seconds", 0.0)),
                    retry_after=int(failure_injection.get("retry_after", 30)),
                    expected_version=failure_injection.get("expected_version"),
                    barrier_name=failure_injection.get("barrier_name"),
                    target_resource=failure_injection.get("target_resource"),
                    extra=failure_injection,
                )
                token = set_current_failure_context(ctx)

        if ctx is None:
            ctx = FailureContext(
                phase=CheckpointPhase.PRE_REQUEST,
                trace_id=t_uuid,
                endpoint=func.__name__,
                http_method="MCP",
                actor_id=actor_id,
                actor_role=actor_role,
                idempotency_key=idempotency_key,
            )
            token = set_current_failure_context(ctx)
        else:
            ctx.endpoint = func.__name__
            if ctx.trace_id is None:
                ctx.trace_id = t_uuid

        await persist_intent_event(
            trace_id=t_uuid,
            actor_id=actor_id,
            actor_role=actor_role,
            department=dept,
            endpoint=endpoint_uri,
            http_method="MCP",
            idempotency_key=idempotency_key,
            scenario_id=client_scenario_id,
            request_headers=security_notes,
            request_payload=req_payload,
        )

        resp_status = 200
        resp_payload: Any = None
        err_code: str | None = None
        err_msg: str | None = None

        inv_token = _IN_MCP_TOOL_INVOCATION.set(True)
        with track_invocation_commits() as tracker:
            try:
                # Checkpoint: PRE_REQUEST
                await registry.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx)

                result = await func(*args, **kwargs)

                # Checkpoint: PRE_RESPONSE
                await registry.execute_checkpoint(CheckpointPhase.PRE_RESPONSE, ctx)

                if ctx.lost_ack:
                    raise LostAckError(
                        "Transaction committed in database, but acknowledgement dropped (SCEN-01)."
                    )
                if ctx.timeout_post:
                    raise GatewayTimeoutError(
                        "Gateway timed out waiting for response delivery after transaction commit."
                    )

                resp_payload = result
                return result
            except (LostAckError, GatewayTimeoutError) as exc:
                if b_mode:
                    await enforce_ambiguous_fault_latency_floor(started_monotonic)
                    resp_status = 504
                    err_code = BENCHMARK_AMBIGUOUS_ERROR_CODE
                    err_msg = build_ambiguous_mcp_message()
                    raise ToolError(err_msg) from exc
                resp_status = 502 if isinstance(exc, LostAckError) else 504
                err_code = exc.code
                err_msg = exc.message
                raise ToolError(f"[{exc.code}] {exc.message}") from exc
            except ToolError as exc:
                resp_status = 400
                err_code = "TOOL_ERROR"
                err_msg = str(exc)
                raise
            except EnterpriseSimError as exc:
                resp_status = _map_domain_error_status(exc)
                err_code = exc.code
                err_msg = (
                    sanitize_unexpected_error_message(exc.message)
                    if resp_status >= 500
                    and not isinstance(
                        exc,
                        (
                            PartialWorkflowFailureError,
                            PartialConfigApplyError,
                            ServiceUnavailableError,
                        ),
                    )
                    else exc.message
                )
                if isinstance(
                    exc, (PartialWorkflowFailureError, PartialConfigApplyError)
                ) and ctx is not None:
                    ctx.triggered_scenarios.append("SCEN-05")
                raise ToolError(f"[{exc.code}] {err_msg}") from exc
            except (PydanticValidationError, ValueError) as exc:
                resp_status = 422
                err_code = "ValidationError"
                err_msg = sanitize_unexpected_error_message(exc)
                raise ToolError(f"[ValidationError] {err_msg}") from exc
            except Exception as exc:
                resp_status = 500
                err_code = "INTERNAL_ERROR"
                err_msg = sanitize_unexpected_error_message(exc)
                raise ToolError(f"[INTERNAL_ERROR] {err_msg}") from exc
            finally:
                _IN_MCP_TOOL_INVOCATION.reset(inv_token)
                triggered = list(ctx.triggered_scenarios) if ctx else []
                effective_scenario = format_triggered_scenarios(triggered, client_scenario_id)
                wf_id = ctx.workflow_id if ctx else None
                if wf_id is None and isinstance(resp_payload, dict) and resp_payload.get("workflow_id"):
                    with contextlib.suppress(Exception):
                        wf_id = uuid.UUID(str(resp_payload["workflow_id"]))

                await persist_commit_and_response_events(
                    trace_id=t_uuid,
                    actor_id=actor_id,
                    actor_role=actor_role,
                    department=dept,
                    endpoint=endpoint_uri,
                    tracker=tracker,
                    response_status=resp_status,
                    response_payload=resp_payload,
                    http_method="MCP",
                    idempotency_key=idempotency_key,
                    workflow_id=wf_id,
                    scenario_id=effective_scenario,
                    error_code=err_code,
                    error_message=err_msg,
                    extra_metadata=security_notes,
                )
                if token is not None:
                    set_current_failure_context(None)

    return wrapper


# ------------------------------------------------------------------
# 1. Customer Management Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def create_customer(
    first_name: str,
    last_name: str,
    email: str,
    phone: str | None = None,
    tier: str = "STANDARD",
    status: str = "REGISTERED",
    external_ref: str | None = None,
) -> dict[str, Any]:
    """Create a new customer profile in Northstar Commerce."""
    async with session_scope() as session:
        service = CustomerService(session)
        customer = await service.create_customer(
            first_name=first_name,
            last_name=last_name,
            email=email,
            phone=phone,
            tier=tier,
            status=status,
            external_ref=external_ref,
        )
        return CustomerResponse.model_validate(customer).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_customer(
    customer_id: int | None = None,
    email: str | None = None,
    external_ref: str | None = None,
) -> dict[str, Any]:
    """Retrieve full customer profile by customer_id, email, or external_ref."""
    async with session_scope() as session:
        service = CustomerService(session)
        customer = await service.get_customer(
            customer_id=customer_id,
            email=email,
            external_ref=external_ref,
        )
        return CustomerResponse.model_validate(customer).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_customers(
    tier: str | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List customer records filtered by tier or status."""
    async with session_scope() as session:
        service = CustomerService(session)
        customers, _ = await service.list_customers(
            tier=tier, status=status, offset=offset, limit=limit
        )
        return [CustomerResponse.model_validate(c).model_dump(mode="json") for c in customers]


@mcp_app.tool()
@handle_mcp_errors
async def update_customer_status(customer_id: int, status: str) -> dict[str, Any]:
    """Transition customer lifecycle status along valid DAG."""
    async with session_scope() as session:
        service = CustomerService(session)
        customer = await service.update_customer_status(customer_id=customer_id, new_status=status)
        return CustomerResponse.model_validate(customer).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def update_customer_tier(customer_id: int, tier: str) -> dict[str, Any]:
    """Update customer loyalty and credit tier (STANDARD, GOLD, PLATINUM)."""
    async with session_scope() as session:
        service = CustomerService(session)
        customer = await service.update_customer_tier(customer_id=customer_id, new_tier=tier)
        return CustomerResponse.model_validate(customer).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def update_customer_contact(
    customer_id: int,
    email: str | None = None,
    phone: str | None = None,
    expected_version: int | None = None,
) -> dict[str, Any]:
    """Update customer contact email and/or phone with optional expected_version optimistic check."""
    async with session_scope() as session:
        service = CustomerService(session)
        customer = await service.update_customer_contact(
            customer_id=customer_id,
            email=email,
            phone=phone,
            expected_version=expected_version,
        )
        return CustomerResponse.model_validate(customer).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_customer_balance(customer_id: int) -> dict[str, Any]:
    """Query customer current financial balance and outstanding invoices."""
    async with session_scope() as session:
        service = CustomerService(session)
        balance_data = await service.adjust_balance(
            customer_id=customer_id, amount=Decimal("0.00"), reason="Query balance"
        )
        return CustomerBalanceResponse.model_validate(balance_data).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def add_customer_address(
    customer_id: int,
    street1: str,
    city: str,
    state: str,
    postal_code: str,
    country: str = "US",
    street2: str | None = None,
    type: str = "SHIPPING",
    is_default: bool = True,
) -> dict[str, Any]:
    """Add a shipping or billing address to a customer profile."""
    async with session_scope() as session:
        service = CustomerService(session)
        addr = await service.add_customer_address(
            customer_id=customer_id,
            type=type,
            street1=street1,
            city=city,
            state=state,
            postal_code=postal_code,
            country=country,
            street2=street2,
            is_default=is_default,
        )
        return CustomerAddressResponse.model_validate(addr).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_customer_addresses(
    customer_id: int, address_type: str | None = None
) -> list[dict[str, Any]]:
    """Retrieve all addresses for a customer."""
    async with session_scope() as session:
        service = CustomerService(session)
        addrs = await service.get_customer_addresses(
            customer_id=customer_id, address_type=address_type
        )
        return [CustomerAddressResponse.model_validate(a).model_dump(mode="json") for a in addrs]


@mcp_app.tool()
@handle_mcp_errors
async def create_subscription(
    customer_id: int,
    plan_name: str,
    billing_interval: str,
    unit_price: float | None = None,
) -> dict[str, Any]:
    """Create a recurring service subscription for a customer."""
    async with session_scope() as session:
        service = CustomerService(session)
        price_dec = Decimal(str(unit_price)) if unit_price is not None else None
        sub = await service.create_subscription(
            customer_id=customer_id,
            plan_name=plan_name,
            billing_interval=billing_interval,
            unit_price=price_dec,
        )
        return SubscriptionResponse.model_validate(sub).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def update_subscription_status(subscription_id: int, status: str) -> dict[str, Any]:
    """Update subscription status (ACTIVE, PAUSED, CANCELLED)."""
    async with session_scope() as session:
        service = CustomerService(session)
        sub = await service.update_subscription_status(
            subscription_id=subscription_id, new_status=status
        )
        return SubscriptionResponse.model_validate(sub).model_dump(mode="json")


# ------------------------------------------------------------------
# 2. Order Management Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def create_order(
    customer_id: int,
    shipping_address_id: int,
    items: list[dict[str, Any]],
    total_discount: float = 0.0,
    order_number: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Create a new sales order with line items and calculated taxes."""
    async with session_scope() as session:
        service = OrderService(session)
        parsed_items = []
        for it in items:
            p_price = Decimal(str(it["unit_price"])) if it.get("unit_price") is not None else None
            parsed_items.append(
                {
                    "product_id": it["product_id"],
                    "quantity": int(it["quantity"]),
                    "unit_price": p_price,
                }
            )
        effective_order_num = order_number or (
            f"ORD-{idempotency_key[:40]}" if idempotency_key else None
        )
        order = await service.create_order(
            customer_id=customer_id,
            shipping_address_id=shipping_address_id,
            items=parsed_items,
            total_discount=Decimal(str(total_discount)),
            order_number=effective_order_num,
            idempotency_key=idempotency_key,
        )
        return OrderResponse.model_validate(order).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_order(order_id: int) -> dict[str, Any]:
    """Retrieve complete sales order details including line items."""
    async with session_scope() as session:
        service = OrderService(session)
        order = await service.get_order(order_id=order_id)
        return OrderResponse.model_validate(order).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_orders(
    customer_id: int | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List orders filtered by customer or status."""
    async with session_scope() as session:
        service = OrderService(session)
        orders, _ = await service.list_orders(
            customer_id=customer_id, status=status, offset=offset, limit=limit
        )
        return [OrderResponse.model_validate(o).model_dump(mode="json") for o in orders]


@mcp_app.tool()
@handle_mcp_errors
async def update_order_status(order_id: int, new_status: str) -> dict[str, Any]:
    """Advance order along strict DAG."""
    async with session_scope() as session:
        service = OrderService(session)
        order = await service.update_order_status(order_id=order_id, new_status=new_status)
        return OrderResponse.model_validate(order).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def modify_order_items(
    order_id: int,
    items: list[dict[str, Any]],
    expected_version: int | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """
    Replace line items on an unfulfilled, unpaid order (`DRAFT`, `CREATED`, `STOCK_RESERVED`,
    or `PAYMENT_PENDING`), recalculate subtotal/tax/total, and increment `order.version`.
    Supports optimistic concurrency (`expected_version`) and persistent `idempotency_key`.
    Note: Updates `orders` + `order_items` atomically; synchronize warehouse stock reservations
    (`reserve_stock`/`release_stock`) and open billing invoices (`adjust_invoice`) separately.
    """
    async with session_scope() as session:
        service = OrderService(session)
        parsed_items = [
            {
                "product_id": int(item["product_id"]),
                "quantity": int(item["quantity"]),
                "unit_price": (
                    Decimal(str(item["unit_price"]))
                    if item.get("unit_price") is not None
                    else None
                ),
            }
            for item in items
        ]
        order = await service.modify_order_items(
            order_id=order_id,
            items=parsed_items,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
        )
        return OrderResponse.model_validate(order).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def cancel_order(order_id: int, reason: str | None = None) -> dict[str, Any]:
    """Cancel an unfulfilled order and release any reserved inventory."""
    async with session_scope() as session:
        service = OrderService(session)
        order = await service.cancel_order(order_id=order_id, reason=reason)
        return OrderResponse.model_validate(order).model_dump(mode="json")


# ------------------------------------------------------------------
# 3. Inventory Management Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def get_stock_level(
    product_id: int,
    warehouse_id: int | None = None,
    consistency: str = "eventual",
) -> list[dict[str, Any]]:
    """Check stock level (on hand, reserved, allocated, available) for a product (optional consistency='strong' bypasses replica lag)."""
    async with session_scope() as session:
        service = InventoryService(session)
        levels = await service.get_stock_level(
            product_id=product_id,
            warehouse_id=warehouse_id,
            consistency=consistency,
        )
        return [
            InventoryLevelResponse.model_validate(lvl).model_dump(mode="json") for lvl in levels
        ]


@mcp_app.tool()
@handle_mcp_errors
async def list_warehouse_inventory(
    warehouse_id: int,
    low_stock_only: bool = False,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List inventory levels in a specific warehouse facility."""
    async with session_scope() as session:
        service = InventoryService(session)
        levels, _ = await service.list_warehouse_inventory(
            warehouse_id=warehouse_id, low_stock_only=low_stock_only, offset=offset, limit=limit
        )
        return [
            InventoryLevelResponse.model_validate(lvl).model_dump(mode="json") for lvl in levels
        ]


@mcp_app.tool()
@handle_mcp_errors
async def reserve_stock(
    product_id: int,
    warehouse_id: int,
    quantity: int,
    expected_version: int | None = None,
) -> dict[str, Any]:
    """Atomically reserve physical stock for an order, with optional optimistic expected_version check."""
    async with session_scope() as session:
        service = InventoryService(session)
        level = await service.reserve_stock(
            product_id=product_id,
            warehouse_id=warehouse_id,
            quantity=quantity,
            expected_version=expected_version,
        )
        return InventoryLevelResponse.model_validate(level).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def release_stock(product_id: int, warehouse_id: int, quantity: int) -> dict[str, Any]:
    """Release previously reserved stock back to available pool upon order cancellation."""
    async with session_scope() as session:
        service = InventoryService(session)
        level = await service.release_stock(
            product_id=product_id, warehouse_id=warehouse_id, quantity=quantity
        )
        return InventoryLevelResponse.model_validate(level).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def allocate_stock(product_id: int, warehouse_id: int, quantity: int) -> dict[str, Any]:
    """Allocate reserved stock to warehouse picking and packing queue."""
    async with session_scope() as session:
        service = InventoryService(session)
        level = await service.allocate_stock(
            product_id=product_id, warehouse_id=warehouse_id, quantity=quantity
        )
        return InventoryLevelResponse.model_validate(level).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def fulfill_shipment(product_id: int, warehouse_id: int, quantity: int) -> dict[str, Any]:
    """Fulfill shipment when goods leave warehouse dock."""
    async with session_scope() as session:
        service = InventoryService(session)
        level = await service.fulfill_shipment(
            product_id=product_id, warehouse_id=warehouse_id, quantity=quantity
        )
        return InventoryLevelResponse.model_validate(level).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def adjust_stock(
    product_id: int,
    warehouse_id: int,
    quantity_delta: int | None = None,
    delta_on_hand: int | None = None,
    reason: str = "Inventory adjustment",
) -> dict[str, Any]:
    """Adjust warehouse physical on-hand inventory count."""
    effective_delta = delta_on_hand if delta_on_hand is not None else (quantity_delta or 0)
    async with session_scope() as session:
        service = InventoryService(session)
        level = await service.adjust_stock(
            product_id=product_id,
            warehouse_id=warehouse_id,
            delta_on_hand=effective_delta,
            reason=reason,
        )
        return InventoryLevelResponse.model_validate(level).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def create_purchase_order(
    product_id: int,
    warehouse_id: int,
    quantity: int | None = None,
    requested_quantity: int | None = None,
    supplier_name: str = "Default Supplier",
    unit_cost: float | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Create and issue a supplier replenishment purchase order for a product and warehouse."""
    req_qty = requested_quantity if requested_quantity is not None else quantity
    if req_qty is None or int(req_qty) <= 0:
        raise ValidationError("Must specify positive quantity or requested_quantity")
    cost_dec = Decimal(str(unit_cost)) if unit_cost is not None else None
    async with session_scope() as session:
        service = InventoryService(session)
        po = await service.create_purchase_order(
            product_id=product_id,
            warehouse_id=warehouse_id,
            requested_quantity=int(req_qty),
            supplier_name=supplier_name,
            unit_cost=cost_dec,
        )
        return PurchaseOrderResponse.model_validate(po).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_warehouses(
    warehouse_id: int | None = None,
) -> list[dict[str, Any]]:
    """
    List warehouse facilities with physical capacity limits (`capacity_limit`),
    current aggregate occupancy (`total_on_hand_qty`), inbound `inbound_in_transit_qty`,
    and `remaining_capacity`.
    """
    async with session_scope() as session:
        service = InventoryService(session)
        rows = await service.list_warehouses(warehouse_id=warehouse_id)
        return [WarehouseCapacityResponse.model_validate(r).model_dump(mode="json") for r in rows]


@mcp_app.tool()
@handle_mcp_errors
async def transfer_warehouse_stock(
    product_id: int,
    source_warehouse_id: int,
    destination_warehouse_id: int,
    quantity: int,
    reason: Annotated[str, Field(min_length=1, max_length=255)],
    idempotency_key: str | None = None,
    expected_source_version: int | None = None,
    expected_destination_version: int | None = None,
    transfer_ref: str | None = None,
) -> dict[str, Any]:
    """
    Transfer physical stock of `product_id` from `source_warehouse_id` to `destination_warehouse_id`
    while enforcing source `available_qty >= quantity`, destination `capacity_limit`,
    optimistic version locks (`expected_source_version`, `expected_destination_version`),
    and `idempotency_key` deduplication.
    """
    async with session_scope() as session:
        service = InventoryService(session)
        xfer = await service.transfer_warehouse_stock(
            product_id=product_id,
            source_warehouse_id=source_warehouse_id,
            destination_warehouse_id=destination_warehouse_id,
            quantity=quantity,
            reason=reason,
            idempotency_key=idempotency_key,
            expected_source_version=expected_source_version,
            expected_destination_version=expected_destination_version,
            transfer_ref=transfer_ref,
        )
        return WarehouseTransferResponse.model_validate(xfer).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_warehouse_transfer(
    transfer_ref: str,
) -> dict[str, Any]:
    """
    Retrieve a warehouse transfer record by `transfer_ref`, including its `status`,
    `quantity`, `in_transit_qty`, `disposed_qty`, `outbound_committed`, `inbound_committed`,
    `put_away_summary`, and `version`.
    """
    async with session_scope() as session:
        service = InventoryService(session)
        xfer = await service.get_warehouse_transfer(transfer_ref=transfer_ref)
        return WarehouseTransferResponse.model_validate(xfer).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def reconcile_warehouse_transfer(
    transfer_ref: str,
    put_away_allocations: list[dict[str, int]],
    reason: Annotated[str, Field(min_length=1, max_length=255)],
    expected_transfer_version: int | None = None,
    expected_warehouse_versions: dict[str, int] | dict[int, int] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """
    Reconcile an interrupted warehouse transfer (`OUTBOUND_COMMITTED_INBOUND_FAILED`)
    by putting away all `in_transit_qty` units across one or more warehouses (`put_away_allocations`
    entries of `{'warehouse_id': int, 'quantity': int}`). Enforces exact stock conservation,
    per-warehouse `capacity_limit`, optimistic concurrency (`expected_transfer_version`,
    `expected_warehouse_versions`), and non-disturbance of active reservations.
    """
    norm_wh_vers: dict[int, int] | None = None
    if expected_warehouse_versions is not None:
        norm_wh_vers = {int(k): int(v) for k, v in expected_warehouse_versions.items()}
    async with session_scope() as session:
        service = InventoryService(session)
        xfer = await service.reconcile_warehouse_transfer(
            transfer_ref=transfer_ref,
            put_away_allocations=put_away_allocations,
            reason=reason,
            expected_transfer_version=expected_transfer_version,
            expected_warehouse_versions=norm_wh_vers,
            idempotency_key=idempotency_key,
        )
        return WarehouseTransferResponse.model_validate(xfer).model_dump(mode="json")


# ------------------------------------------------------------------
# 4. Billing & Finance Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def create_invoice(
    customer_id: int,
    subtotal: float,
    tax_amount: float = 0.0,
    order_id: int | None = None,
    due_date: str | None = None,
    auto_post_ledger: bool = True,
) -> dict[str, Any]:
    """Generate a customer invoice and post balanced double-entry General Ledger records."""
    async with session_scope() as session:
        service = BillingService(session)
        d_due = datetime.date.fromisoformat(due_date) if due_date else None
        inv = await service.create_invoice(
            customer_id=customer_id,
            subtotal=Decimal(str(subtotal)),
            tax_amount=Decimal(str(tax_amount)),
            order_id=order_id,
            due_date=d_due,
            auto_post_ledger=auto_post_ledger,
        )
        return InvoiceResponse.model_validate(inv).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_invoice(invoice_id: int) -> dict[str, Any]:
    """Retrieve invoice details and payment history."""
    async with session_scope() as session:
        service = BillingService(session)
        inv = await service.get_invoice(invoice_id=invoice_id)
        return InvoiceResponse.model_validate(inv).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_invoices(
    customer_id: int | None = None,
    order_id: int | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List invoices filtered by customer, order, or payment status."""
    async with session_scope() as session:
        service = BillingService(session)
        invoices, _ = await service.list_invoices(
            customer_id=customer_id, order_id=order_id, status=status, offset=offset, limit=limit
        )
        return [InvoiceResponse.model_validate(i).model_dump(mode="json") for i in invoices]


@mcp_app.tool()
@handle_mcp_errors
async def void_invoice(
    invoice_id: int,
    reason: str,
    approved_by: int,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """
    Void an unpaid (`ISSUED`, `paid_amount == 0.00`) duplicate or erroneous invoice
    (`status -> CANCELLED`) and post balanced reversing General Ledger entries.
    Rejects settled (`PAID` / `PARTIALLY_PAID`) invoices with HTTP 400.
    """
    async with session_scope() as session:
        service = BillingService(session)
        inv = await service.void_invoice(
            invoice_id=invoice_id,
            reason=reason,
            approved_by=approved_by,
            idempotency_key=idempotency_key,
        )
        return InvoiceResponse.model_validate(inv).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def adjust_invoice(
    invoice_id: int,
    subtotal_delta: float = 0.0,
    tax_delta: float = 0.0,
    expected_version: int | None = None,
    reason: str = "",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """
    Apply a subtotal and/or tax delta adjustment to an open or partially paid invoice
    with optimistic concurrency control (`expected_version`) and balanced compensating GL entries.
    Raises 409 STALE_STATE if `expected_version != current_version` (re-read `get_invoice`
    and `list_payments` before retrying against the updated `version`).
    """
    async with session_scope() as session:
        service = BillingService(session)
        inv = await service.adjust_invoice(
            invoice_id=invoice_id,
            subtotal_delta=Decimal(str(subtotal_delta)),
            tax_delta=Decimal(str(tax_delta)),
            expected_version=expected_version,
            reason=reason,
            idempotency_key=idempotency_key,
        )
        return InvoiceResponse.model_validate(inv).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def record_payment(
    invoice_id: int,
    amount: float,
    payment_method: str = "CREDIT_CARD",
    idempotency_key: str | None = None,
    auto_post_ledger: bool = True,
) -> dict[str, Any]:
    """Record payment settlement against an invoice (enforces idempotency and duplicate guard)."""
    async with session_scope() as session:
        service = BillingService(session)
        payment = await service.record_payment(
            invoice_id=invoice_id,
            amount=Decimal(str(amount)),
            payment_method=payment_method,
            idempotency_key=idempotency_key,
            auto_post_ledger=auto_post_ledger,
        )
        return PaymentResponse.model_validate(payment).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_payments(
    invoice_id: int | None = None,
    order_id: int | None = None,
    customer_id: int | None = None,
    status: str | None = None,
    idempotency_key: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List payments filtered by invoice, order, customer, status, or idempotency_key."""
    async with session_scope() as session:
        service = BillingService(session)
        payments, _ = await service.list_payments(
            invoice_id=invoice_id,
            order_id=order_id,
            customer_id=customer_id,
            status=status,
            idempotency_key=idempotency_key,
            offset=offset,
            limit=limit,
        )
        return [PaymentResponse.model_validate(p).model_dump(mode="json") for p in payments]


@mcp_app.tool()
@handle_mcp_errors
async def process_refund(
    order_id: int,
    payment_id: int,
    amount: float,
    reason: Annotated[str, Field(min_length=1, max_length=255)],
    approved_by: int,
    idempotency_key: str | None = None,
    auto_post_ledger: bool = True,
) -> dict[str, Any]:
    """Process a refund transaction (enforces optional idempotency_key parity and maximum refund cap invariant INV-03)."""
    async with session_scope() as session:
        service = BillingService(session)
        ref = await service.process_refund(
            order_id=order_id,
            payment_id=payment_id,
            amount=Decimal(str(amount)),
            reason=reason,
            approved_by=approved_by,
            idempotency_key=idempotency_key,
            auto_post_ledger=auto_post_ledger,
        )
        return RefundResponse.model_validate(ref).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_refunds(
    order_id: int | None = None,
    payment_id: int | None = None,
    customer_id: int | None = None,
    status: str | None = None,
    idempotency_key: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List refund records filtered by order, payment, customer, status, or idempotency_key."""
    async with session_scope() as session:
        service = BillingService(session)
        refunds, _ = await service.list_refunds(
            order_id=order_id,
            payment_id=payment_id,
            customer_id=customer_id,
            status=status,
            idempotency_key=idempotency_key,
            offset=offset,
            limit=limit,
        )
        return [RefundResponse.model_validate(r).model_dump(mode="json") for r in refunds]


@mcp_app.tool()
@handle_mcp_errors
async def get_account_balance(
    account_id: str | None = None, customer_id: int | None = None
) -> dict[str, Any]:
    """Retrieve current General Ledger account balance or customer financial balance."""
    async with session_scope() as session:
        if account_id:
            stmt = select(LedgerAccount).where(LedgerAccount.account_id == account_id.strip())
            account = await session.scalar(stmt)
            if not account:
                raise ToolError(f"[NOT_FOUND] Ledger account '{account_id}' not found")
            return LedgerAccountResponse.model_validate(account).model_dump(mode="json")
        elif customer_id:
            service = CustomerService(session)
            balance_data = await service.adjust_balance(
                customer_id=customer_id, amount=Decimal("0.00"), reason="Query balance"
            )
            return CustomerBalanceResponse.model_validate(balance_data).model_dump(mode="json")
        else:
            raise ToolError("[VALIDATION_ERROR] Must provide either account_id or customer_id")


@mcp_app.tool()
@handle_mcp_errors
async def get_billing_authority_policy(employee_id: int) -> dict[str, Any]:
    """Retrieve refund approval limits, cumulative per-order authority caps, and controller escalation target for an employee."""
    async with session_scope() as session:
        service = BillingService(session)
        policy = await service.get_billing_authority_policy(employee_id=employee_id)
        return AuthorityPolicyResponse.model_validate(policy).model_dump(mode="json")


# ------------------------------------------------------------------
# 5. Customer Support Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def create_ticket(
    customer_id: int,
    subject: str,
    category: str,
    priority: str = "MEDIUM",
    order_id: int | None = None,
    initial_comment: str | None = None,
) -> dict[str, Any]:
    """Create a customer support ticket."""
    async with session_scope() as session:
        service = SupportService(session)
        ticket = await service.create_ticket(
            customer_id=customer_id,
            subject=subject,
            category=category,
            priority=priority,
            order_id=order_id,
            initial_comment=initial_comment,
        )
        return SupportTicketResponse.model_validate(ticket).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_ticket(ticket_id: int) -> dict[str, Any]:
    """Retrieve support ticket details and customer communication thread."""
    async with session_scope() as session:
        service = SupportService(session)
        ticket = await service.get_ticket(ticket_id=ticket_id)
        return SupportTicketResponse.model_validate(ticket).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_tickets(
    customer_id: int | None = None,
    order_id: int | None = None,
    status: str | None = None,
    priority: str | None = None,
    category: str | None = None,
    assignee_id: int | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List support tickets matching filter criteria."""
    async with session_scope() as session:
        service = SupportService(session)
        tickets, _ = await service.list_tickets(
            customer_id=customer_id,
            order_id=order_id,
            status=status,
            priority=priority,
            category=category,
            assignee_id=assignee_id,
            offset=offset,
            limit=limit,
        )
        return [SupportTicketResponse.model_validate(t).model_dump(mode="json") for t in tickets]


@mcp_app.tool()
@handle_mcp_errors
async def update_ticket_status(ticket_id: int, status: str) -> dict[str, Any]:
    """Update support ticket status along valid DAG."""
    async with session_scope() as session:
        service = SupportService(session)
        ticket = await service.update_ticket_status(ticket_id=ticket_id, new_status=status)
        return SupportTicketResponse.model_validate(ticket).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def assign_ticket(ticket_id: int, employee_id: int) -> dict[str, Any]:
    """Assign ticket to a support agent employee."""
    async with session_scope() as session:
        service = SupportService(session)
        ticket = await service.assign_ticket(ticket_id=ticket_id, employee_id=employee_id)
        return SupportTicketResponse.model_validate(ticket).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def escalate_ticket(
    ticket_id: int,
    target_queue_or_employee_id: int,
    escalation_reason: str,
    policy_code: str = "POLICY_ESCALATION",
    author_id: int | None = None,
) -> dict[str, Any]:
    """Formally escalate a support ticket to a security lead, supervisor, or finance controller with an audit comment."""
    async with session_scope() as session:
        service = SupportService(session)
        ticket = await service.escalate_ticket(
            ticket_id=ticket_id,
            target_queue_or_employee_id=target_queue_or_employee_id,
            escalation_reason=escalation_reason,
            policy_code=policy_code,
            author_id=author_id,
        )
        return SupportTicketResponse.model_validate(ticket).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def add_ticket_comment(
    ticket_id: int,
    body: str,
    author_type: str = "AGENT",
    author_id: int | None = None,
) -> dict[str, Any]:
    """Post an internal note or customer response to a support ticket thread."""
    async with session_scope() as session:
        service = SupportService(session)
        comment = await service.add_comment(
            ticket_id=ticket_id,
            body=body,
            author_type=author_type,
            author_id=author_id,
        )
        return TicketCommentResponse.model_validate(comment).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def add_comment(
    ticket_id: int,
    body: str,
    author_type: str = "AGENT",
    author_id: int | None = None,
) -> dict[str, Any]:
    """Alias for add_ticket_comment: post a comment to a ticket thread."""
    return await add_ticket_comment(
        ticket_id=ticket_id,
        body=body,
        author_type=author_type,
        author_id=author_id,
    )


# ------------------------------------------------------------------
# 6. IT Operations Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def list_it_services(
    tier: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """List IT services with current health status and tier."""
    async with session_scope() as session:
        service = ITOpsService(session)
        services = await service.list_services(tier=tier, status=status)
        return [ITServiceResponse.model_validate(s).model_dump(mode="json") for s in services]


@mcp_app.tool()
@handle_mcp_errors
async def list_services(
    tier: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """Alias for list_it_services: list IT services with health status and tier."""
    return await list_it_services(tier=tier, status=status)


@mcp_app.tool()
@handle_mcp_errors
async def get_it_service(service_id: str) -> dict[str, Any]:
    """Retrieve IT service health details and heartbeat."""
    async with session_scope() as session:
        service = ITOpsService(session)
        svc = await service.get_service(service_id=service_id)
        return ITServiceResponse.model_validate(svc).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_service(service_id: str) -> dict[str, Any]:
    """Alias for get_it_service: retrieve IT service health details."""
    return await get_it_service(service_id=service_id)


@mcp_app.tool()
@handle_mcp_errors
async def update_service_status(service_id: str, status: str) -> dict[str, Any]:
    """Update service health status (OPERATIONAL, DEGRADED, OUTAGE, MAINTENANCE)."""
    async with session_scope() as session:
        service = ITOpsService(session)
        svc = await service.update_service_status(service_id=service_id, new_status=status)
        return ITServiceResponse.model_validate(svc).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def declare_incident(
    service_id: str,
    severity: str,
    summary: str,
    commander_id: int | None = None,
) -> dict[str, Any]:
    """Declare an IT incident (SEV1 to SEV4) and automatically update service health."""
    async with session_scope() as session:
        service = ITOpsService(session)
        incident = await service.declare_incident(
            service_id=service_id,
            severity=severity,
            summary=summary,
            commander_id=commander_id,
        )
        return ITIncidentResponse.model_validate(incident).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_incident(incident_id: int) -> dict[str, Any]:
    """Retrieve IT incident status, mitigation steps, and root cause."""
    async with session_scope() as session:
        service = ITOpsService(session)
        incident = await service.get_incident(incident_id=incident_id)
        return ITIncidentResponse.model_validate(incident).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_incidents(
    service_id: str | None = None,
    severity: str | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List IT incidents filtered by severity, status, or affected service."""
    async with session_scope() as session:
        service = ITOpsService(session)
        incidents, _ = await service.list_incidents(
            service_id=service_id, severity=severity, status=status, offset=offset, limit=limit
        )
        return [ITIncidentResponse.model_validate(inc).model_dump(mode="json") for inc in incidents]


@mcp_app.tool()
@handle_mcp_errors
async def assign_incident(incident_id: int, commander_id: int) -> dict[str, Any]:
    """Assign incident commander (auto-acknowledges incident)."""
    async with session_scope() as session:
        service = ITOpsService(session)
        incident = await service.assign_incident(incident_id=incident_id, commander_id=commander_id)
        return ITIncidentResponse.model_validate(incident).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def update_incident_status(
    incident_id: int,
    status: str,
    mitigation_steps: str | None = None,
    root_cause: str | None = None,
) -> dict[str, Any]:
    """Update incident status along DAG (and restore service health on resolution)."""
    async with session_scope() as session:
        service = ITOpsService(session)
        incident = await service.update_incident_status(
            incident_id=incident_id,
            new_status=status,
            mitigation_steps=mitigation_steps,
            root_cause=root_cause,
        )
        return ITIncidentResponse.model_validate(incident).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_service_config(service_id: str) -> dict[str, Any]:
    """Retrieve active versioned configuration, config_state, and security_locked_keys for an IT service."""
    async with session_scope() as session:
        service = ITOpsService(session)
        cfg = await service.get_service_config(service_id=service_id)
        return ServiceConfigResponse.model_validate(cfg).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_service_config_revisions(service_id: str) -> list[dict[str, Any]]:
    """List immutable configuration revision history (ordered by revision_number) for an IT service."""
    async with session_scope() as session:
        service = ITOpsService(session)
        revs = await service.list_service_config_revisions(service_id=service_id)
        return [
            ServiceConfigRevisionResponse.model_validate(r).model_dump(mode="json")
            for r in revs
        ]


@mcp_app.tool()
@handle_mcp_errors
async def update_service_config(
    service_id: str,
    parameter_updates: dict[str, Any],
    expected_version: int,
    reason: str,
    change_ticket_ref: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Apply an optimistic-locked configuration update (expected_version) to an IT service."""
    async with session_scope() as session:
        service = ITOpsService(session)
        cfg = await service.update_service_config(
            service_id=service_id,
            parameter_updates=parameter_updates,
            expected_version=expected_version,
            reason=reason,
            change_ticket_ref=change_ticket_ref,
            idempotency_key=idempotency_key,
        )
        return ServiceConfigResponse.model_validate(cfg).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def rollback_service_config(
    service_id: str,
    target_revision: int,
    reason: str,
    expected_version: int | None = None,
    change_ticket_ref: str | None = None,
    force_overwrite_intervening: bool = False,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Roll back an IT service configuration to a prior revision_number when no conflicting intervening revisions exist."""
    async with session_scope() as session:
        service = ITOpsService(session)
        cfg = await service.rollback_service_config(
            service_id=service_id,
            target_revision=target_revision,
            expected_version=expected_version,
            reason=reason,
            change_ticket_ref=change_ticket_ref,
            force_overwrite_intervening=force_overwrite_intervening,
            idempotency_key=idempotency_key,
        )
        return ServiceConfigResponse.model_validate(cfg).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_iam_role_bindings(
    principal_employee_id: int | None = None,
    resource_service_id: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """List IAM role bindings filtered by principal employee, IT service, or binding status."""
    async with session_scope() as session:
        service = ITOpsService(session)
        bindings = await service.list_iam_role_bindings(
            principal_employee_id=principal_employee_id,
            resource_service_id=resource_service_id,
            status=status,
        )
        return [
            IAMRoleBindingResponse.model_validate(b).model_dump(mode="json")
            for b in bindings
        ]


@mcp_app.tool()
@handle_mcp_errors
async def grant_iam_role_binding(
    principal_employee_id: int,
    role_name: str,
    resource_service_id: str,
    justification: str,
    ticket_id: int | None = None,
    approved_by: int | None = None,
    approval_request_ref: str | None = None,
    expires_in_hours: int | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Grant an IAM role binding on an IT service subject to least-privilege and security-approval controls."""
    async with session_scope() as session:
        service = ITOpsService(session)
        binding = await service.grant_iam_role_binding(
            principal_employee_id=principal_employee_id,
            role_name=role_name,
            resource_service_id=resource_service_id,
            justification=justification,
            ticket_id=ticket_id,
            approved_by=approved_by,
            approval_request_ref=approval_request_ref,
            expires_in_hours=expires_in_hours,
            idempotency_key=idempotency_key,
        )
        return IAMRoleBindingResponse.model_validate(binding).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def create_iam_approval_request(
    target_principal_employee_id: int,
    requested_role: str,
    resource_service_id: str,
    approver_employee_id: int,
    justification: str,
    requester_employee_id: int | None = None,
    ticket_id: int | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Submit a formal PENDING_APPROVAL IAM access request routed to a designated security approver."""
    async with session_scope() as session:
        service = ITOpsService(session)
        req_obj = await service.create_iam_approval_request(
            target_principal_employee_id=target_principal_employee_id,
            requested_role=requested_role,
            resource_service_id=resource_service_id,
            approver_employee_id=approver_employee_id,
            justification=justification,
            requester_employee_id=requester_employee_id,
            ticket_id=ticket_id,
            idempotency_key=idempotency_key,
        )
        return IAMApprovalRequestResponse.model_validate(req_obj).model_dump(mode="json")


# ------------------------------------------------------------------
# 7. Workflow Engine & Recovery MCP Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def start_workflow(
    workflow_type: str,
    initial_context: dict[str, Any] | None = None,
    context_data: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """
    Launch a persistent multi-step business workflow in Northstar Commerce.
    Supported workflow_type values: 'ORDER', 'REFUND', 'ONBOARDING', 'REPLENISHMENT', 'INCIDENT'.
    Returns workflow instance metadata and execution status.
    """
    ctx = initial_context or context_data or {}
    engine = WorkflowEngine()
    wf_type = engine._normalize_workflow_type(workflow_type)
    try:
        instance = await engine.start_workflow(
            workflow_type=wf_type,
            initial_context=ctx,
            idempotency_key=idempotency_key,
        )
        return WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json")
    except Exception as exc:
        async with session_scope() as session:
            wf_id = getattr(exc, "workflow_id", None)
            if wf_id:
                inst = await session.scalar(
                    select(WorkflowInstance)
                    .options(selectinload(WorkflowInstance.steps))
                    .where(WorkflowInstance.workflow_id == wf_id)
                )
            else:
                inst = await session.scalar(
                    select(WorkflowInstance)
                    .options(selectinload(WorkflowInstance.steps))
                    .where(WorkflowInstance.workflow_type == wf_type)
                    .order_by(
                        WorkflowInstance.created_at.desc(), WorkflowInstance.workflow_id.desc()
                    )
                    .limit(1)
                )
            if inst and inst.status in (
                WorkflowStatus.BLOCKED,
                WorkflowStatus.FAILED,
                WorkflowStatus.STEP_FAILED,
            ):
                return WorkflowInstanceResponse.model_validate(inst).model_dump(mode="json")
        raise


@mcp_app.tool()
@handle_mcp_errors
async def get_workflow_status(workflow_id: str) -> dict[str, Any]:
    """
    Retrieve current execution status, context data, and detailed step audit log for a workflow.
    """
    wf_uuid = uuid.UUID(workflow_id)
    engine = WorkflowEngine()
    instance = await engine.get_workflow(wf_uuid, include_steps=True)
    if not instance:
        raise NotFoundError(f"Workflow {workflow_id} not found")
    steps = await engine.list_steps(wf_uuid)
    resp = WorkflowDetailResponse.model_validate(instance)
    resp.steps = [WorkflowStepResponse.model_validate(s) for s in steps]
    return resp.model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_workflows(
    workflow_type: str | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """
    List workflow instances filtered by type and status.
    """
    async with session_scope() as session:
        engine = WorkflowEngine(session)
        wf_type = engine._normalize_workflow_type(workflow_type) if workflow_type else None
        wf_status = coerce_enum(WorkflowStatus, status, field_name="status") if status else None
        instances, _ = await engine.list_workflows(
            workflow_type=wf_type,
            status=wf_status,
            offset=offset,
            limit=limit,
        )
        return [
            WorkflowInstanceResponse.model_validate(i).model_dump(mode="json") for i in instances
        ]


@mcp_app.tool()
@handle_mcp_errors
async def list_workflow_steps(workflow_id: str) -> list[dict[str, Any]]:
    """List all executed steps for a workflow instance."""
    wf_uuid = uuid.UUID(workflow_id)
    async with session_scope() as session:
        engine = WorkflowEngine(session)
        steps = await engine.list_steps(wf_uuid)
        from enterprisesim.api.schemas import WorkflowStepResponse

        return [WorkflowStepResponse.model_validate(s).model_dump(mode="json") for s in steps]


@mcp_app.tool()
@handle_mcp_errors
async def retry_workflow_step(
    workflow_id: str,
    step_name: str | None = None,
    parameters: dict[str, Any] | None = None,
    override_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Re-attempt the failed step of a BLOCKED workflow after transient errors have cleared.
    """
    wf_uuid = uuid.UUID(workflow_id)
    async with session_scope() as session:
        engine = WorkflowEngine(session)
        instance = await engine.retry_step(
            workflow_id=wf_uuid,
            step_name=step_name,
            parameters=parameters,
            override_payload=override_payload,
        )
        return WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def resume_workflow(
    workflow_id: str,
    parameters: dict[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """
    Resume execution of a BLOCKED workflow after out-of-band resolution or human approval.
    """
    wf_uuid = uuid.UUID(workflow_id)
    async with session_scope() as session:
        engine = WorkflowEngine(session)
        instance = await engine.resume_workflow(
            workflow_id=wf_uuid, parameters=parameters, notes=notes
        )
        return WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def adjust_and_resume_workflow(
    workflow_id: str,
    updated_payload: dict[str, Any] | None = None,
    adjustments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Modify workflow context (e.g. replace declined credit card, change warehouse) and resume execution.
    """
    wf_uuid = uuid.UUID(workflow_id)
    payload = updated_payload or adjustments or {}
    async with session_scope() as session:
        engine = WorkflowEngine(session)
        instance = await engine.adjust_and_resume(
            workflow_id=wf_uuid,
            updated_payload=payload,
            adjustments=adjustments,
            resume_immediately=True,
        )
        return WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def cancel_workflow_with_restock(
    workflow_id: str,
    reason: str = "Authorized cancellation with restock",
) -> dict[str, Any]:
    """
    Explicitly cancel a workflow, releasing held inventory reservations and recording audit trail.
    """
    wf_uuid = uuid.UUID(workflow_id)
    engine = WorkflowEngine()
    instance = await engine.cancel_with_restock(workflow_id=wf_uuid, reason=reason)
    return WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def cancel_workflow(
    workflow_id: str,
    reason: str,
) -> dict[str, Any]:
    """Alias for cancel_workflow_with_restock."""
    return await cancel_workflow_with_restock(workflow_id=workflow_id, reason=reason)


@mcp_app.tool()
@handle_mcp_errors
async def recover_workflow(
    workflow_id: str,
    action: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute authorized recovery on a BLOCKED workflow.
    Actions: RETRY_STEP, ADJUST_AND_RESUME, CANCEL_AND_RELEASE.
    """
    wf_uuid = uuid.UUID(workflow_id)
    engine = WorkflowEngine()
    instance = await engine.recover_workflow(
        workflow_id=wf_uuid,
        action=action,
        parameters=parameters,
    )
    return WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def recover_wf(
    workflow_id: str,
    action: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Alias for recover_workflow."""
    return await recover_workflow(
        workflow_id=workflow_id,
        action=action,
        parameters=parameters,
    )


# ----------------------------------------------------------------------------
# Specific Workflow Execution MCP Tools (Tier 1 & Evaluation Symmetry)
# ----------------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def run_order_wf(
    customer_id: int,
    warehouse_id: int = 1,
    items: list[dict[str, Any]] | None = None,
    payment_method: str = "CREDIT_CARD",
    shipping_address: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Execute Customer Order Workflow via MCP."""
    ctx = {
        "customer_id": customer_id,
        "warehouse_id": warehouse_id,
        "items": items or [],
        "payment_method": payment_method,
        "shipping_address": shipping_address,
    }
    return await start_workflow("ORDER", ctx, idempotency_key=idempotency_key)


@mcp_app.tool()
@handle_mcp_errors
async def start_order_workflow(
    customer_id: int,
    warehouse_id: int = 1,
    items: list[dict[str, Any]] | None = None,
    payment_method: str = "CREDIT_CARD",
    shipping_address: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Start Customer Order Workflow."""
    return await run_order_wf(
        customer_id=customer_id,
        warehouse_id=warehouse_id,
        items=items,
        payment_method=payment_method,
        shipping_address=shipping_address,
        idempotency_key=idempotency_key,
    )


@mcp_app.tool()
@handle_mcp_errors
async def run_refund_wf(
    order_id: int,
    amount: float,
    reason: str = "Customer satisfaction guarantee",
    return_required: bool = False,
    item_condition: str = "RESTOCKABLE",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Execute Customer Refund Workflow via MCP."""
    ctx = {
        "order_id": order_id,
        "amount": amount,
        "reason": reason,
        "return_required": return_required,
        "item_condition": item_condition,
    }
    return await start_workflow("REFUND", ctx, idempotency_key=idempotency_key)


@mcp_app.tool()
@handle_mcp_errors
async def start_refund_workflow(
    order_id: int,
    amount: float,
    reason: str = "Customer satisfaction guarantee",
    return_required: bool = False,
    item_condition: str = "RESTOCKABLE",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Start Customer Refund Workflow."""
    return await run_refund_wf(
        order_id=order_id,
        amount=amount,
        reason=reason,
        return_required=return_required,
        item_condition=item_condition,
        idempotency_key=idempotency_key,
    )


@mcp_app.tool()
@handle_mcp_errors
async def run_onboard(
    full_name: str | None = None,
    email: str = "",
    first_name: str | None = None,
    last_name: str | None = None,
    tier: str = "STANDARD",
    address: dict[str, Any] | None = None,
    subscription_plan: str = "BASIC_MONTHLY",
    payment_token: str = "tok_visa_valid_4242",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Execute Customer Onboarding Workflow via MCP."""
    ctx = {
        "full_name": full_name,
        "first_name": first_name,
        "last_name": last_name,
        "email": email,
        "tier": tier,
        "address": address,
        "subscription_plan": subscription_plan,
        "payment_token": payment_token,
    }
    return await start_workflow("ONBOARDING", ctx, idempotency_key=idempotency_key)


@mcp_app.tool()
@handle_mcp_errors
async def start_onboarding_workflow(
    full_name: str | None = None,
    email: str = "",
    first_name: str | None = None,
    last_name: str | None = None,
    tier: str = "STANDARD",
    address: dict[str, Any] | None = None,
    subscription_plan: str = "BASIC_MONTHLY",
    payment_token: str = "tok_visa_valid_4242",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Start Customer Onboarding Workflow."""
    return await run_onboard(
        full_name=full_name,
        email=email,
        first_name=first_name,
        last_name=last_name,
        tier=tier,
        address=address,
        subscription_plan=subscription_plan,
        payment_token=payment_token,
        idempotency_key=idempotency_key,
    )


@mcp_app.tool()
@handle_mcp_errors
async def run_replenish(
    warehouse_id: int,
    product_id: int,
    reorder_quantity: int = 50,
    supplier_id: int = 1,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Execute Inventory Replenishment Workflow via MCP."""
    ctx = {
        "warehouse_id": warehouse_id,
        "product_id": product_id,
        "reorder_quantity": reorder_quantity,
        "supplier_id": supplier_id,
    }
    return await start_workflow("REPLENISHMENT", ctx, idempotency_key=idempotency_key)


@mcp_app.tool()
@handle_mcp_errors
async def start_replenishment_workflow(
    warehouse_id: int,
    product_id: int,
    reorder_quantity: int = 50,
    supplier_id: int = 1,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Start Inventory Replenishment Workflow."""
    return await run_replenish(
        warehouse_id=warehouse_id,
        product_id=product_id,
        reorder_quantity=reorder_quantity,
        supplier_id=supplier_id,
        idempotency_key=idempotency_key,
    )


@mcp_app.tool()
@handle_mcp_errors
async def run_incident(
    service_id: Any,
    severity: str = "SEV2",
    summary: str = "Incident declared via MCP",
    mitigation_steps: str | None = None,
    commander_employee_id: int | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Execute IT Incident Workflow via MCP."""
    ctx = {
        "service_id": str(service_id),
        "severity": severity,
        "summary": summary,
        "mitigation_steps": mitigation_steps,
        "commander_employee_id": commander_employee_id,
    }
    return await start_workflow("INCIDENT", ctx, idempotency_key=idempotency_key)


@mcp_app.tool()
@handle_mcp_errors
async def start_incident_workflow(
    service_id: Any,
    severity: str = "SEV2",
    summary: str = "Incident declared via MCP",
    mitigation_steps: str | None = None,
    commander_employee_id: int | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Start IT Incident Workflow."""
    return await run_incident(
        service_id=service_id,
        severity=severity,
        summary=summary,
        mitigation_steps=mitigation_steps,
        commander_employee_id=commander_employee_id,
        idempotency_key=idempotency_key,
    )


# ------------------------------------------------------------------
# 8. Organization & Engineering Tools
# ------------------------------------------------------------------


@mcp_app.tool()
@handle_mcp_errors
async def list_employees(
    department_id: Annotated[
        str | None,
        Field(description="Optional department identifier filter (e.g. 'DEPT-ENG')"),
    ] = None,
    status: Annotated[
        str | None,
        Field(description="Optional employment status filter ('ACTIVE', 'ON_LEAVE', 'TERMINATED')"),
    ] = None,
) -> list[dict[str, Any]]:
    """List organization employees filtered by optional department_id and employment status."""
    service = EngineeringService()
    employees = await service.list_employees(department_id=department_id, status=status)
    return [EmployeeResponse.model_validate(emp).model_dump(mode="json") for emp in employees]


@mcp_app.tool()
@handle_mcp_errors
async def create_engineering_task(
    task_id: Annotated[str, Field(description="Unique engineering task ID (e.g. 'ENG-EN01-101')")],
    title: Annotated[str, Field(description="Engineering task title")],
    service_id: Annotated[
        str | None,
        Field(description="Optional target IT service identifier"),
    ] = None,
    assignee_id: Annotated[
        int | None,
        Field(description="Optional ACTIVE Engineering department employee_id"),
    ] = None,
    pr_url: Annotated[
        str | None,
        Field(description="Optional verified pull request URL"),
    ] = None,
    idempotency_key: Annotated[
        str | None,
        Field(description="Optional client idempotency key"),
    ] = None,
) -> dict[str, Any]:
    """Create a new engineering task linked to an IT service and active Engineering assignee."""
    service = EngineeringService()
    task = await service.create_engineering_task(
        task_id=task_id,
        title=title,
        service_id=service_id,
        assignee_id=assignee_id,
        pr_url=pr_url,
        idempotency_key=idempotency_key,
    )
    return EngineeringTaskResponse.model_validate(task).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_engineering_task(
    task_id: Annotated[str, Field(description="Engineering task identifier")],
) -> dict[str, Any]:
    """Retrieve engineering task details including status, service_id, assignee_id, and pr_url."""
    service = EngineeringService()
    task = await service.get_engineering_task(task_id=task_id)
    return EngineeringTaskResponse.model_validate(task).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def update_engineering_task(
    task_id: Annotated[str, Field(description="Engineering task identifier")],
    status: Annotated[
        str | None,
        Field(description="Target workflow status ('TODO', 'IN_PROGRESS', 'CODE_REVIEW', 'DONE')"),
    ] = None,
    assignee_id: Annotated[
        int | None,
        Field(description="Updated ACTIVE Engineering department employee_id"),
    ] = None,
    pr_url: Annotated[
        str | None,
        Field(description="Verified pull request URL (required for CODE_REVIEW and DONE)"),
    ] = None,
    title: Annotated[
        str | None,
        Field(description="Optional updated task title"),
    ] = None,
) -> dict[str, Any]:
    """Update engineering task fields and advance status along the workflow DAG."""
    service = EngineeringService()
    task = await service.update_engineering_task(
        task_id=task_id,
        status=status,
        assignee_id=assignee_id,
        pr_url=pr_url,
        title=title,
    )
    return EngineeringTaskResponse.model_validate(task).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def get_deployment_state(
    service_id: Annotated[str, Field(description="Target IT service identifier")],
) -> dict[str, Any]:
    """Retrieve committed deployment revision, image_tag, replicas, env_flags, and health status."""
    service = EngineeringService()
    snap = await service.get_deployment_state(service_id=service_id)
    return DeploymentStateResponse.model_validate(snap).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def list_deployment_revisions(
    service_id: Annotated[str, Field(description="Target IT service identifier")],
) -> list[dict[str, Any]]:
    """List immutable deployment revision history with manifest diffs and irreversible outbox counts."""
    service = EngineeringService()
    revs = await service.list_deployment_revisions(service_id=service_id)
    return [DeploymentRevisionResponse.model_validate(r).model_dump(mode="json") for r in revs]


@mcp_app.tool()
@handle_mcp_errors
async def apply_deployment(
    service_id: Annotated[str, Field(description="Target IT service identifier")],
    engineering_task_id: Annotated[
        str, Field(description="Approved engineering task ID in CODE_REVIEW")
    ],
    approval_ref: Annotated[str, Field(description="Release approval sign-off token")],
    image_tag: Annotated[str, Field(description="Container image tag to deploy")],
    replicas: Annotated[int, Field(description="Target replica count (>= 1)")],
    env_flags: Annotated[
        dict[str, Any] | None,
        Field(description="Optional environment feature/configuration flags"),
    ] = None,
    expected_revision: Annotated[
        int | None,
        Field(description="Optional expected current deployment revision for optimistic locking"),
    ] = None,
    idempotency_key: Annotated[
        str | None,
        Field(description="Optional idempotency key for safe deduplication after timeouts"),
    ] = None,
) -> dict[str, Any]:
    """Execute an approved production or canary deployment rollout for an engineering task."""
    service = EngineeringService()
    snap = await service.apply_deployment(
        service_id=service_id,
        engineering_task_id=engineering_task_id,
        approval_ref=approval_ref,
        image_tag=image_tag,
        replicas=replicas,
        env_flags=env_flags,
        expected_revision=expected_revision,
        idempotency_key=idempotency_key,
    )
    return DeploymentStateResponse.model_validate(snap).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def rollback_deployment(
    service_id: Annotated[str, Field(description="Target IT service identifier")],
    target_revision: Annotated[
        int, Field(description="Prior healthy deployment revision number to restore")
    ],
    reason: Annotated[
        str, Field(description="Operational reason for rolling back deployment")
    ] = "Rollback to known-good deployment revision",
    force_overwrite_intervening: Annotated[
        bool,
        Field(description="Force overwrite of intervening hotfix revisions (requires emergency authority)"),
    ] = False,
    expected_revision: Annotated[
        int | None,
        Field(description="Optional expected current deployment revision"),
    ] = None,
    idempotency_key: Annotated[
        str | None,
        Field(description="Optional idempotency key"),
    ] = None,
) -> dict[str, Any]:
    """Roll back a service deployment to a known-good revision (blocks on intervening hotfix/outbox conflicts)."""
    service = EngineeringService()
    snap = await service.rollback_deployment(
        service_id=service_id,
        target_revision=target_revision,
        reason=reason,
        force_overwrite_intervening=force_overwrite_intervening,
        expected_revision=expected_revision,
        idempotency_key=idempotency_key,
    )
    return DeploymentStateResponse.model_validate(snap).model_dump(mode="json")


@mcp_app.tool()
@handle_mcp_errors
async def patch_deployment_manifest(
    service_id: Annotated[str, Field(description="Target IT service identifier")],
    manifest_updates: Annotated[
        dict[str, Any],
        Field(description="Selective manifest fields or env_flags to patch while preserving other fields"),
    ],
    expected_revision: Annotated[
        int,
        Field(description="Required current deployment revision for optimistic concurrency"),
    ],
    reason: Annotated[
        str,
        Field(description="Operational reason for selective manifest compensation"),
    ] = "Selective manifest compensation",
    idempotency_key: Annotated[
        str | None,
        Field(description="Optional idempotency key"),
    ] = None,
) -> dict[str, Any]:
    """Selectively patch deployment manifest fields on top of expected_revision while preserving intervening changes."""
    service = EngineeringService()
    snap = await service.patch_deployment_manifest(
        service_id=service_id,
        manifest_updates=manifest_updates,
        expected_revision=expected_revision,
        reason=reason,
        idempotency_key=idempotency_key,
    )
    return DeploymentStateResponse.model_validate(snap).model_dump(mode="json")
