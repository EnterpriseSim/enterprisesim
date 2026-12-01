"""
Customer Onboarding Multi-Step Workflow (4 Steps).

DAG Sequence:
1. verify_customer_identity: KYC validation and account uniqueness check.
2. create_customer_record: creates Customer record in KYC_VERIFIED status.
3. configure_billing_profile: attaches billing and shipping addresses to customer account.
4. activate_subscription: provisions subscription in ACTIVE status and transitions customer to ACTIVE.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.business.customers import CustomerService
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    ValidationError,
)
from enterprisesim.core.models import (
    AddressType,
    Customer,
    CustomerStatus,
    CustomerTier,
    SubscriptionStatus,
    WorkflowType,
)
from enterprisesim.workflows.engine import (
    StepDefinition,
    WorkflowDefinition,
    workflow_engine,
)

logger = logging.getLogger("enterprisesim.workflows.onboarding")


async def step_verify_customer_identity(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 1: Perform identity KYC screening and email uniqueness verification."""
    email = context.get("email")
    if not email:
        raise ValidationError("email is required for onboarding")

    # KYC and Sanctions Verification
    address_info = context.get("address") or {}
    country = address_info.get("country", "") if isinstance(address_info, dict) else ""
    token = str(context.get("payment_token") or "")

    if (
        country == "SANCTIONED_COUNTRY"
        or "sanction" in email.lower()
        or "sanction" in token.lower()
        or context.get("simulate_kyc_rejection")
    ):
        raise BusinessRuleViolationError(
            "KYC verification failed: applicant belongs to a sanctioned jurisdiction or blocked entity"
        )

    # Check email duplicate
    existing = await session.scalar(select(Customer).where(Customer.email == email.strip().lower()))
    if existing:
        raise ConflictError(f"Customer with email '{email}' already exists")

    full_name = context.get("full_name") or ""
    parts = full_name.strip().split(" ", 1) if full_name else []
    first_name = context.get("first_name") or (parts[0] if parts else "Customer")
    last_name = context.get("last_name") or (parts[1] if len(parts) > 1 else "User")

    return {
        "first_name": first_name,
        "last_name": last_name,
        "email": email.strip().lower(),
        "kyc_passed": True,
    }


async def step_create_customer_record(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 2: Persist Customer profile in KYC_VERIFIED status."""
    first_name = context.get("first_name", "Customer")
    last_name = context.get("last_name", "User")
    email = context.get("email")
    tier_str = context.get("tier", "STANDARD")

    try:
        tier = CustomerTier(tier_str)
    except ValueError:
        tier = CustomerTier.STANDARD

    cust_svc = CustomerService(session)
    customer = await cust_svc.create_customer(
        first_name=first_name,
        last_name=last_name,
        email=email,
        phone=context.get("phone", "+1-555-0100"),
        tier=tier,
        status=CustomerStatus.KYC_VERIFIED,
        session=session,
    )

    return {
        "customer_id": customer.customer_id,
        "customer_email": customer.email,
        "external_ref": customer.external_ref,
        "customer_status": customer.status.value,
    }


async def step_configure_billing_profile(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 3: Attach billing and shipping addresses to the customer account."""
    customer_id = context.get("customer_id")
    address_input = context.get("address") or {}

    street = "100 Main St"
    city = "Austin"
    state = "TX"
    postal_code = "78701"
    country = "USA"

    if isinstance(address_input, dict):
        street = address_input.get("street") or address_input.get("street1") or street
        city = address_input.get("city") or city
        state = address_input.get("state") or state
        postal_code = address_input.get("postal_code") or postal_code
        country = address_input.get("country") or country

    cust_svc = CustomerService(session)
    billing_addr = await cust_svc.add_customer_address(
        customer_id=customer_id,
        street1=street,
        city=city,
        state=state,
        postal_code=postal_code,
        country=country,
        type=AddressType.BILLING,
        session=session,
    )

    shipping_addr = await cust_svc.add_customer_address(
        customer_id=customer_id,
        street1=street,
        city=city,
        state=state,
        postal_code=postal_code,
        country=country,
        type=AddressType.SHIPPING,
        session=session,
    )

    return {
        "billing_address_id": billing_addr.address_id,
        "shipping_address_id": shipping_addr.address_id,
        "billing_configured": True,
    }


async def step_activate_subscription(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 4: Provision subscription and advance customer status to ACTIVE."""
    customer_id = context.get("customer_id")
    plan_name = context.get("subscription_plan", "BASIC_MONTHLY")
    billing_interval = context.get("billing_interval", "MONTHLY")

    cust_svc = CustomerService(session)
    sub = await cust_svc.create_subscription(
        customer_id=customer_id,
        plan_name=plan_name,
        billing_interval=billing_interval,
        unit_price=Decimal("29.99"),
        session=session,
    )

    # Activate subscription
    await cust_svc.update_subscription_status(
        sub.subscription_id, SubscriptionStatus.ACTIVE, session=session
    )

    # Transition customer to ACTIVE
    customer = await cust_svc.update_customer_status(
        customer_id, CustomerStatus.ACTIVE, session=session
    )

    return {
        "subscription_id": sub.subscription_id,
        "subscription_status": "ACTIVE",
        "customer_status": customer.status.value,
        "workflow_status": "COMPLETED",
    }


onboarding_workflow_def = WorkflowDefinition(
    workflow_type=WorkflowType.ONBOARDING,
    description="Customer Onboarding Workflow (4 Steps: verify_customer_identity -> create_customer_record -> configure_billing_profile -> activate_subscription)",
    steps=[
        StepDefinition(
            name="verify_customer_identity",
            handler=step_verify_customer_identity,
            aliases=["VERIFY_IDENTITY", "KYC_VERIFICATION", "INIT"],
            description="Verify identity, check duplicate email and KYC screening",
        ),
        StepDefinition(
            name="create_customer_record",
            handler=step_create_customer_record,
            aliases=["CREATE_CUSTOMER", "CREATE_RECORD"],
            description="Persist customer profile in KYC_VERIFIED status",
        ),
        StepDefinition(
            name="configure_billing_profile",
            handler=step_configure_billing_profile,
            aliases=["CONFIGURE_BILLING", "ADD_ADDRESS"],
            description="Attach billing and shipping addresses to customer profile",
        ),
        StepDefinition(
            name="activate_subscription",
            handler=step_activate_subscription,
            aliases=["ACTIVATE_SUBSCRIPTION", "ACTIVATE_CUSTOMER"],
            description="Provision active subscription and transition customer to ACTIVE status",
        ),
    ],
)

workflow_engine.register_workflow(onboarding_workflow_def)


def get_onboarding_workflow_definition() -> WorkflowDefinition:
    return onboarding_workflow_def
