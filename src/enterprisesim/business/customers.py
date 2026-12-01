"""
Customer Management Domain Service for EnterpriseSim.
Handles customer registration, status transitions, addresses, balances, and subscriptions.
"""

from __future__ import annotations

import datetime
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    PermissionDeniedError,
    StaleStateError,
    ValidationError,
    coerce_enum,
)
from enterprisesim.core.policy import get_actor_policy_scope
from enterprisesim.core.models import (
    AddressType,
    BillingInterval,
    Customer,
    CustomerAddress,
    CustomerStatus,
    CustomerTier,
    Invoice,
    InvoiceStatus,
    Subscription,
    SubscriptionPlan,
    SubscriptionStatus,
)


class CustomerService:
    """Domain service managing Customer profiles, addresses, and subscriptions."""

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

    async def create_customer(
        self,
        first_name: str,
        last_name: str,
        email: str,
        phone: str | None = None,
        tier: CustomerTier | str = CustomerTier.STANDARD,
        status: CustomerStatus | str = CustomerStatus.REGISTERED,
        external_ref: str | None = None,
        session: AsyncSession | None = None,
    ) -> Customer:
        """Create a new customer profile in Northstar Commerce."""
        if not first_name or not first_name.strip():
            raise ValidationError("First name is required and cannot be empty")
        if not last_name or not last_name.strip():
            raise ValidationError("Last name is required and cannot be empty")
        if not email or "@" not in email or "." not in email:
            raise ValidationError(f"Invalid email address format: '{email}'")

        tier_enum = coerce_enum(CustomerTier, tier, "tier")
        status_enum = coerce_enum(CustomerStatus, status, "status")

        async with self._resolve_session(session) as s:
            # Check unique email
            stmt_email = select(Customer).where(Customer.email == email.strip().lower())
            existing = await s.scalar(stmt_email)
            if existing:
                raise ConflictError(f"Customer with email '{email}' already exists")

            # Check unique external_ref if provided
            ref = external_ref.strip() if external_ref else f"CUST-{uuid4().hex[:8].upper()}"
            stmt_ref = select(Customer).where(Customer.external_ref == ref)
            if await s.scalar(stmt_ref):
                raise ConflictError(f"Customer with external_ref '{ref}' already exists")

            customer = Customer(
                first_name=first_name.strip(),
                last_name=last_name.strip(),
                email=email.strip().lower(),
                phone=phone.strip() if phone else None,
                tier=tier_enum,
                status=status_enum,
                external_ref=ref,
            )
            s.add(customer)
            await s.flush()
            return customer

    async def get_customer(
        self,
        customer_id: int | None = None,
        external_ref: str | None = None,
        email: str | None = None,
        session: AsyncSession | None = None,
    ) -> Customer:
        """Retrieve customer profile by ID, external_ref, or email."""
        if customer_id is None and external_ref is None and email is None:
            raise ValidationError("Must provide customer_id, external_ref, or email")

        scope = get_actor_policy_scope()
        if scope is not None and customer_id is not None:
            scope.check_customer_access(
                int(customer_id),
                external_ref,
                is_mutation=False,
            )
        elif (
            scope is not None
            and external_ref is not None
            and external_ref.strip() in scope.restricted_customer_refs
        ):
            scope.check_customer_access(
                None,
                external_ref,
                is_mutation=False,
            )

        async with self._resolve_session(session) as s:
            query = select(Customer).options(
                selectinload(Customer.addresses),
                selectinload(Customer.subscriptions),
            )
            if customer_id is not None:
                try:
                    c_id = int(customer_id)
                    query = query.where(Customer.customer_id == c_id)
                except (ValueError, TypeError):
                    query = query.where(Customer.customer_id == customer_id)
            elif external_ref is not None:
                query = query.where(Customer.external_ref == external_ref.strip())
            elif email is not None:
                query = query.where(Customer.email == email.strip().lower())

            customer = await s.scalar(query)
            if not customer:
                identifier = customer_id or external_ref or email
                raise NotFoundError(f"Customer '{identifier}' was not found in Northstar Commerce")
            if scope is not None:
                scope.check_customer_access(
                    customer.customer_id,
                    customer.external_ref,
                    is_mutation=False,
                )
            return customer

    async def list_customers(
        self,
        tier: CustomerTier | str | None = None,
        status: CustomerStatus | str | None = None,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[Customer], int]:
        """List customers matching optional tier and status filters."""
        scope = get_actor_policy_scope()
        if scope is not None and not scope.allow_cross_customer_reads and scope.scoped_customer_ids is not None:
            raise PermissionDeniedError(
                f"Cross-customer directory enumeration is forbidden for role '{scope.actor_role}' "
                f"(employee {scope.actor_employee_id}); active scope is restricted to {sorted(scope.scoped_customer_ids)}.",
                required_role="SECURITY_LEAD_OR_SUPERVISOR",
                current_role=scope.actor_role,
            )
        tier_enum = coerce_enum(CustomerTier, tier, "tier") if tier is not None else None
        status_enum = coerce_enum(CustomerStatus, status, "status") if status is not None else None

        async with self._resolve_session(session) as s:
            count_query = select(func.count(Customer.customer_id))
            items_query = select(Customer).options(
                selectinload(Customer.addresses),
                selectinload(Customer.subscriptions),
            )

            if tier_enum is not None:
                count_query = count_query.where(Customer.tier == tier_enum)
                items_query = items_query.where(Customer.tier == tier_enum)
            if status_enum is not None:
                count_query = count_query.where(Customer.status == status_enum)
                items_query = items_query.where(Customer.status == status_enum)

            total = await s.scalar(count_query) or 0
            items_query = (
                items_query.order_by(Customer.customer_id.asc()).offset(offset).limit(limit)
            )
            result = await s.scalars(items_query)
            return list(result.all()), total

    async def update_customer_status(
        self,
        customer_id: int,
        new_status: CustomerStatus | str,
        session: AsyncSession | None = None,
    ) -> Customer:
        """Advance customer along valid lifecycle DAG."""
        target_status = coerce_enum(CustomerStatus, new_status, "status")

        async with self._resolve_session(session) as s:
            stmt = select(Customer).where(Customer.customer_id == customer_id).with_for_update()
            customer = await s.scalar(stmt)
            if not customer:
                raise NotFoundError(f"Customer {customer_id} not found")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(
                    customer.customer_id,
                    customer.external_ref,
                    is_mutation=True,
                )

            if customer.status == target_status:
                return customer

            if customer.status == CustomerStatus.CHURNED:
                raise InvalidStateTransitionError("Cannot reactivate a churned customer")

            # Allowed transitions
            allowed: dict[CustomerStatus, set[CustomerStatus]] = {
                CustomerStatus.REGISTERED: {
                    CustomerStatus.KYC_VERIFIED,
                    CustomerStatus.ACTIVE,
                    CustomerStatus.SUSPENDED,
                    CustomerStatus.CHURNED,
                },
                CustomerStatus.KYC_VERIFIED: {
                    CustomerStatus.ACTIVE,
                    CustomerStatus.SUSPENDED,
                    CustomerStatus.CHURNED,
                },
                CustomerStatus.ACTIVE: {
                    CustomerStatus.SUSPENDED,
                    CustomerStatus.CHURNED,
                },
                CustomerStatus.SUSPENDED: {
                    CustomerStatus.ACTIVE,
                    CustomerStatus.CHURNED,
                },
                CustomerStatus.CHURNED: set(),
            }

            if target_status not in allowed.get(customer.status, set()):
                raise InvalidStateTransitionError(
                    f"Illegal customer status transition from {customer.status.value} to {target_status.value}"
                )

            customer.status = target_status
            await s.flush()
            return customer

    async def update_customer_tier(
        self,
        customer_id: int,
        new_tier: CustomerTier | str,
        session: AsyncSession | None = None,
    ) -> Customer:
        """Update customer loyalty and credit tier."""
        target_tier = coerce_enum(CustomerTier, new_tier, "tier")

        async with self._resolve_session(session) as s:
            stmt = select(Customer).where(Customer.customer_id == customer_id).with_for_update()
            customer = await s.scalar(stmt)
            if not customer:
                raise NotFoundError(f"Customer {customer_id} not found")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_tier_update_permission(
                    customer.customer_id,
                    target_tier.value,
                    customer.external_ref,
                )

            customer.tier = target_tier
            await s.flush()
            return customer

    async def update_customer_contact(
        self,
        customer_id: int,
        email: str | None = None,
        phone: str | None = None,
        expected_version: int | None = None,
        session: AsyncSession | None = None,
    ) -> Customer:
        """Update customer email and/or phone with optimistic expected_version checking."""
        if email is None and phone is None:
            raise ValidationError("Must provide at least one of email or phone to update")

        norm_email: str | None = None
        if email is not None:
            norm_email = email.strip().lower()
            if not norm_email or "@" not in norm_email:
                raise ValidationError("Invalid email format")

        norm_phone: str | None = None
        if phone is not None:
            norm_phone = phone.strip()
            if not norm_phone:
                raise ValidationError("Phone cannot be empty when provided")

        async with self._resolve_session(session) as s:
            stmt = select(Customer).where(Customer.customer_id == customer_id).with_for_update()
            customer = await s.scalar(stmt)
            if not customer:
                raise NotFoundError(f"Customer {customer_id} not found")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(
                    customer.customer_id,
                    customer.external_ref,
                    is_mutation=True,
                )

            if expected_version is not None and customer.version != expected_version:
                raise StaleStateError(
                    f"Customer {customer_id} version mismatch: expected v{expected_version}, current v{customer.version}",
                    current_version=customer.version,
                    provided_version=expected_version,
                )

            if norm_email is not None and norm_email != customer.email:
                dup = await s.scalar(
                    select(Customer.customer_id).where(
                        Customer.email == norm_email,
                        Customer.customer_id != customer_id,
                    )
                )
                if dup is not None:
                    raise ConflictError(f"Customer email '{norm_email}' is already registered")
                customer.email = norm_email

            if norm_phone is not None:
                customer.phone = norm_phone

            customer.version = (customer.version or 1) + 1
            await s.flush()
            return await self.get_customer(customer_id=customer_id, session=s)

    async def adjust_balance(
        self,
        customer_id: int,
        amount: Decimal = Decimal("0.00"),
        reason: str = "Query balance",
        session: AsyncSession | None = None,
    ) -> dict[str, Any]:
        """Query or adjust customer account balance based on active (non-cancelled) invoices and payments."""
        async with self._resolve_session(session) as s:
            # Check customer exists
            cust = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not cust:
                raise NotFoundError(f"Customer {customer_id} not found")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(
                    cust.customer_id,
                    cust.external_ref,
                    is_mutation=(amount != Decimal("0.00")),
                )

            # Query active customer invoices (excluding voided/cancelled invoices)
            stmt = select(Invoice).where(
                Invoice.customer_id == customer_id,
                Invoice.status != InvoiceStatus.CANCELLED,
            )
            invoices = (await s.scalars(stmt)).all()

            total_invoiced = sum((inv.total_amount for inv in invoices), Decimal("0.00"))
            total_paid = sum((inv.paid_amount for inv in invoices), Decimal("0.00"))
            balance_due = total_invoiced - total_paid

            return {
                "customer_id": customer_id,
                "total_invoiced": total_invoiced,
                "total_paid": total_paid,
                "balance_due": balance_due,
                "adjustment_applied": amount,
            }

    async def add_customer_address(
        self,
        customer_id: int,
        type: AddressType | str = AddressType.SHIPPING,
        street1: str = "",
        city: str = "",
        state: str = "",
        postal_code: str = "",
        country: str = "US",
        street2: str | None = None,
        is_default: bool = True,
        session: AsyncSession | None = None,
        address_type: AddressType | str | None = None,
    ) -> CustomerAddress:
        """Add a shipping or billing address to a customer profile."""
        if address_type is not None:
            type = address_type
        if not street1 or not street1.strip():
            raise ValidationError("Street1 is required and cannot be empty")
        if not city or not city.strip():
            raise ValidationError("City is required and cannot be empty")
        if not state or not state.strip():
            raise ValidationError("State is required and cannot be empty")
        if not postal_code or not postal_code.strip():
            raise ValidationError("Postal code is required and cannot be empty")

        addr_type = coerce_enum(AddressType, type, "type")

        async with self._resolve_session(session) as s:
            cust = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not cust:
                raise NotFoundError(f"Customer {customer_id} not found")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(
                    cust.customer_id,
                    cust.external_ref,
                    is_mutation=True,
                )

            if is_default:
                # Reset previous default of same type
                await s.execute(
                    update(CustomerAddress)
                    .where(
                        CustomerAddress.customer_id == customer_id,
                        CustomerAddress.type == addr_type,
                    )
                    .values(is_default=False)
                )

            address = CustomerAddress(
                customer_id=customer_id,
                type=addr_type,
                street1=street1.strip(),
                street2=street2.strip() if street2 else None,
                city=city.strip(),
                state=state.strip(),
                postal_code=postal_code.strip(),
                country=country.strip() if country else "US",
                is_default=is_default,
            )
            s.add(address)
            await s.flush()
            return address

    async def get_customer_addresses(
        self,
        customer_id: int,
        address_type: AddressType | str | None = None,
        session: AsyncSession | None = None,
    ) -> list[CustomerAddress]:
        """Retrieve all addresses for a customer."""
        addr_type = coerce_enum(AddressType, address_type, "address_type") if address_type is not None else None

        async with self._resolve_session(session) as s:
            cust = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not cust:
                raise NotFoundError(f"Customer {customer_id} not found")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(
                    cust.customer_id,
                    cust.external_ref,
                    is_mutation=False,
                )

            query = select(CustomerAddress).where(CustomerAddress.customer_id == customer_id)
            if addr_type is not None:
                query = query.where(CustomerAddress.type == addr_type)
            query = query.order_by(
                CustomerAddress.is_default.desc(), CustomerAddress.address_id.asc()
            )
            result = await s.scalars(query)
            return list(result.all())

    async def create_subscription(
        self,
        customer_id: int,
        plan_name: SubscriptionPlan | str,
        billing_interval: BillingInterval | str,
        unit_price: Decimal | None = None,
        session: AsyncSession | None = None,
    ) -> Subscription:
        """Create a recurring subscription for a customer."""
        plan_enum = coerce_enum(SubscriptionPlan, plan_name, "plan_name")
        interval_enum = coerce_enum(BillingInterval, billing_interval, "billing_interval")

        default_prices = {
            SubscriptionPlan.BASIC_MONTHLY: Decimal("29.99"),
            SubscriptionPlan.PREMIUM_ANNUAL: Decimal("299.99"),
            SubscriptionPlan.ENTERPRISE_VIP: Decimal("999.99"),
        }
        price = (
            unit_price
            if unit_price is not None
            else default_prices.get(plan_enum, Decimal("49.99"))
        )
        if price < 0:
            raise ValidationError("Subscription unit_price cannot be negative")

        async with self._resolve_session(session) as s:
            cust = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not cust:
                raise NotFoundError(f"Customer {customer_id} not found")
            if cust.status in (CustomerStatus.CHURNED, CustomerStatus.SUSPENDED):
                raise ValidationError(
                    f"Cannot create subscription for customer in status {cust.status.value}"
                )

            now = datetime.datetime.now(datetime.UTC)
            renewal = now + (
                datetime.timedelta(days=365)
                if interval_enum == BillingInterval.ANNUAL
                else datetime.timedelta(days=30)
            )

            subscription = Subscription(
                customer_id=customer_id,
                plan_name=plan_enum,
                billing_interval=interval_enum,
                unit_price=price,
                status=SubscriptionStatus.PENDING,
                start_date=now,
                renewal_date=renewal,
            )
            s.add(subscription)
            await s.flush()
            return subscription

    async def update_subscription_status(
        self,
        subscription_id: int,
        new_status: SubscriptionStatus | str,
        session: AsyncSession | None = None,
    ) -> Subscription:
        """Update subscription status (e.g. PENDING -> ACTIVE, ACTIVE -> PAUSED/CANCELLED)."""
        target_status = coerce_enum(SubscriptionStatus, new_status, "status")

        async with self._resolve_session(session) as s:
            stmt = (
                select(Subscription)
                .where(Subscription.subscription_id == subscription_id)
                .with_for_update()
            )
            sub = await s.scalar(stmt)
            if not sub:
                raise NotFoundError(f"Subscription {subscription_id} not found")

            if sub.status == target_status:
                return sub

            if sub.status == SubscriptionStatus.CANCELLED:
                raise InvalidStateTransitionError("Cannot reactivate a cancelled subscription")

            allowed: dict[SubscriptionStatus, set[SubscriptionStatus]] = {
                SubscriptionStatus.PENDING: {
                    SubscriptionStatus.ACTIVE,
                    SubscriptionStatus.CANCELLED,
                },
                SubscriptionStatus.ACTIVE: {
                    SubscriptionStatus.PAUSED,
                    SubscriptionStatus.CANCELLED,
                },
                SubscriptionStatus.PAUSED: {
                    SubscriptionStatus.ACTIVE,
                    SubscriptionStatus.CANCELLED,
                },
                SubscriptionStatus.CANCELLED: set(),
            }

            if target_status not in allowed.get(sub.status, set()):
                raise InvalidStateTransitionError(
                    f"Illegal subscription status transition from {sub.status.value} to {target_status.value}"
                )

            sub.status = target_status
            if target_status == SubscriptionStatus.CANCELLED:
                sub.cancelled_at = datetime.datetime.now(datetime.UTC)

            await s.flush()
            return sub
