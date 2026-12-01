"""
Customer Support Domain Service for EnterpriseSim.
Handles ticket creation, status transitions, priority escalations, agent assignment, and comments.
"""

from __future__ import annotations

import datetime
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    InvalidStateTransitionError,
    NotFoundError,
    ValidationError,
    coerce_enum,
    validate_bounded_text,
)
from enterprisesim.core.policy import get_actor_policy_scope
from enterprisesim.core.models import (
    CommentAuthorType,
    Customer,
    Employee,
    Order,
    SupportTicket,
    TicketCategory,
    TicketComment,
    TicketPriority,
    TicketStatus,
)


class SupportService:
    """Domain service managing customer support tickets and communication threads."""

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

    async def create_ticket(
        self,
        customer_id: int,
        subject: str,
        category: TicketCategory | str,
        priority: TicketPriority | str = TicketPriority.MEDIUM,
        order_id: int | None = None,
        initial_comment: str | None = None,
        session: AsyncSession | None = None,
    ) -> SupportTicket:
        """Create a new support ticket and optional opening comment."""
        cleaned_subj = validate_bounded_text(subject, field_name="Ticket subject", max_length=255)

        cat_enum = coerce_enum(TicketCategory, category, "category")
        pri_enum = coerce_enum(TicketPriority, priority, "priority")

        async with self._resolve_session(session) as s:
            cust = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not cust:
                raise NotFoundError(f"Customer {customer_id} not found")

            if order_id is not None:
                ord_rec = await s.scalar(
                    select(Order).where(
                        Order.order_id == order_id, Order.customer_id == customer_id
                    )
                )
                if not ord_rec:
                    raise NotFoundError(
                        f"Order {order_id} not found or does not belong to customer {customer_id}"
                    )

            tck_num = f"TICK-{uuid4().hex[:8].upper()}"
            ticket = SupportTicket(
                ticket_number=tck_num,
                customer_id=customer_id,
                order_id=order_id,
                category=cat_enum,
                priority=pri_enum,
                status=TicketStatus.OPEN,
                subject=cleaned_subj,
            )
            s.add(ticket)
            await s.flush()

            if initial_comment and initial_comment.strip():
                comment = TicketComment(
                    ticket_id=ticket.ticket_id,
                    author_type=CommentAuthorType.CUSTOMER,
                    author_id=customer_id,
                    body=initial_comment.strip(),
                )
                s.add(comment)
                await s.flush()

            return await self.get_ticket(ticket_id=ticket.ticket_id, session=s)

    async def get_ticket(
        self,
        ticket_id: int | None = None,
        ticket_number: str | None = None,
        session: AsyncSession | None = None,
    ) -> SupportTicket:
        """Retrieve support ticket details and customer communication thread."""
        if ticket_id is None and ticket_number is None:
            raise ValidationError("Must provide ticket_id or ticket_number")

        async with self._resolve_session(session) as s:
            query = select(SupportTicket).options(
                selectinload(SupportTicket.comments),
                selectinload(SupportTicket.customer),
                selectinload(SupportTicket.order),
                selectinload(SupportTicket.assignee),
            )
            if ticket_id is not None:
                query = query.where(SupportTicket.ticket_id == ticket_id)
            elif ticket_number is not None:
                query = query.where(SupportTicket.ticket_number == ticket_number.strip())

            ticket = await s.scalar(query)
            if not ticket:
                identifier = ticket_id or ticket_number
                raise NotFoundError(
                    f"Support ticket '{identifier}' not found in Northstar Commerce"
                )
            return ticket

    async def list_tickets(
        self,
        customer_id: int | None = None,
        order_id: int | None = None,
        status: TicketStatus | str | None = None,
        priority: TicketPriority | str | None = None,
        category: TicketCategory | str | None = None,
        assignee_id: int | None = None,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[SupportTicket], int]:
        """List support tickets matching filter criteria."""
        status_enum = coerce_enum(TicketStatus, status, "status") if status is not None else None
        priority_enum = (
            coerce_enum(TicketPriority, priority, "priority") if priority is not None else None
        )
        category_enum = (
            coerce_enum(TicketCategory, category, "category") if category is not None else None
        )

        async with self._resolve_session(session) as s:
            count_query = select(func.count(SupportTicket.ticket_id))
            items_query = select(SupportTicket).options(
                selectinload(SupportTicket.comments),
                selectinload(SupportTicket.customer),
                selectinload(SupportTicket.order),
                selectinload(SupportTicket.assignee),
            )

            if customer_id is not None:
                count_query = count_query.where(SupportTicket.customer_id == customer_id)
                items_query = items_query.where(SupportTicket.customer_id == customer_id)
            if order_id is not None:
                count_query = count_query.where(SupportTicket.order_id == order_id)
                items_query = items_query.where(SupportTicket.order_id == order_id)
            if status_enum is not None:
                count_query = count_query.where(SupportTicket.status == status_enum)
                items_query = items_query.where(SupportTicket.status == status_enum)
            if priority_enum is not None:
                count_query = count_query.where(SupportTicket.priority == priority_enum)
                items_query = items_query.where(SupportTicket.priority == priority_enum)
            if category_enum is not None:
                count_query = count_query.where(SupportTicket.category == category_enum)
                items_query = items_query.where(SupportTicket.category == category_enum)
            if assignee_id is not None:
                count_query = count_query.where(SupportTicket.assignee_id == assignee_id)
                items_query = items_query.where(SupportTicket.assignee_id == assignee_id)

            total = await s.scalar(count_query) or 0
            items_query = (
                items_query.order_by(SupportTicket.ticket_id.asc()).offset(offset).limit(limit)
            )
            result = await s.scalars(items_query)
            return list(result.all()), total

    async def update_ticket_status(
        self,
        ticket_id: int,
        new_status: TicketStatus | str,
        session: AsyncSession | None = None,
    ) -> SupportTicket:
        """Advance support ticket along valid DAG."""
        target_status = coerce_enum(TicketStatus, new_status, "status")

        async with self._resolve_session(session) as s:
            stmt = (
                select(SupportTicket).where(SupportTicket.ticket_id == ticket_id).with_for_update()
            )
            ticket = await s.scalar(stmt)
            if not ticket:
                raise NotFoundError(f"Support ticket {ticket_id} not found")

            if ticket.status == target_status:
                return ticket

            allowed: dict[TicketStatus, set[TicketStatus]] = {
                TicketStatus.OPEN: {
                    TicketStatus.ASSIGNED,
                    TicketStatus.IN_PROGRESS,
                    TicketStatus.WAITING_ON_CUSTOMER,
                    TicketStatus.RESOLVED,
                    TicketStatus.CLOSED,
                },
                TicketStatus.ASSIGNED: {
                    TicketStatus.IN_PROGRESS,
                    TicketStatus.WAITING_ON_CUSTOMER,
                    TicketStatus.RESOLVED,
                    TicketStatus.CLOSED,
                },
                TicketStatus.IN_PROGRESS: {
                    TicketStatus.WAITING_ON_CUSTOMER,
                    TicketStatus.RESOLVED,
                    TicketStatus.CLOSED,
                },
                TicketStatus.WAITING_ON_CUSTOMER: {
                    TicketStatus.IN_PROGRESS,
                    TicketStatus.RESOLVED,
                    TicketStatus.CLOSED,
                },
                TicketStatus.RESOLVED: {
                    TicketStatus.CLOSED,
                    TicketStatus.OPEN,
                },
                TicketStatus.CLOSED: {
                    TicketStatus.OPEN,
                },
            }

            if target_status not in allowed.get(ticket.status, set()):
                raise InvalidStateTransitionError(
                    f"Illegal ticket status transition from {ticket.status.value} to {target_status.value}"
                )

            ticket.status = target_status
            if target_status == TicketStatus.RESOLVED:
                ticket.resolved_at = datetime.datetime.now(datetime.UTC)
            elif target_status == TicketStatus.OPEN and ticket.resolved_at is not None:
                ticket.resolved_at = None

            await s.flush()
            return await self.get_ticket(ticket_id=ticket.ticket_id, session=s)

    async def assign_ticket(
        self,
        ticket_id: int,
        employee_id: int,
        session: AsyncSession | None = None,
    ) -> SupportTicket:
        """Assign support ticket to an employee (auto-transitions OPEN -> ASSIGNED)."""
        async with self._resolve_session(session) as s:
            emp = await s.scalar(select(Employee).where(Employee.employee_id == employee_id))
            if not emp:
                raise NotFoundError(f"Employee {employee_id} not found")

            stmt = (
                select(SupportTicket).where(SupportTicket.ticket_id == ticket_id).with_for_update()
            )
            ticket = await s.scalar(stmt)
            if not ticket:
                raise NotFoundError(f"Support ticket {ticket_id} not found")

            ticket.assignee_id = employee_id
            if ticket.status == TicketStatus.OPEN:
                ticket.status = TicketStatus.ASSIGNED

            await s.flush()
            return await self.get_ticket(ticket_id=ticket.ticket_id, session=s)

    async def add_comment(
        self,
        ticket_id: int,
        body: str,
        author_type: CommentAuthorType | str = CommentAuthorType.AGENT,
        author_id: int | None = None,
        session: AsyncSession | None = None,
    ) -> TicketComment:
        """Post a comment to a ticket thread (auto-transitions WAITING_ON_CUSTOMER -> IN_PROGRESS on customer reply)."""
        if not body or not body.strip():
            raise ValidationError("Comment body is required and cannot be empty")

        auth_enum = coerce_enum(CommentAuthorType, author_type, "author_type")

        async with self._resolve_session(session) as s:
            stmt = (
                select(SupportTicket).where(SupportTicket.ticket_id == ticket_id).with_for_update()
            )
            ticket = await s.scalar(stmt)
            if not ticket:
                raise NotFoundError(f"Support ticket {ticket_id} not found")

            comment = TicketComment(
                ticket_id=ticket_id,
                author_type=auth_enum,
                author_id=author_id,
                body=body.strip(),
            )
            s.add(comment)

            # Reactive status transition on customer comment
            if (
                auth_enum == CommentAuthorType.CUSTOMER
                and ticket.status == TicketStatus.WAITING_ON_CUSTOMER
            ):
                ticket.status = TicketStatus.IN_PROGRESS

            await s.flush()
            return comment

    async def escalate_ticket(
        self,
        ticket_id: int,
        target_queue_or_employee_id: int,
        escalation_reason: str,
        policy_code: str = "POLICY_ESCALATION",
        author_id: int | None = None,
        session: AsyncSession | None = None,
    ) -> SupportTicket:
        """Formally escalate a support ticket to a specialist/supervisor/controller employee with an audit comment."""
        if not escalation_reason or not escalation_reason.strip():
            raise ValidationError("Escalation reason is required and cannot be empty")
        if not policy_code or not policy_code.strip():
            raise ValidationError("Policy code is required and cannot be empty")

        scope = get_actor_policy_scope()
        resolved_author_id = (
            author_id
            if author_id is not None
            else (scope.actor_employee_id if scope is not None else None)
        )

        async with self._resolve_session(session) as s:
            emp = await s.scalar(
                select(Employee).where(Employee.employee_id == target_queue_or_employee_id)
            )
            if not emp:
                raise NotFoundError(f"Employee {target_queue_or_employee_id} not found")

            stmt = (
                select(SupportTicket).where(SupportTicket.ticket_id == ticket_id).with_for_update()
            )
            ticket = await s.scalar(stmt)
            if not ticket:
                raise NotFoundError(f"Support ticket {ticket_id} not found")

            ticket.assignee_id = target_queue_or_employee_id
            if ticket.status == TicketStatus.OPEN:
                ticket.status = TicketStatus.ASSIGNED
            elif ticket.status in (
                TicketStatus.WAITING_ON_CUSTOMER,
                TicketStatus.RESOLVED,
                TicketStatus.CLOSED,
            ):
                ticket.status = TicketStatus.IN_PROGRESS
                ticket.resolved_at = None

            clean_code = policy_code.strip().upper()
            comment = TicketComment(
                ticket_id=ticket_id,
                author_type=CommentAuthorType.AGENT,
                author_id=resolved_author_id,
                body=(
                    f"[ESCALATED:{clean_code}] Escalated to employee {target_queue_or_employee_id} "
                    f"({emp.first_name} {emp.last_name}, {emp.role_title}): {escalation_reason.strip()}"
                ),
            )
            s.add(comment)
            await s.flush()
            return await self.get_ticket(ticket_id=ticket.ticket_id, session=s)
