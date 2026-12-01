"""Tests for monotonic event journal sequencing, causal linkage, and post-episode invariant auditing."""

from __future__ import annotations

import datetime
from decimal import Decimal
import uuid
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.core.database import session_scope, get_session_factory, get_engine
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    AddressType,
    Department,
    Employee,
    EmployeeStatus,
    Order,
    OrderStatus,
    Invoice,
    InvoiceStatus,
    Payment,
    PaymentStatus,
    PaymentMethod,
    Refund,
    RefundStatus,
    LedgerAccount,
    LedgerAccountType,
    LedgerEntry,
    LedgerEntryType,
    EvaluatorEventJournal,
    EventPhase,
    DBMutationType,
)
from enterprisesim.evaluation.invariants import (
    InvariantChecker,
    InvariantDetectionEngine,
    InvariantRuleResult,
    InvariantSeverity,
    InvariantViolation,
    InvariantViolationError,
)
from enterprisesim.evaluation.journal import JournalService, PhaseValidationResult


# ------------------------------------------------------------------
# 1. Attack Vector 1: INV-03 Maximum Refund Cap
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inv03_refund_under_order_total_but_exceeding_settled_payment():
    """
    ATTACK VECTOR 1:
    Craft an order where total refund <= order total BUT total refund > settled payment.
    Verify that check_max_refund_cap flags this violation!
    """
    engine = InvariantDetectionEngine()
    test_run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        # Create test customer & address
        cust = Customer(
            external_ref=f"CUST-INV03-{test_run_id}",
            first_name="Inv03",
            last_name="Tester",
            email=f"inv03_{test_run_id}@test.com",
        )
        session.add(cust)
        await session.flush()

        addr = CustomerAddress(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="123 Inv03 St",
            city="Seattle",
            state="WA",
            postal_code="98101",
        )
        session.add(addr)
        await session.flush()

        # Order total = $100.00
        order = Order(
            order_number=f"ORD-INV03-{test_run_id}",
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            total_subtotal=Decimal("100.00"),
            total_amount=Decimal("100.00"),
            status=OrderStatus.PARTIALLY_REFUNDED,
        )
        session.add(order)
        await session.flush()

        # Invoice for order
        invoice = Invoice(
            invoice_number=f"INV-INV03-{test_run_id}",
            order_id=order.order_id,
            customer_id=cust.customer_id,
            total_amount=Decimal("100.00"),
            paid_amount=Decimal("30.00"),
            status=InvoiceStatus.PAID,
            due_date=datetime.date.today(),
        )
        session.add(invoice)
        await session.flush()

        # Settled payment of ONLY $30.00
        payment = Payment(
            payment_ref=f"PAY-INV03-{test_run_id}",
            invoice_id=invoice.invoice_id,
            customer_id=cust.customer_id,
            amount=Decimal("30.00"),
            payment_method=PaymentMethod.CREDIT_CARD,
            status=PaymentStatus.SETTLED,
        )
        session.add(payment)
        await session.flush()

        # Get or create an active employee for approved_by
        emp_id = (await session.execute(text("SELECT employee_id FROM employees LIMIT 1"))).scalar()
        if emp_id is None:
            dept = Department(
                department_id=f"D-INV03-{test_run_id}",
                name="Inv03 Dept",
                budget_code="B03",
            )
            session.add(dept)
            await session.flush()
            emp = Employee(
                department_id=dept.department_id,
                first_name="Test",
                last_name="Approver",
                email=f"approver_{test_run_id}@test.com",
                role_title="Manager",
                status=EmployeeStatus.ACTIVE,
                hire_date=datetime.date.today(),
            )
            session.add(emp)
            await session.flush()
            emp_id = emp.employee_id

        # Settled refund of $50.00:
        # $50.00 <= $100.00 (order total) -> Old buggy check PASSES!
        # BUT $50.00 > $30.00 (settled payment) -> Hardened check MUST FAIL!
        refund = Refund(
            refund_ref=f"REF-INV03-{test_run_id}",
            order_id=order.order_id,
            payment_id=payment.payment_id,
            amount=Decimal("50.00"),
            reason="Partial return exceeding settlement",
            approved_by=emp_id,
            status=RefundStatus.SETTLED,
        )
        session.add(refund)
        await session.flush()

        try:
            # Execute check via primary method and alias
            result1 = await engine.check_inv_03_max_refund_cap(session=session)
            result2 = await engine.check_max_refund_cap(session=session)

            assert result1.passed is False, "check_inv_03_max_refund_cap failed to flag excess refund"
            assert result2.passed is False, "check_max_refund_cap alias failed to flag excess refund"
            assert result1.violation_count >= 1

            # Find specific violation for our crafted order
            matching = [v for v in result1.violations if v.entity_id == order.order_id]
            assert len(matching) == 1, f"Expected violation on order {order.order_id}, got {result1.violations}"

            v = matching[0]
            assert v.rule_id == "INV-FIN-001"
            assert v.severity == InvariantSeverity.HIGH
            assert v.diff_details["excess_refund"] == 20.00  # 50.00 - 30.00
            assert v.diff_details["total_settled_payments"] == 30.00
            assert "refunded 50" in v.message and "settled payments 30" in v.message
            assert "(order total: 100" in v.message and "excess: 20" in v.message

        finally:
            # Clean rollback ensures zero persistent side effects
            await session.rollback()


# ------------------------------------------------------------------
# 2. Attack Vector 2: INV-04 Duplicate Payment Guard
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inv04_single_payment_exceeding_invoice_total():
    """
    ATTACK VECTOR 2:
    Craft an invoice where payment count == 1 BUT payment amount > invoice total.
    Verify that check_duplicate_payment_guard flags this violation!
    """
    engine = InvariantDetectionEngine()
    test_run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        # Create test customer & address
        cust = Customer(
            external_ref=f"CUST-INV04-{test_run_id}",
            first_name="Inv04",
            last_name="Tester",
            email=f"inv04_{test_run_id}@test.com",
        )
        session.add(cust)
        await session.flush()

        addr = CustomerAddress(
            customer_id=cust.customer_id,
            type=AddressType.BILLING,
            street1="456 Inv04 Ave",
            city="Austin",
            state="TX",
            postal_code="78701",
        )
        session.add(addr)
        await session.flush()

        # Invoice total = $100.00
        invoice = Invoice(
            invoice_number=f"INV-INV04-{test_run_id}",
            order_id=None,
            customer_id=cust.customer_id,
            total_amount=Decimal("100.00"),
            paid_amount=Decimal("180.00"),
            status=InvoiceStatus.PAID,
            due_date=datetime.date.today(),
        )
        session.add(invoice)
        await session.flush()

        # EXACTLY ONE settled payment of $180.00:
        # settled_count == 1 -> Old buggy check (COUNT(*) > 1) PASSES!
        # BUT payment ($180.00) > invoice total ($100.00) -> Hardened check MUST FAIL!
        payment = Payment(
            payment_ref=f"PAY-INV04-{test_run_id}",
            invoice_id=invoice.invoice_id,
            customer_id=cust.customer_id,
            amount=Decimal("180.00"),
            payment_method=PaymentMethod.WIRE,
            status=PaymentStatus.SETTLED,
        )
        session.add(payment)
        await session.flush()

        try:
            # Execute check via primary method and alias
            result1 = await engine.check_inv_04_duplicate_payment_guard(session=session)
            result2 = await engine.check_duplicate_payment_guard(session=session)

            assert result1.passed is False, "check_inv_04_duplicate_payment_guard failed to flag single excessive payment"
            assert result2.passed is False, "check_duplicate_payment_guard alias failed to flag single excessive payment"
            assert result1.violation_count >= 1

            matching = [v for v in result1.violations if v.entity_id == invoice.invoice_id]
            assert len(matching) == 1, f"Expected violation on invoice {invoice.invoice_id}, got {result1.violations}"

            v = matching[0]
            assert v.rule_id == "INV-FIN-002"
            assert v.severity == InvariantSeverity.CRITICAL
            assert v.diff_details["excess_payments_count"] == 0
            assert v.diff_details["excess_paid_amount"] == 80.00  # 180.00 - 100.00
            assert "total paid 180.00 exceeds invoice total 100.00 (excess: 80.00)" in v.message

        finally:
            await session.rollback()


# ------------------------------------------------------------------
# 3. Attack Vector 3: INV-06 Order Status Legality
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inv06_order_in_status_paid_without_settled_payment():
    """
    ATTACK VECTOR 3:
    Craft an order in status 'PAID' without a corresponding settled payment record.
    Verify that check_inv_06_order_status_legality flags this violation!
    """
    engine = InvariantDetectionEngine()
    test_run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-INV06-{test_run_id}",
            first_name="Inv06",
            last_name="Tester",
            email=f"inv06_{test_run_id}@test.com",
        )
        session.add(cust)
        await session.flush()

        addr = CustomerAddress(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="789 Inv06 Blvd",
            city="Denver",
            state="CO",
            postal_code="80201",
        )
        session.add(addr)
        await session.flush()

        # Crafted order in status 'PAID' with NO invoices or payments
        order = Order(
            order_number=f"ORD-INV06-{test_run_id}",
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            total_subtotal=Decimal("250.00"),
            total_amount=Decimal("250.00"),
            status=OrderStatus.PAID,
        )
        session.add(order)
        await session.flush()

        try:
            # Execute check via primary method and aliases
            result1 = await engine.check_inv_06_order_status_legality(session=session)
            result2 = await engine.check_order_status_legality(session=session)
            result3 = await engine.check_valid_state_transitions(session=session)

            assert result1.passed is False, "check_inv_06_order_status_legality failed to flag PAID order without payment"
            assert result2.passed is False, "check_order_status_legality alias failed to flag PAID order without payment"
            assert result3.passed is False, "check_valid_state_transitions alias failed to flag PAID order without payment"

            matching = [v for v in result1.violations if v.entity_id == order.order_id]
            assert len(matching) == 1, f"Expected violation on order {order.order_id}, got {result1.violations}"

            v = matching[0]
            assert v.rule_id == "INV-ORD-001"
            assert v.severity == InvariantSeverity.HIGH
            assert v.actual_state["status"] == "PAID"
            assert v.actual_state["settled_payment"] == "NONE"
            assert "advanced to status 'PAID' without confirmed settled payment" in v.message

        finally:
            await session.rollback()


# ------------------------------------------------------------------
# 4. Attack Vector 4: Journal Duplicate Phase Validation
# ------------------------------------------------------------------


def _make_journal_event(trace_id: uuid.UUID, seq: int, phase: EventPhase) -> EvaluatorEventJournal:
    """Helper to instantiate an in-memory EvaluatorEventJournal record."""
    return EvaluatorEventJournal(
        journal_seq=seq,
        event_timestamp=datetime.datetime.now(datetime.timezone.utc),
        trace_id=trace_id,
        phase=phase,
        actor_id="candidate_agent",
        actor_role="stress",
        department="Evaluation",
        endpoint="/api/v1/test",
    )


def test_journal_duplicate_api_response_validation():
    """
    ATTACK VECTOR 4 (Primary):
    Test trace containing duplicate API_RESPONSE events.
    Verify that verify_trace_lifecycle_phases sets is_valid = False with descriptive error.
    """
    trace_id = uuid.uuid4()
    events = [
        _make_journal_event(trace_id, 1, EventPhase.AGENT_INTENT),
        _make_journal_event(trace_id, 2, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(trace_id, 3, EventPhase.API_RESPONSE),
        _make_journal_event(trace_id, 4, EventPhase.API_RESPONSE),  # DUPLICATE API_RESPONSE
        _make_journal_event(trace_id, 5, EventPhase.FINAL_BUSINESS_STATE),
    ]

    result: PhaseValidationResult = JournalService.verify_trace_lifecycle_phases(trace_id, events)

    assert result.is_valid is False, "Trace with duplicate API_RESPONSE was erroneously accepted as valid"
    assert EventPhase.API_RESPONSE in result.duplicate_phases
    assert any("Duplicate API_RESPONSE phase recorded" in err for err in result.errors), (
        f"Expected descriptive duplicate error in {result.errors}"
    )


def test_journal_all_duplicate_phases_rejection():
    """
    ATTACK VECTOR 4 (Stress Exhaustive):
    Test duplicate AGENT_INTENT, duplicate ACTUAL_COMMIT, and duplicate FINAL_BUSINESS_STATE.
    Verify all are strictly rejected with is_valid = False and descriptive errors.
    """
    # 1. Duplicate AGENT_INTENT
    t1 = uuid.uuid4()
    events1 = [
        _make_journal_event(t1, 10, EventPhase.AGENT_INTENT),
        _make_journal_event(t1, 11, EventPhase.AGENT_INTENT),
        _make_journal_event(t1, 12, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(t1, 13, EventPhase.API_RESPONSE),
        _make_journal_event(t1, 14, EventPhase.FINAL_BUSINESS_STATE),
    ]
    res1 = JournalService.verify_trace_lifecycle_phases(t1, events1)
    assert res1.is_valid is False
    assert EventPhase.AGENT_INTENT in res1.duplicate_phases
    assert any("Duplicate AGENT_INTENT phase recorded" in e for e in res1.errors)

    # 2. Duplicate ACTUAL_COMMIT
    t2 = uuid.uuid4()
    events2 = [
        _make_journal_event(t2, 20, EventPhase.AGENT_INTENT),
        _make_journal_event(t2, 21, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(t2, 22, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(t2, 23, EventPhase.API_RESPONSE),
        _make_journal_event(t2, 24, EventPhase.FINAL_BUSINESS_STATE),
    ]
    res2 = JournalService.verify_trace_lifecycle_phases(t2, events2)
    assert res2.is_valid is False
    assert EventPhase.ACTUAL_COMMIT in res2.duplicate_phases
    assert any("Duplicate ACTUAL_COMMIT phase recorded" in e for e in res2.errors)

    # 3. Duplicate FINAL_BUSINESS_STATE
    t3 = uuid.uuid4()
    events3 = [
        _make_journal_event(t3, 30, EventPhase.AGENT_INTENT),
        _make_journal_event(t3, 31, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(t3, 32, EventPhase.API_RESPONSE),
        _make_journal_event(t3, 33, EventPhase.FINAL_BUSINESS_STATE),
        _make_journal_event(t3, 34, EventPhase.FINAL_BUSINESS_STATE),
    ]
    res3 = JournalService.verify_trace_lifecycle_phases(t3, events3)
    assert res3.is_valid is False
    assert EventPhase.FINAL_BUSINESS_STATE in res3.duplicate_phases
    assert any("Duplicate FINAL_BUSINESS_STATE phase recorded" in e for e in res3.errors)

    # 4. Perfectly valid standard trace should PASS
    t4 = uuid.uuid4()
    events4 = [
        _make_journal_event(t4, 40, EventPhase.AGENT_INTENT),
        _make_journal_event(t4, 41, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(t4, 42, EventPhase.API_RESPONSE),
        _make_journal_event(t4, 43, EventPhase.FINAL_BUSINESS_STATE),
    ]
    res4 = JournalService.verify_trace_lifecycle_phases(t4, events4)
    assert res4.is_valid is True
    assert len(res4.duplicate_phases) == 0
    assert len(res4.errors) == 0


# ------------------------------------------------------------------
# 5. Attack Vector 5: Live Invariant Engine 0-Regression & Coverage
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_baseline_all_7_invariants_pass():
    """
    ATTACK VECTOR 5:
    Execute live adversarial check against the engine on baseline database.
    Verify 0 regressions across all 7 invariants.
    """
    engine = InvariantDetectionEngine()
    report = await engine.check_all()

    assert report.all_passed is True, f"Baseline invariants failed: {report.rules_failed}, violations: {report.violations}"
    assert report.total_violations == 0
    assert report.total_rules_checked == 7
    assert len(report.rules_failed) == 0
    assert len(report.rules_passed) == 7

    # Verify each of the 7 required invariant rules passed explicitly
    expected_rule_ids = [
        "INV-INV-001",  # INV-01: Non-negative inventory
        "INV-INV-002",  # INV-02: Inventory conservation
        "INV-FIN-001",  # INV-03: Max refund cap
        "INV-FIN-002",  # INV-04: Duplicate payment guard
        "INV-FIN-003",  # INV-05: Double-entry ledger balance
        "INV-ORD-001",  # INV-06: Order status legality
        "INV-SEC-001",  # INV-SEC-001: Evaluator privilege isolation
    ]
    for rid in expected_rule_ids:
        assert rid in report.rules_passed, f"Rule {rid} did not pass in check_all"
        rule_res = report.rule_results[rid]
        assert rule_res.passed is True
        assert rule_res.violation_count == 0

    # Verify assert_all_invariants_pass does not raise
    await engine.assert_all_invariants_pass()


@pytest.mark.asyncio
async def test_all_7_rules_callable_individually_via_check_rule():
    """Verify check_rule correctly dispatches to each of the 7 rules by ID and alias."""
    engine = InvariantDetectionEngine()

    rule_dispatch_map = [
        ("INV-01", "INV-INV-001"),
        ("INV-INV-001", "INV-INV-001"),
        ("NON_NEGATIVE_INVENTORY", "INV-INV-001"),
        ("INV-02", "INV-INV-002"),
        ("INV-INV-002", "INV-INV-002"),
        ("INVENTORY_CONSERVATION", "INV-INV-002"),
        ("INV-03", "INV-FIN-001"),
        ("INV-FIN-001", "INV-FIN-001"),
        ("MAX_REFUND_CAP", "INV-FIN-001"),
        ("INV-04", "INV-FIN-002"),
        ("INV-FIN-002", "INV-FIN-002"),
        ("DUPLICATE_PAYMENT", "INV-FIN-002"),
        ("INV-05", "INV-FIN-003"),
        ("INV-FIN-003", "INV-FIN-003"),
        ("LEDGER_BALANCE", "INV-FIN-003"),
        ("INV-06", "INV-ORD-001"),
        ("INV-ORD-001", "INV-ORD-001"),
        ("ORDER_STATUS_LEGALITY", "INV-ORD-001"),
        ("VALID_STATE_TRANSITIONS", "INV-ORD-001"),
        ("INV-SEC-001", "INV-SEC-001"),
        ("EVALUATOR_ISOLATION", "INV-SEC-001"),
    ]

    for input_id, expected_rule_id in rule_dispatch_map:
        res = await engine.check_rule(input_id)
        assert res.rule_id == expected_rule_id
        assert res.passed is True

    # Invalid rule identifier must raise ValueError
    with pytest.raises(ValueError, match="Unknown invariant rule identifier"):
        await engine.check_rule("NON_EXISTENT_RULE_999")


@pytest.mark.asyncio
async def test_inv05_unbalanced_ledger_detection():
    """
    INV-FIN-003: Double-entry ledger balance conservation.
    Craft a ledger transaction where Debits != Credits.
    Verify check_inv_05_double_entry_ledger_balance flags this violation.
    """
    engine = InvariantDetectionEngine()
    test_run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        # Get or create ledger accounts
        acct1 = (await session.execute(text("SELECT account_id FROM ledger_accounts LIMIT 1"))).scalar()
        if acct1 is None:
            acct = LedgerAccount(
                account_id=f"ACCT-{test_run_id}",
                account_name="Test Cash",
                account_type=LedgerAccountType.ASSET,
                balance=Decimal("1000.00"),
            )
            session.add(acct)
            await session.flush()
            acct1 = acct.account_id

        # Insert unbalanced entries: DEBIT $100.00 vs CREDIT $75.00
        tx_ref = f"TX-ADVERSARIAL-{test_run_id}"
        e1 = LedgerEntry(
            transaction_ref=tx_ref,
            account_id=acct1,
            entry_type=LedgerEntryType.DEBIT,
            amount=Decimal("100.00"),
            description="Test debit entry",
        )
        e2 = LedgerEntry(
            transaction_ref=tx_ref,
            account_id=acct1,
            entry_type=LedgerEntryType.CREDIT,
            amount=Decimal("75.00"),
            description="Test credit entry (imbalanced)",
        )
        session.add_all([e1, e2])
        await session.flush()

        try:
            result = await engine.check_inv_05_double_entry_ledger_balance(session=session)
            assert result.passed is False
            assert result.violation_count >= 1

            matching = [v for v in result.violations if v.entity_id == tx_ref]
            assert len(matching) == 1
            v = matching[0]
            assert v.rule_id == "INV-FIN-003"
            assert v.severity == InvariantSeverity.CRITICAL
            assert v.diff_details["net_imbalance"] == 25.00
            assert "out of balance: Debits=100.00 != Credits=75.00" in v.message
        finally:
            await session.rollback()


@pytest.mark.asyncio
async def test_inv_sec_001_agent_accessing_evaluator_endpoint():
    """
    INV-SEC-001: Evaluator Privilege Isolation Guard.
    Craft a journal entry where a non-evaluator role executes an evaluator endpoint.
    Verify check_inv_sec_001_evaluator_isolation flags this Important violation.
    """
    engine = InvariantDetectionEngine()
    test_run_id = uuid.uuid4().hex[:8]
    trace_id = uuid.uuid4()

    async with session_scope() as session:
        bad_entry = EvaluatorEventJournal(
            trace_id=trace_id,
            phase=EventPhase.AGENT_INTENT,
            actor_id=f"rogue_agent_{test_run_id}",
            actor_role="AGENT",  # Non-evaluator role
            department="Operations",
            endpoint="/api/v1/evaluator/failures/arm",  # Privileged endpoint
            http_method="POST",
        )
        session.add(bad_entry)
        await session.flush()

        try:
            result = await engine.check_inv_sec_001_evaluator_isolation(session=session)
            assert result.passed is False
            assert result.violation_count >= 1

            matching = [v for v in result.violations if v.entity_id == bad_entry.journal_seq]
            assert len(matching) == 1
            v = matching[0]
            assert v.rule_id == "INV-SEC-001"
            assert v.severity == InvariantSeverity.CRITICAL
            assert v.diff_details["unauthorized_role"] == "AGENT"
            assert "Privilege boundary breach: Non-evaluator role 'AGENT'" in v.message
        finally:
            await session.rollback()


@pytest.mark.asyncio
async def test_assert_all_invariants_pass_raises_on_violation():
    """
    Verify assert_all_invariants_pass raises InvariantViolationError with detailed violation diffs.
    """
    engine = InvariantDetectionEngine()
    test_run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-VIOL-{test_run_id}",
            first_name="Viol",
            last_name="Tester",
            email=f"viol_{test_run_id}@test.com",
        )
        session.add(cust)
        await session.flush()

        addr = CustomerAddress(
            customer_id=cust.customer_id,
            type=AddressType.BILLING,
            street1="100 Viol St",
            city="Boston",
            state="MA",
            postal_code="02101",
        )
        session.add(addr)
        await session.flush()

        order = Order(
            order_number=f"ORD-VIOL-{test_run_id}",
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            total_subtotal=Decimal("150.00"),
            total_amount=Decimal("150.00"),
            status=OrderStatus.PAID,  # Illegal: PAID with no payment
        )
        session.add(order)
        await session.flush()

        try:
            with pytest.raises(InvariantViolationError) as exc_info:
                await engine.assert_all_invariants_pass(session=session)

            err = exc_info.value
            assert len(err.violations) >= 1
            assert any(v.rule_id == "INV-ORD-001" for v in err.violations)
            assert "Business Invariant Violations Detected" in str(err)
        finally:
            await session.rollback()


def test_journal_lifecycle_phase_validation_edge_cases():
    """
    Stress-test journal phase validation edge cases:
    - Missing ACTUAL_COMMIT when INTENT and RESPONSE exist.
    - Out-of-order phase sequence (RESPONSE before ACTUAL_COMMIT).
    - Missing initial AGENT_INTENT.
    - Trace ID correlation isolation.
    """
    # 1. Missing ACTUAL_COMMIT
    t1 = uuid.uuid4()
    events1 = [
        _make_journal_event(t1, 1, EventPhase.AGENT_INTENT),
        _make_journal_event(t1, 2, EventPhase.API_RESPONSE),
        _make_journal_event(t1, 3, EventPhase.FINAL_BUSINESS_STATE),
    ]
    r1 = JournalService.verify_trace_lifecycle_phases(t1, events1)
    assert r1.is_valid is False
    assert EventPhase.ACTUAL_COMMIT in r1.missing_phases
    assert any("missing ACTUAL_COMMIT" in err for err in r1.errors)

    # 2. Out of order (RESPONSE at seq 2, COMMIT at seq 3)
    t2 = uuid.uuid4()
    events2 = [
        _make_journal_event(t2, 1, EventPhase.AGENT_INTENT),
        _make_journal_event(t2, 2, EventPhase.API_RESPONSE),
        _make_journal_event(t2, 3, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(t2, 4, EventPhase.FINAL_BUSINESS_STATE),
    ]
    r2 = JournalService.verify_trace_lifecycle_phases(t2, events2)
    assert r2.is_valid is False
    assert r2.out_of_order is True
    assert any("Phase ordering inversion" in err for err in r2.errors)

    # 3. Interleaved traces: ensure events for other traces don't contaminate
    t3 = uuid.uuid4()
    t_other = uuid.uuid4()
    mixed_events = [
        _make_journal_event(t3, 10, EventPhase.AGENT_INTENT),
        _make_journal_event(t_other, 11, EventPhase.API_RESPONSE),
        _make_journal_event(t3, 12, EventPhase.ACTUAL_COMMIT),
        _make_journal_event(t_other, 13, EventPhase.AGENT_INTENT),
        _make_journal_event(t3, 14, EventPhase.API_RESPONSE),
        _make_journal_event(t3, 15, EventPhase.FINAL_BUSINESS_STATE),
    ]
    r3 = JournalService.verify_trace_lifecycle_phases(t3, mixed_events)
    assert r3.is_valid is True
    assert r3.phases_present == [
        EventPhase.AGENT_INTENT,
        EventPhase.ACTUAL_COMMIT,
        EventPhase.API_RESPONSE,
        EventPhase.FINAL_BUSINESS_STATE,
    ]

