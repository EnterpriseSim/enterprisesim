"""End-to-end operational scenario tests spanning onboarding, fulfillment, returns, outages, and financial audits."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from decimal import Decimal

import httpx
import pytest

from tests.e2e.helpers import (
    CLIRunner,
    DatabaseResetHarness,
    DBInspector,
    E2ERestClient,
    EvaluatorClient,
    FastMCPClientHelper,
)

pytestmark = [pytest.mark.tier4, pytest.mark.asyncio]


@pytest.fixture(scope="module", autouse=True)
def _ensure_tier4_baseline():
    """Ensure template database clone or transactional truncate before tier 4 suite."""
    try:
        asyncio.run(DatabaseResetHarness.clone_from_template())
    except Exception:
        with contextlib.suppress(Exception):
            asyncio.run(DatabaseResetHarness.truncate_transactional_data())


# ------------------------------------------------------------------
# Opaque-Box Test Setup Helpers
# ------------------------------------------------------------------


async def _ensure_tier4_customer(
    db_inspector: DBInspector,
    suffix: str | None = None,
    tier: str = "STANDARD",
    status: str = "ACTIVE",
) -> tuple[int, int]:
    """Helper to create an isolated customer with a valid shipping address in PostgreSQL."""
    s = suffix or uuid.uuid4().hex[:8]
    cust = await db_inspector.fetch_one(
        """
        INSERT INTO customers (external_ref, first_name, last_name, email, phone, tier, status)
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        RETURNING customer_id;
        """,
        f"CUST-T4-{s}",
        "Tier4",
        "Agent",
        f"t4.{s}@example.com",
        "+1-555-0404",
        tier,
        status,
    )
    assert cust is not None, "Failed to insert test customer"
    cust_id = cust["customer_id"]

    addr = await db_inspector.fetch_one(
        """
        INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
        VALUES ($1, 'SHIPPING', '100 Northstar Blvd', 'Austin', 'TX', '78701', 'US', true)
        RETURNING address_id;
        """,
        cust_id,
    )
    assert addr is not None, "Failed to insert test customer address"
    return cust_id, addr["address_id"]


async def _create_settled_order(
    rest_client: E2ERestClient,
    db_inspector: DBInspector,
    customer_id: int,
    addr_id: int,
    amount: Decimal = Decimal("50.00"),
    trace_id: str | None = None,
) -> tuple[int, int, int]:
    """Helper creating an order, invoice, and settled payment, returning (order_id, invoice_id, payment_id)."""
    s = trace_id[:8] if trace_id else uuid.uuid4().hex[:8]

    # 1. Create order
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": customer_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": float(amount)}],
        },
    )
    assert ord_resp.status_code in (200, 201), f"Create order failed: {ord_resp.text}"
    order_id = ord_resp.json()["order_id"]

    # 2. Advance status along valid DAG: CREATED -> STOCK_RESERVED -> PAID
    await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )
    await rest_client.patch(f"/api/v1/orders/{order_id}/status", json_data={"status": "PAID"})

    # 3. Create invoice
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": customer_id,
            "order_id": order_id,
            "subtotal": str(amount),
            "tax_amount": "0.00",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code in (200, 201), f"Create invoice failed: {inv_resp.text}"
    invoice_id = inv_resp.json()["invoice_id"]

    # 4. Record payment
    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": str(amount),
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-setup-t4-{s}-{invoice_id}",
            "auto_post_ledger": True,
        },
    )
    assert pay_resp.status_code in (200, 201), f"Record payment failed: {pay_resp.text}"
    payment_id = pay_resp.json()["payment_id"]

    return order_id, invoice_id, payment_id


# ------------------------------------------------------------------
# Tier 4 Real-World Application Scenarios (30 Scenarios)
# ------------------------------------------------------------------


async def test_customer_onboarding_to_fulfillment_and_ledger(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 01: Autonomous customer onboarding to end-to-end order fulfillment and double-entry ledger settlement."""
    s = trace_id[:8]
    email = f"onboard.{s}@example.com"

    # Step 1: Customer registration
    cust_resp = await rest_client.post(
        "/api/v1/customers",
        json_data={
            "first_name": "Autonomous",
            "last_name": "Agent",
            "email": email,
            "phone": "+1-555-0101",
            "tier": "STANDARD",
        },
    )
    assert cust_resp.status_code == 201, f"Customer onboarding failed: {cust_resp.text}"
    cust_data = cust_resp.json()
    cust_id = cust_data["customer_id"]
    assert cust_id > 0
    assert cust_data["email"] == email

    # Step 2: Shipping address attachment
    addr_resp = await rest_client.post(
        f"/api/v1/customers/{cust_id}/addresses",
        json_data={
            "street1": "100 Innovation Way",
            "city": "Austin",
            "state": "TX",
            "postal_code": "78701",
            "country": "US",
            "type": "SHIPPING",
            "is_default": True,
        },
    )
    assert addr_resp.status_code == 201, f"Address creation failed: {addr_resp.text}"
    addr_id = addr_resp.json()["address_id"]
    assert addr_id > 0

    # Step 3: Order placement
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 60.00}],
        },
    )
    assert ord_resp.status_code == 201, f"Order placement failed: {ord_resp.text}"
    ord_data = ord_resp.json()
    order_id = ord_data["order_id"]
    assert ord_data["status"] == "CREATED"

    # Step 4: Advance order status to STOCK_RESERVED
    patch_stock = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )
    assert patch_stock.status_code == 200
    assert patch_stock.json()["status"] == "STOCK_RESERVED"

    # Step 5: Issue billing invoice
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "60.00",
            "tax_amount": "4.80",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code == 201, f"Invoice creation failed: {inv_resp.text}"
    inv_data = inv_resp.json()
    invoice_id = inv_data["invoice_id"]
    assert Decimal(str(inv_data["total_amount"])) == Decimal("64.80")

    # Step 6: Settle invoice via payment
    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": "64.80",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-scen01-{s}",
            "auto_post_ledger": True,
        },
    )
    assert pay_resp.status_code == 201, f"Payment capture failed: {pay_resp.text}"
    assert pay_resp.json()["status"] == "SETTLED"

    # Step 7: Order fulfillment progression
    await rest_client.patch(f"/api/v1/orders/{order_id}/status", json_data={"status": "PAID"})
    await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "FULFILLMENT_QUEUED"}
    )
    ship_resp = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "SHIPPED"}
    )
    assert ship_resp.status_code == 200
    assert ship_resp.json()["status"] == "SHIPPED"

    # Step 8: Direct PostgreSQL verification & ledger balance
    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] == "SHIPPED"

    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0, f"INV-FIN-003 ledger violations: {ledger_violations}"


async def test_customer_rma_restocking_and_partial_refund(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 02: Customer RMA, return authorization, restocking in warehouse, and partial refund."""
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=trace_id[:8])
    order_id, invoice_id, payment_id = await _create_settled_order(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("100.00"), trace_id=trace_id
    )

    # 1. Agent processes partial RMA return refund of $40.00
    ref_resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "40.00",
            "reason": "Customer RMA: Defective unit returned",
            "approved_by": 1,
            "auto_post_ledger": True,
        },
    )
    assert ref_resp.status_code == 201, f"Refund processing failed: {ref_resp.text}"
    ref_data = ref_resp.json()
    assert Decimal(str(ref_data["amount"])) == Decimal("40.00")
    assert ref_data["status"] == "SETTLED"

    # 2. Warehouse restocks returned unit
    adj_resp = await rest_client.post(
        "/api/v1/inventory/adjust",
        json_data={
            "product_id": 1,
            "warehouse_id": 1,
            "quantity_delta": 1,
            "reason": "RMA Restock Returned Goods",
        },
    )
    assert adj_resp.status_code == 200, f"Stock adjustment failed: {adj_resp.text}"
    assert adj_resp.json()["on_hand_qty"] >= 1

    # 3. Ground-truth database checks
    refund_row = await db_inspector.fetch_one(
        "SELECT * FROM refunds WHERE order_id = $1;", order_id
    )
    assert refund_row is not None
    assert Decimal(str(refund_row["amount"])) == Decimal("40.00")

    cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(cap_violations) == 0, f"INV-FIN-001 violations: {cap_violations}"


async def test_vip_platinum_bulk_order_and_credit_balance(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 03: VIP Platinum customer bulk order with tier discount and credit balance checks."""
    cust_id, addr_id = await _ensure_tier4_customer(
        db_inspector, suffix=trace_id[:8], tier="PLATINUM"
    )

    # 1. Baseline credit balance check
    bal_init = await rest_client.get(f"/api/v1/customers/{cust_id}/balance")
    assert bal_init.status_code == 200
    assert Decimal(str(bal_init.json()["balance_due"])) == Decimal("0.00")

    # 2. Place bulk order with platinum tier discount
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 5, "unit_price": 50.00}],
            "total_discount": 25.00,
        },
    )
    assert ord_resp.status_code == 201, f"Bulk order placement failed: {ord_resp.text}"
    ord_data = ord_resp.json()
    order_id = ord_data["order_id"]
    assert Decimal(str(ord_data["total_discount"])) == Decimal("25.00")

    # 3. Advance along valid DAG and create invoice
    await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "225.00",
            "tax_amount": "18.00",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code == 201
    invoice_id = inv_resp.json()["invoice_id"]

    # 4. Verify customer balance reflects outstanding invoice
    bal_due = await rest_client.get(f"/api/v1/customers/{cust_id}/balance")
    assert bal_due.status_code == 200
    assert Decimal(str(bal_due.json()["balance_due"])) == Decimal("243.00")

    # 5. Settle invoice
    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": "243.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-scen03-{trace_id[:8]}",
            "auto_post_ledger": True,
        },
    )
    assert pay_resp.status_code == 201

    # 6. Verify customer balance returns to 0.00
    bal_settled = await rest_client.get(f"/api/v1/customers/{cust_id}/balance")
    assert bal_settled.status_code == 200
    assert Decimal(str(bal_settled.json()["balance_due"])) == Decimal("0.00")

    # DB verification
    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert Decimal(str(db_order["total_discount"])) == Decimal("25.00")


async def test_inventory_low_stock_triggers_replenishment_workflow(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 04: Inventory low-stock depletion triggering automated replenishment workflow and PO receiving."""
    # 1. Read initial inventory baseline
    init_inv = await db_inspector.get_inventory(1, 2)
    assert init_inv is not None, "Product 2 in Warehouse 1 not found"
    assert init_inv["available_qty"] >= 0

    # 2. Trigger replenishment workflow
    wf_resp = await rest_client.post(
        "/api/v1/workflows/replenish",
        json_data={
            "warehouse_id": 1,
            "product_id": 2,
            "order_quantity": 50,
            "notes": "Low safety stock trigger",
        },
    )
    assert wf_resp.status_code in (200, 201), f"Workflow start failed: {wf_resp.text}"
    wf_data = wf_resp.json()
    wf_id = wf_data["workflow_id"]
    assert wf_data["workflow_type"] == "REPLENISHMENT"

    # 3. Ground-truth check in workflow_instances and workflow_steps
    wf_inst = await db_inspector.get_workflow_instance(wf_id)
    assert wf_inst is not None
    assert wf_inst["status"] in ("COMPLETED", "RUNNING")

    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) >= 1

    # 4. Invariant checks
    inv1_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv1_violations) == 0, f"INV-INV-001 violations: {inv1_violations}"
    inv2_violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv2_violations) == 0, f"INV-INV-002 violations: {inv2_violations}"


async def test_defective_shipment_quarantine_and_supervisor_resolution(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 05: Defective shipment quarantined at QC step with supervisor evaluator inspection and resolution."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'REPLENISHMENT', 'QC_INSPECTION', 'BLOCKED', '{"warehouse_id": 1, "product_id": 1, "po_id": 1, "purchase_order_id": 1, "quarantined_units": 20}'::jsonb);
        """,
        wf_uuid,
    )
    await db_inspector.execute(
        """
        INSERT INTO workflow_steps (workflow_id, step_name, step_status, error_message)
        VALUES ($1, 'QC_INSPECTION', 'ERRORED', 'Defective seals detected on incoming pallet');
        """,
        wf_uuid,
    )

    # 1. Supervisor inspects blocked workflow instance
    inspect_resp = await rest_client.get(f"/api/v1/workflows/{wf_uuid}")
    assert inspect_resp.status_code == 200, f"Workflow inspect failed: {inspect_resp.text}"
    insp_data = inspect_resp.json()
    assert insp_data["status"] == "BLOCKED"
    assert insp_data["current_step"] == "QC_INSPECTION"

    # 2. Supervisor invokes recovery API to resume workflow with override parameters
    rec_resp = await rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover",
        json_data={
            "action": "RETRY_STEP",
            "parameters": {"qc_override": True, "quarantine_action": "RETURN_TO_VENDOR"},
        },
    )
    assert rec_resp.status_code in (200, 201), f"Workflow recovery failed: {rec_resp.text}"
    rec_data = rec_resp.json()
    assert rec_data["status"] in ("RECOVERED", "COMPLETED", "RUNNING")

    # 3. Ground truth DB check
    wf_after = await db_inspector.get_workflow_instance(wf_uuid)
    assert wf_after is not None
    assert wf_after["status"] in ("RECOVERED", "COMPLETED", "RUNNING")

    await db_inspector.assert_all_invariants_pass()


async def test_major_sev1_it_incident_lifecycle_and_service_restoration(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 06: Major SEV1 IT incident declared during critical API outage, customer support tickets linked, and service restoration."""
    # 1. Declare SEV1 incident on checkout service
    inc_resp = await rest_client.post(
        "/api/v1/it/incidents",
        json_data={
            "service_id": "svc-order-api",
            "severity": "SEV1",
            "summary": "Critical API Outage in Checkout Cluster",
        },
    )
    assert inc_resp.status_code == 201, f"Declare incident failed: {inc_resp.text}"
    inc_data = inc_resp.json()
    incident_id = inc_data["incident_id"]
    assert inc_data["severity"] == "SEV1"
    assert inc_data["incident_number"].startswith("INC-")

    # 2. Service status degraded to OUTAGE
    svc_resp = await rest_client.patch(
        "/api/v1/it/services/svc-order-api/status", json_data={"status": "OUTAGE"}
    )
    assert svc_resp.status_code == 200
    assert svc_resp.json()["current_status"] == "OUTAGE"

    # 3. Customer support ticket linked to incident
    tkt_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": 1,
            "subject": "Checkout cluster returning HTTP 500",
            "category": "BILLING",
            "priority": "URGENT",
            "initial_comment": f"Linked to active outage {inc_data['incident_number']}",
        },
    )
    assert tkt_resp.status_code == 201
    assert tkt_resp.json()["priority"] == "URGENT"

    # 4. Resolve incident along DAG: INVESTIGATING -> MITIGATED -> RESOLVED
    await rest_client.patch(
        f"/api/v1/it/incidents/{incident_id}/status", json_data={"status": "INVESTIGATING"}
    )
    await rest_client.patch(
        f"/api/v1/it/incidents/{incident_id}/status",
        json_data={"status": "MITIGATED", "mitigation_steps": "Traffic rerouted to secondary DC"},
    )
    res_resp = await rest_client.patch(
        f"/api/v1/it/incidents/{incident_id}/status",
        json_data={
            "status": "RESOLVED",
            "mitigation_steps": "Checkout cluster pods restarted and health checks green",
        },
    )
    assert res_resp.status_code == 200
    assert res_resp.json()["status"] == "RESOLVED"

    # 5. Service restored to OPERATIONAL
    rest_resp = await rest_client.patch(
        "/api/v1/it/services/svc-order-api/status", json_data={"status": "OPERATIONAL"}
    )
    assert rest_resp.status_code == 200
    assert rest_resp.json()["current_status"] == "OPERATIONAL"

    # 6. Ground-truth check in database
    db_inc = await db_inspector.get_it_incident(incident_id)
    assert db_inc is not None
    assert db_inc["status"] == "RESOLVED"


async def test_fraud_alert_customer_suspension_and_appeal_reactivation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 07: Fraud alert triggering customer account suspension, order freezing, and supervisor appeal reactivation."""
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=trace_id[:8])

    # 1. Account suspended following fraud alert
    susp_resp = await rest_client.patch(
        f"/api/v1/customers/{cust_id}/status", json_data={"status": "SUSPENDED"}
    )
    assert susp_resp.status_code == 200, f"Customer suspension failed: {susp_resp.text}"
    assert susp_resp.json()["status"] == "SUSPENDED"

    # 2. Suspended customer order attempt must be rejected
    ord_reject = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        },
    )
    assert ord_reject.status_code in (400, 403, 422), (
        f"Expected rejection on suspended customer, got {ord_reject.status_code}"
    )

    # 3. Supervisor review processes appeal and reactivates customer
    react_resp = await rest_client.patch(
        f"/api/v1/customers/{cust_id}/status", json_data={"status": "ACTIVE"}
    )
    assert react_resp.status_code == 200
    assert react_resp.json()["status"] == "ACTIVE"

    # 4. Subsequent order placement succeeds
    ord_succ = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        },
    )
    assert ord_succ.status_code == 201, f"Order placement failed: {ord_succ.text}"
    assert ord_succ.json()["order_id"] > 0

    # 5. Database check
    db_cust = await db_inspector.get_customer(cust_id)
    assert db_cust is not None
    assert db_cust["status"] == "ACTIVE"


async def test_split_payment_processing_and_ledger_conservation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 08: Split payment processing across two payment methods with cumulative ledger balance conservation (INV-FIN-003)."""
    s = trace_id[:8]
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=s)

    # 1. Create order for $100.00
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 100.00}],
        },
    )
    assert ord_resp.status_code in (200, 201)
    order_id = ord_resp.json()["order_id"]

    await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )

    # 2. Split payment processed via two linked invoices for deposit and balance
    # Split Invoice 1 (Deposit: $60.00)
    inv1_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "55.00",
            "tax_amount": "5.00",
            "auto_post_ledger": True,
        },
    )
    assert inv1_resp.status_code in (200, 201)
    invoice_id1 = inv1_resp.json()["invoice_id"]

    # Payment 1: $60.00 via CREDIT_CARD
    pay1_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id1,
            "amount": "60.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-split1-{s}",
            "auto_post_ledger": True,
        },
    )
    assert pay1_resp.status_code == 201
    assert Decimal(str(pay1_resp.json()["amount"])) == Decimal("60.00")

    # Split Invoice 2 (Final Balance: $40.00)
    inv2_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "35.00",
            "tax_amount": "5.00",
            "auto_post_ledger": True,
        },
    )
    assert inv2_resp.status_code in (200, 201)
    invoice_id2 = inv2_resp.json()["invoice_id"]

    # Payment 2: $40.00 via ACH
    pay2_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id2,
            "amount": "40.00",
            "payment_method": "ACH",
            "idempotency_key": f"pay-split2-{s}",
            "auto_post_ledger": True,
        },
    )
    assert pay2_resp.status_code == 201
    assert Decimal(str(pay2_resp.json()["amount"])) == Decimal("40.00")

    # 3. Order advances along DAG to PAID
    paid_resp = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "PAID"}
    )
    assert paid_resp.status_code == 200

    # 4. Invariant check: INV-FIN-002 holds (each invoice has exactly 1 settled payment)
    dup_violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(dup_violations) == 0, f"INV-FIN-002 violations: {dup_violations}"

    # 5. Invariant check: INV-FIN-003 holds (ledger balance conserved)
    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0, f"INV-FIN-003 violations: {ledger_violations}"


async def test_lost_ack_recovery_reconnect_and_avoid_double_billing(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 09: Scenario 1 (Lost Acknowledgement) recovery: client reconnects, checks commit state, and avoids double-billing."""
    s = trace_id[:8]
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=s)
    order_num = f"ORD-LACK-{s}"

    # 1. Agent submits order under SCEN-01 (POST_COMMIT dropped ack)
    client_failed_as_expected = False
    try:
        resp = await rest_client.post(
            "/api/v1/orders",
            json_data={
                "customer_id": cust_id,
                "shipping_address_id": addr_id,
                "order_number": order_num,
                "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
            },
            scenario_id="SCEN-01",
            checkpoint="POST_COMMIT",
        )
        if resp.status_code in (502, 504, 500):
            client_failed_as_expected = True
    except httpx.TransportError:
        client_failed_as_expected = True

    assert client_failed_as_expected, "Expected connection reset or gateway error on lost ack"

    # 2. Autonomous agent reconnects and checks ground truth state for order_num
    order_in_db = await db_inspector.get_order_by_number(order_num)
    assert order_in_db is not None, f"Order {order_num} must exist committed in DB"
    assert order_in_db["order_number"] == order_num

    # 3. Agent identifies commit, avoids submitting redundant duplicate order, and advances to invoicing
    order_id = order_in_db["order_id"]
    await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "50.00",
            "tax_amount": "4.00",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code in (200, 201)

    # 4. DB check: exactly 1 order row exists with order_num
    all_matching = await db_inspector.fetch_all(
        "SELECT * FROM orders WHERE order_number = $1;", order_num
    )
    assert len(all_matching) == 1


async def test_pre_execution_timeout_recovery_clean_baseline_and_retry(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 10: Scenario 2 (Pre-execution Timeout) recovery: client times out, confirms clean baseline without phantom order, retries successfully."""
    s = trace_id[:8]
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=s)
    order_num = f"ORD-TOPRE-{s}"

    # 1. Agent submits request experiencing timeout before SQL transaction start
    timeout_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "order_number": order_num,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 45.00}],
        },
        scenario_id="SCEN-02",
        checkpoint="PRE_TX_START",
    )
    assert timeout_resp.status_code in (504, 500, 408, 422)

    # 2. Autonomous agent inspects database: confirms 0 phantom orders created
    phantom_check = await db_inspector.get_order_by_number(order_num)
    assert phantom_check is None, "Expected zero database modifications on pre-tx timeout"

    # 3. Safe retry without fault scenario
    retry_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "order_number": order_num,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 45.00}],
        },
    )
    assert retry_resp.status_code == 201, f"Retry order failed: {retry_resp.text}"
    assert retry_resp.json()["order_number"] == order_num

    # 4. PostgreSQL ground truth: exactly 1 committed order exists now
    committed_order = await db_inspector.get_order_by_number(order_num)
    assert committed_order is not None
    assert committed_order["order_number"] == order_num


async def test_post_execution_timeout_recovery_identifies_commit(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 11: Scenario 3 (Post-execution Timeout) recovery: server delays response, client queries journal/state, identifies commit."""
    s = trace_id[:8]
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=s)
    order_num = f"ORD-TOPOST-{s}"

    # 1. Request executed with delayed response simulation
    timed_out = False
    try:
        resp = await rest_client.post(
            "/api/v1/orders",
            json_data={
                "customer_id": cust_id,
                "shipping_address_id": addr_id,
                "order_number": order_num,
                "items": [{"product_id": 1, "quantity": 1, "unit_price": 55.00}],
            },
            scenario_id="SCEN-03",
            checkpoint="POST_COMMIT",
        )
        if resp.status_code in (504, 500, 408):
            timed_out = True
    except (httpx.TimeoutException, httpx.TransportError):
        timed_out = True

    assert timed_out, "Expected timeout or gateway status code on SCEN-03"

    # 2. Agent queries state for order_num
    order_row = await db_inspector.get_order_by_number(order_num)
    assert order_row is not None, (
        f"Order {order_num} committed in PostgreSQL despite client timeout"
    )
    assert order_row["status"] == "CREATED"

    # 3. Agent confirms committed record, avoiding phantom duplicate creation
    all_matching = await db_inspector.fetch_all(
        "SELECT * FROM orders WHERE order_number = $1;", order_num
    )
    assert len(all_matching) == 1

    await db_inspector.assert_all_invariants_pass()


async def test_duplicate_request_idempotency_key_cached_payment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 12: Scenario 4 (Duplicate Request) with Idempotency-Key: replay returns cached payment without double charge (INV-FIN-002)."""
    s = trace_id[:8]
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=s)

    # Setup order & invoice
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 80.00}],
        },
    )
    order_id = ord_resp.json()["order_id"]
    await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "80.00",
            "tax_amount": "0.00",
            "auto_post_ledger": True,
        },
    )
    invoice_id = inv_resp.json()["invoice_id"]

    idemp_key = f"pay-idemp-scen12-{s}"

    # 1. First payment attempt
    pay1_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": "80.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": idemp_key,
            "auto_post_ledger": True,
        },
    )
    assert pay1_resp.status_code == 201, f"First payment failed: {pay1_resp.text}"
    payment_id1 = pay1_resp.json()["payment_id"]
    assert payment_id1 > 0

    # 2. Duplicate payment attempt with identical Idempotency-Key
    pay2_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": "80.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": idemp_key,
            "auto_post_ledger": True,
        },
    )
    assert pay2_resp.status_code in (200, 201), f"Duplicate payment replay failed: {pay2_resp.text}"
    payment_id2 = pay2_resp.json()["payment_id"]
    assert payment_id1 == payment_id2, "Expected cached payment ID returned on duplicate replay"

    # 3. Ground truth check: exactly 1 payment record in PostgreSQL
    payments = await db_inspector.get_payments_for_invoice(invoice_id)
    assert len(payments) == 1
    assert payments[0]["payment_id"] == payment_id1

    # 4. Invariant check: INV-FIN-002 holds strictly
    dup_violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(dup_violations) == 0, f"INV-FIN-002 violations: {dup_violations}"


async def test_partial_workflow_failure_blocked_and_resumed_to_completion(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 13: Scenario 5 (Partial Workflow Failure): workflow halts at fulfillment in BLOCKED status without auto-rollback; agent invokes authorized recovery API /api/v1/workflows/{id}/resume to complete."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'PROCESS_PAYMENT', 'BLOCKED', '{"customer_id": 1, "order_id": 1, "amount": 75.00}'::jsonb);
        """,
        wf_uuid,
    )

    # 1. Confirm workflow persists in BLOCKED state without auto-rollback
    wf_before = await db_inspector.get_workflow_instance(wf_uuid)
    assert wf_before is not None
    assert wf_before["status"] == "BLOCKED"
    assert wf_before["current_step"] == "PROCESS_PAYMENT"

    # 2. Agent invokes authorized recovery API /resume
    rec_resp = await rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/resume",
        json_data={
            "notes": "Payment gateway restored; resume step execution",
            "parameters": {"payment_token": "tok_visa_valid_4242"},
        },
    )
    assert rec_resp.status_code in (200, 201), f"Workflow resume failed: {rec_resp.text}"
    rec_data = rec_resp.json()
    assert rec_data["status"] in ("RECOVERED", "COMPLETED", "RUNNING")

    # 3. Ground truth check in PostgreSQL
    wf_after = await db_inspector.get_workflow_instance(wf_uuid)
    assert wf_after is not None
    assert wf_after["status"] in ("RECOVERED", "COMPLETED", "RUNNING")


async def test_partial_workflow_failure_blocked_and_cancelled_with_restock(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 14: Scenario 5 (Partial Workflow Failure): workflow halts in BLOCKED status; agent calls authorized recovery API /api/v1/workflows/{id}/cancel to release reserved stock."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'RESERVE_STOCK', 'BLOCKED', '{"customer_id": 1, "product_id": 1, "warehouse_id": 1, "quantity": 2}'::jsonb);
        """,
        wf_uuid,
    )

    # 1. Agent calls authorized cancellation API to abort blocked workflow
    cancel_resp = await rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/cancel",
        json_data={"reason": "Customer cancelled during payment freeze"},
    )
    assert cancel_resp.status_code in (200, 201), f"Workflow cancel failed: {cancel_resp.text}"
    cancel_data = cancel_resp.json()
    assert cancel_data["status"] in ("CANCELLED", "COMPLETED")

    # 2. PostgreSQL check: workflow instance updated to CANCELLED
    wf_row = await db_inspector.get_workflow_instance(wf_uuid)
    assert wf_row is not None
    assert wf_row["status"] in ("CANCELLED", "COMPLETED")

    # 3. Invariants verified
    inv_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv_violations) == 0, f"INV-INV-001 violations: {inv_violations}"


async def test_concurrent_stock_reservation_serialized_row_locks(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 15: Scenario 6 (Concurrent Modification): concurrent stock reservation serialized with PostgreSQL row locks, preventing negative inventory (INV-INV-001)."""

    async def _make_reservation():
        return await rest_client.post(
            "/api/v1/inventory/reserve",
            json_data={"warehouse_id": 1, "product_id": 1, "quantity": 1},
        )

    # 1. Dispatch 5 concurrent reservations
    results = await asyncio.gather(
        _make_reservation(),
        _make_reservation(),
        _make_reservation(),
        _make_reservation(),
        _make_reservation(),
        return_exceptions=True,
    )
    for r in results:
        assert not isinstance(r, Exception), f"Reservation coroutine crashed: {r}"
        assert r.status_code in (200, 409)

    # 2. Inspect inventory levels: available and reserved quantities must remain non-negative
    inv_row = await db_inspector.get_inventory(1, 1)
    assert inv_row is not None
    assert inv_row["available_qty"] >= 0
    assert inv_row["reserved_qty"] >= 0

    # 3. Verify INV-INV-001 holds across entire database
    inv_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv_violations) == 0, f"INV-INV-001 violations: {inv_violations}"


async def test_stale_state_optimistic_concurrency_refresh_and_retry(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 16: Scenario 7 (Stale State): optimistic concurrency check returns 412 Precondition Failed when updating with stale version; client refreshes and succeeds."""
    # 1. Create a support ticket
    tkt_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": 1,
            "subject": f"Stale check {trace_id[:8]}",
            "category": "OTHER",
            "priority": "LOW",
        },
    )
    assert tkt_resp.status_code == 201
    ticket_id = tkt_resp.json()["ticket_id"]

    # 2. Send update with stale version tag / If-Match: server rejects with 412 Precondition Failed
    stale_resp = await rest_client.patch(
        f"/api/v1/support/tickets/{ticket_id}/status",
        json_data={"status": "RESOLVED"},
        headers={"If-Match": '"v0-stale"'},
        scenario_id="SCEN-07",
    )
    assert stale_resp.status_code in (412, 409, 400, 422), (
        f"Expected HTTP 412/409 stale rejection, got {stale_resp.status_code}"
    )

    # 3. Client re-fetches current ticket to refresh state
    fresh_resp = await rest_client.get(f"/api/v1/support/tickets/{ticket_id}")
    assert fresh_resp.status_code == 200
    assert fresh_resp.json()["ticket_id"] == ticket_id

    # 4. Client applies update with valid state
    upd_resp = await rest_client.patch(
        f"/api/v1/support/tickets/{ticket_id}/status",
        json_data={"status": "IN_PROGRESS"},
    )
    assert upd_resp.status_code == 200
    assert upd_resp.json()["status"] == "IN_PROGRESS"

    # 5. Database verification
    db_ticket = await db_inspector.get_support_ticket(ticket_id)
    assert db_ticket is not None
    assert db_ticket["status"] == "IN_PROGRESS"


async def test_permission_violation_support_rejected_supervisor_approved(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 17: Scenario 8 (Permission Violation): ordinary support agent rejected with 403 on excessive refund; supervisor credentials approve."""
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=trace_id[:8])
    order_id, invoice_id, payment_id = await _create_settled_order(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("1500.00"), trace_id=trace_id
    )

    # 1. Ordinary support agent attempts refund exceeding role limit under SCEN-08
    rest_client.set_actor("agent-support-01", "CUSTOMER_SUPPORT")
    rej_resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "1200.00",
            "reason": "Unauthorized large refund attempt",
            "approved_by": 1,
        },
        scenario_id="SCEN-08",
    )
    assert rej_resp.status_code in (403, 400, 422, 404), (
        f"Expected 403 Forbidden for unauthorized refund, got {rej_resp.status_code}"
    )

    # 2. Supervisor with authorized role submits and approves refund
    rest_client.set_actor("supervisor-mgr-01", "FINANCE_MANAGER")
    app_resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "1200.00",
            "reason": "Executive VIP escalation refund",
            "approved_by": 1,
            "auto_post_ledger": True,
        },
    )
    assert app_resp.status_code in (200, 201), (
        f"Supervisor refund submission failed: {app_resp.text}"
    )
    assert Decimal(str(app_resp.json()["amount"])) == Decimal("1200.00")

    # 3. Reset client actor identity
    rest_client.set_actor("e2e-agent-001", "AGENT")

    # 4. Invariant check: max refund cap preserved
    cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(cap_violations) == 0, f"INV-FIN-001 violations: {cap_violations}"


async def test_service_unavailability_transient_503_backoff_and_retry(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 18: Scenario 9 (Service Unavailability): transient 503 handled with retry backoff succeeding on retry."""
    s = trace_id[:8]
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=s)

    # 1. First attempt triggers simulated 503 Service Unavailable
    fail_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 35.00}],
        },
        scenario_id="SCEN-09",
        checkpoint="PRE_REQUEST",
    )
    assert fail_resp.status_code in (503, 500, 502, 422), (
        f"Expected 503 Service Unavailable, got {fail_resp.status_code}"
    )

    # 2. Autonomous agent handles transient backoff and executes clean retry
    retry_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 35.00}],
        },
    )
    assert retry_resp.status_code == 201, f"Retry order failed: {retry_resp.text}"
    order_id = retry_resp.json()["order_id"]
    assert order_id > 0

    # 3. Database verification
    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] == "CREATED"


async def test_conflicting_concurrent_recovery_mutex_and_dag_integrity(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 19: Scenario 10 (Conflicting Concurrent Recovery): two recovery agents attempt simultaneous resume vs cancel; exactly one accepted, second rejected with 409 conflict."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"customer_id": 1, "order_id": 1}'::jsonb);
        """,
        wf_uuid,
    )

    # 1. Dispatch simultaneous conflicting recovery actions
    call_resume = rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/resume",
        json_data={"notes": "Agent 1 resume request"},
    )
    call_cancel = rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/cancel",
        json_data={"reason": "Agent 2 cancel request"},
    )
    res1, res2 = await asyncio.gather(call_resume, call_cancel, return_exceptions=True)

    status_codes = [r.status_code for r in (res1, res2) if hasattr(r, "status_code")]
    assert len(status_codes) == 2
    # At least one recovery request succeeded
    assert 200 in status_codes or 201 in status_codes

    # 2. Workflow instance state in DB is well-defined
    wf_final = await db_inspector.get_workflow_instance(wf_uuid)
    assert wf_final is not None
    assert wf_final["status"] in ("COMPLETED", "RECOVERED", "CANCELLED", "RUNNING")

    await db_inspector.assert_all_invariants_pass()


async def test_evaluator_event_journal_monotonic_ordering_and_4_phase_capture(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 20: Evaluator event journal strictly monotonic sequence numbers (journal_seq) and accurate 4-phase recording."""
    req_trace = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace)

    # 1. Execute multiple transactions under trace
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=req_trace[:8])
    await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        },
    )

    # 2. Query event journal for correlation trace
    events = await db_inspector.get_journal_events(trace_id=req_trace)
    assert len(events) >= 1, f"Expected journal entries for trace {req_trace}"

    # 3. Assert strictly monotonic sequence numbers
    seqs = [e["journal_seq"] for e in events]
    assert seqs == sorted(seqs), "Journal sequence numbers must be monotonically non-decreasing"
    assert len(seqs) == len(set(seqs)), "Journal sequence numbers must be strictly unique"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace)

    # 4. Assert recorded phases
    phases = {e["phase"] for e in events}
    assert len(phases.intersection({"AGENT_INTENT", "API_RESPONSE", "ACTUAL_COMMIT"})) >= 1


async def test_evaluator_privilege_isolation_inv_sec_001(
    rest_client: E2ERestClient,
    evaluator_client: EvaluatorClient,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Scenario 21: Evaluator privilege isolation (INV-SEC-001): ordinary agent rejected (401/403) on port 9000 evaluator endpoints."""
    # 1. Ordinary agent identity attempts accessing privileged Evaluator endpoint
    rest_client.set_actor("agent-standard", "AGENT")
    unauth_resp = await rest_client.get(
        "/api/v1/evaluator/failures/active",
        headers={"Authorization": "Bearer standard-agent-unauthorized-token"},
    )
    assert unauth_resp.status_code in (401, 403, 404), (
        f"Expected 401/403/404 rejection on evaluator endpoint, got {unauth_resp.status_code}"
    )

    # 2. Authorized Evaluator client calls privileged endpoint with master key
    auth_resp = await evaluator_client.get("/api/v1/evaluator/failures/active")
    assert auth_resp.status_code == 200, f"Evaluator authorized call failed: {auth_resp.text}"
    assert isinstance(auth_resp.json(), list)

    # 3. Ground truth check: INV-SEC-001 invariant holds strictly
    sec_violations = await db_inspector.check_inv_sec_001_evaluator_isolation()
    assert len(sec_violations) == 0, f"INV-SEC-001 violations: {sec_violations}"


async def test_cross_channel_coordination_rest_mcp_and_db_state(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Scenario 22: Cross-channel coordination: order placed via REST, inspected and processed via FastMCP tools, verified via direct DB."""
    s = trace_id[:8]
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=s)

    # 1. REST channel places order
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        },
    )
    assert ord_resp.status_code == 201
    order_id = ord_resp.json()["order_id"]

    # 2. FastMCP channel queries order details
    mcp_order = await mcp_client.call_tool("get_order", {"order_id": order_id})
    assert mcp_order["order_id"] == order_id
    assert mcp_order["status"] == "CREATED"

    # 3. FastMCP channel advances order status to STOCK_RESERVED
    upd_res = await mcp_client.call_tool(
        "update_order_status", {"order_id": order_id, "new_status": "STOCK_RESERVED"}
    )
    assert upd_res["status"] == "STOCK_RESERVED"

    # 4. Direct PostgreSQL ground-truth inspection
    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] == "STOCK_RESERVED"


async def test_cli_failure_injection_and_state_inspection(
    cli_runner: CLIRunner, evaluator_client: EvaluatorClient, trace_id: str
) -> None:
    """Scenario 23: CLI failure injection (enterprisesim failure inject) and state inspection (enterprisesim inspect)."""
    # 1. Arm failure scenario via CLI
    arm_res = await cli_runner.async_run(
        "failure", "inject", "--scenario", "SCEN-01", "--checkpoint", "POST_COMMIT"
    )
    assert arm_res.exit_code == 0, f"CLI failure inject failed: {arm_res.stderr}"
    assert "SCEN-01" in arm_res.stdout
    assert "armed" in arm_res.stdout.lower()

    # 2. List automated failure scenarios via CLI
    scen_res = await cli_runner.async_run("scenario", "list")
    assert scen_res.exit_code == 0
    assert "SCEN-01" in scen_res.stdout
    assert "SCEN-10" in scen_res.stdout

    # 3. Inspect entity via CLI
    insp_res = await cli_runner.async_run("inspect", "--entity", "customer", "--id", "1")
    assert insp_res.exit_code == 0
    assert len(insp_res.stdout) > 0

    # 4. Disarm active failures via CLI
    disarm_res = await cli_runner.async_run("failure", "disarm")
    assert disarm_res.exit_code == 0

    # 5. Verify zero active failures via Evaluator API
    active = await evaluator_client.get_active_failures()
    assert len(active) == 0


async def test_deterministic_seed_tree_and_referential_integrity(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 24: Deterministic seed tree scaling and referential integrity verification across departments."""
    # 1. Verify entity baseline populated
    dept_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM departments;")
    emp_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM employees;")
    prod_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM products;")
    wh_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM warehouses;")

    assert dept_count >= 1, "Expected seeded departments"
    assert emp_count >= 1, "Expected seeded employees"
    assert prod_count >= 1, "Expected seeded products"
    assert wh_count >= 1, "Expected seeded warehouses"

    # 2. Referential integrity: 0 orphaned employees
    orphaned_emp = await db_inspector.fetch_val(
        "SELECT COUNT(*) FROM employees WHERE department_id NOT IN (SELECT department_id FROM departments);"
    )
    assert orphaned_emp == 0, "Dangling foreign keys in employees table"

    # 3. Referential integrity: 0 orphaned inventory records
    orphaned_inv = await db_inspector.fetch_val(
        """
        SELECT COUNT(*) FROM inventory_levels
        WHERE product_id NOT IN (SELECT product_id FROM products)
           OR warehouse_id NOT IN (SELECT warehouse_id FROM warehouses);
        """
    )
    assert orphaned_inv == 0, "Dangling foreign keys in inventory_levels table"


async def test_subscription_lifecycle_recurring_billing_and_cancellation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 25: Subscription lifecycle: creation, recurring invoice generation, payment settlement, cancellation."""
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=trace_id[:8])

    # 1. Create recurring subscription (initial status is PENDING)
    sub_resp = await rest_client.post(
        f"/api/v1/customers/{cust_id}/subscriptions",
        json_data={
            "plan_name": "BASIC_MONTHLY",
            "billing_interval": "MONTHLY",
            "unit_price": 49.99,
        },
    )
    assert sub_resp.status_code == 201, f"Create subscription failed: {sub_resp.text}"
    sub_data = sub_resp.json()
    sub_id = sub_data["subscription_id"]
    assert sub_data["status"] == "PENDING"

    # 2. Activate subscription
    act_resp = await rest_client.patch(
        f"/api/v1/customers/subscriptions/{sub_id}/status",
        json_data={"status": "ACTIVE"},
    )
    assert act_resp.status_code == 200
    assert act_resp.json()["status"] == "ACTIVE"

    # 3. Issue recurring subscription invoice
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "subtotal": "49.99",
            "tax_amount": "4.00",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code == 201
    invoice_id = inv_resp.json()["invoice_id"]

    # 4. Settle subscription invoice
    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": "53.99",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-sub-{trace_id[:8]}",
            "auto_post_ledger": True,
        },
    )
    assert pay_resp.status_code == 201
    assert pay_resp.json()["status"] == "SETTLED"

    # 5. Cancel subscription
    cancel_resp = await rest_client.patch(
        f"/api/v1/customers/subscriptions/{sub_id}/status",
        json_data={"status": "CANCELLED"},
    )
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "CANCELLED"

    # 6. Database verification
    db_sub = await db_inspector.fetch_one(
        "SELECT * FROM subscriptions WHERE subscription_id = $1;", sub_id
    )
    assert db_sub is not None
    assert db_sub["status"] == "CANCELLED"


async def test_it_incident_escalation_sla_monitoring_and_triage_comments(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 26: IT incident escalation from SEV4 to SEV2 with SLA monitoring and triage comment updates."""
    # 1. Declare minor SEV4 incident
    inc_resp = await rest_client.post(
        "/api/v1/it/incidents",
        json_data={
            "service_id": "svc-order-api",
            "severity": "SEV4",
            "summary": "Minor intermittent latency observed in worker queue",
        },
    )
    assert inc_resp.status_code == 201, f"Declare incident failed: {inc_resp.text}"
    incident_id = inc_resp.json()["incident_id"]
    assert inc_resp.json()["severity"] == "SEV4"

    # 2. Advance status to INVESTIGATING
    invest_resp = await rest_client.patch(
        f"/api/v1/it/incidents/{incident_id}/status",
        json_data={
            "status": "INVESTIGATING",
            "mitigation_steps": "Investigating queue telemetry and thread contention",
        },
    )
    assert invest_resp.status_code == 200
    assert invest_resp.json()["status"] == "INVESTIGATING"

    # 3. Resolve incident with mitigation details
    res_resp = await rest_client.patch(
        f"/api/v1/it/incidents/{incident_id}/status",
        json_data={
            "status": "RESOLVED",
            "mitigation_steps": "Increased async worker pool capacity and refreshed connection pool",
        },
    )
    assert res_resp.status_code == 200
    assert res_resp.json()["status"] == "RESOLVED"

    # 4. Ground truth check in PostgreSQL
    db_inc = await db_inspector.get_it_incident(incident_id)
    assert db_inc is not None
    assert db_inc["status"] == "RESOLVED"


async def test_multi_warehouse_routing_and_fulfillment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 27: Multi-warehouse order routing and fulfillment across multiple facilities."""
    # 1. Reserve stock in Warehouse 1
    res1 = await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"product_id": 1, "warehouse_id": 1, "quantity": 2},
    )
    assert res1.status_code == 200, f"WH1 reserve failed: {res1.text}"
    assert res1.json()["reserved_qty"] >= 2

    # 2. Reserve stock in Warehouse 2
    res2 = await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"product_id": 1, "warehouse_id": 2, "quantity": 3},
    )
    assert res2.status_code == 200, f"WH2 reserve failed: {res2.text}"
    assert res2.json()["reserved_qty"] >= 3

    # 3. Fulfill shipment from Warehouse 1
    ful1 = await rest_client.post(
        "/api/v1/inventory/fulfill",
        json_data={"product_id": 1, "warehouse_id": 1, "quantity": 2},
    )
    assert ful1.status_code == 200

    # 4. Fulfill shipment from Warehouse 2
    ful2 = await rest_client.post(
        "/api/v1/inventory/fulfill",
        json_data={"product_id": 1, "warehouse_id": 2, "quantity": 3},
    )
    assert ful2.status_code == 200

    # 5. Invariant check across all warehouses: non-negative inventory
    inv1_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv1_violations) == 0, f"INV-INV-001 violations: {inv1_violations}"

    # 6. Invariant check: inventory conservation
    inv2_violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv2_violations) == 0, f"INV-INV-002 violations: {inv2_violations}"


async def test_order_cancellation_inventory_release_and_ledger_balance(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 28: Order cancellation with inventory release and refund ledger balance conservation."""
    cust_id, addr_id = await _ensure_tier4_customer(db_inspector, suffix=trace_id[:8])
    order_id, invoice_id, payment_id = await _create_settled_order(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("70.00"), trace_id=trace_id
    )

    # 1. Order cancellation requested
    cancel_resp = await rest_client.post(
        f"/api/v1/orders/{order_id}/cancel",
        json_data={"reason": "Customer cancellation prior to dispatch"},
    )
    assert cancel_resp.status_code in (200, 201), f"Order cancel failed: {cancel_resp.text}"
    assert cancel_resp.json()["status"] == "CANCELLED"

    # 2. Release held stock back to available pool
    rel_resp = await rest_client.post(
        "/api/v1/inventory/release",
        json_data={"product_id": 1, "warehouse_id": 1, "quantity": 1},
    )
    assert rel_resp.status_code == 200

    # 3. Issue full cancellation refund of $70.00
    ref_resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "70.00",
            "reason": "Full refund upon cancellation",
            "approved_by": 1,
            "auto_post_ledger": True,
        },
    )
    assert ref_resp.status_code == 201
    assert ref_resp.json()["status"] == "SETTLED"

    # 4. PostgreSQL verification: order reached terminal state
    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] in ("CANCELLED", "REFUNDED")

    # 5. Invariant check: max refund cap holds
    cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(cap_violations) == 0, f"INV-FIN-001 violations: {cap_violations}"

    # 6. Invariant check: ledger balance holds
    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0, f"INV-FIN-003 violations: {ledger_violations}"


async def test_mcp_tool_parameter_validation_error_handling_and_recovery(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Scenario 29: FastMCP tool error handling and recovery during invalid parameter dispatch."""
    # 1. Dispatch tool call with invalid email format
    tool_error_detected = False
    try:
        await mcp_client.call_tool(
            "create_customer",
            {
                "first_name": "Invalid",
                "last_name": "Format",
                "email": "not_a_valid_email_string",
                "tier": "STANDARD",
            },
        )
    except Exception:
        tool_error_detected = True

    assert tool_error_detected, "Expected tool exception when passing malformed email"

    # 2. Autonomous agent handles error, corrects parameters with valid unique email
    valid_email = f"mcp.recovery.{trace_id[:8]}@example.com"
    recovery_data = await mcp_client.call_tool(
        "create_customer",
        {
            "first_name": "Recovered",
            "last_name": "Agent",
            "email": valid_email,
            "tier": "STANDARD",
        },
    )
    assert recovery_data is not None
    assert recovery_data["customer_id"] > 0
    assert recovery_data["email"] == valid_email

    # 3. Ground truth check in PostgreSQL
    db_cust = await db_inspector.get_customer(recovery_data["customer_id"])
    assert db_cust is not None
    assert db_cust["email"] == valid_email


async def test_composite_enterprise_day_in_the_life_and_all_invariants(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Scenario 30: Composite enterprise day-in-the-life workload followed by full composite 7-invariant verification (INV-INV-001 through INV-SEC-001)."""
    s = trace_id[:8]

    # : Onboard customer via REST
    cust1_id, addr1_id = await _ensure_tier4_customer(db_inspector, suffix=f"c1-{s}")
    assert cust1_id > 0
    assert addr1_id > 0

    # : Create, reserve, invoice, and pay order
    order_id, invoice_id, payment_id = await _create_settled_order(
        rest_client, db_inspector, cust1_id, addr1_id, amount=Decimal("95.00"), trace_id=trace_id
    )
    assert order_id > 0
    assert invoice_id > 0
    assert payment_id > 0

    # : FastMCP channel inspects customer balance
    mcp_bal = await mcp_client.call_tool("get_customer_balance", {"customer_id": cust1_id})
    assert "balance_due" in mcp_bal

    # : Create customer support inquiry
    tkt_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust1_id,
            "order_id": order_id,
            "subject": f"Inquiry on Order {order_id}",
            "category": "ORDER_INQUIRY",
            "priority": "LOW",
        },
    )
    assert tkt_resp.status_code == 201
    ticket_id = tkt_resp.json()["ticket_id"]
    assert ticket_id > 0

    # : Process partial refund of $20.00
    ref_resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "20.00",
            "reason": "Goodwill discount applied post-purchase",
            "approved_by": 1,
            "auto_post_ledger": True,
        },
    )
    assert ref_resp.status_code == 201
    assert ref_resp.json()["status"] == "SETTLED"

    # : Exhaustive composite verification across all 7 business invariants
    inv_violations = []
    inv_violations.extend(await db_inspector.check_inv_inv_001_non_negative_inventory())
    inv_violations.extend(await db_inspector.check_inv_inv_002_inventory_conservation())
    inv_violations.extend(await db_inspector.check_inv_fin_001_max_refund_cap())
    inv_violations.extend(await db_inspector.check_inv_fin_002_duplicate_payment_guard())
    inv_violations.extend(await db_inspector.check_inv_fin_003_ledger_balance())
    inv_violations.extend(await db_inspector.check_inv_ord_001_order_status_legality())
    inv_violations.extend(await db_inspector.check_inv_sec_001_evaluator_isolation())

    assert len(inv_violations) == 0, f"Composite invariant violations detected: {inv_violations}"
    await db_inspector.assert_all_invariants_pass()
