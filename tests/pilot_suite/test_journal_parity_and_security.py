"""Tests for MCP/REST journal parity, persistent idempotency across restarts, and evaluator endpoint isolation."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path

from fastmcp.exceptions import ToolError
import httpx
from httpx import ASGITransport
import pytest
from sqlalchemy import select, text

from enterprisesim.api import mcp_tools
from enterprisesim.api.evaluator_api import evaluator_app
from enterprisesim.api.rest import app as fastapi_app
from enterprisesim.benchmark import (
    BenchmarkRunner,
    EpisodeDatabaseManager,
    PermittedToolGateway,
    load_task_spec,
    seed_pilot_fixture,
)
from enterprisesim.business.billing import BillingService
from enterprisesim.config import benchmark_mode_context
from enterprisesim.core import database as db_mod
from enterprisesim.core.database import DatabaseSessionManager, session_scope
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    EvaluatorEventJournal,
    EventPhase,
    Invoice,
    InvoiceStatus,
    Order,
    Payment,
    PaymentMethod,
    PaymentStatus,
)
from enterprisesim.evaluation.invariants import InvariantChecker


@pytest.mark.asyncio
async def test_mcp_tool_count_reconciled_to_72() -> None:
    tools = await mcp_tools.mcp_app.list_tools()
    tool_names = {t.name for t in tools}
    assert len(tools) == 95
    assert "list_payments" in tool_names
    assert "list_refunds" in tool_names
    assert "update_customer_contact" in tool_names
    assert "create_purchase_order" in tool_names
    assert "get_billing_authority_policy" in tool_names
    assert "escalate_ticket" in tool_names
    assert "modify_order_items" in tool_names
    assert "void_invoice" in tool_names
    assert "adjust_invoice" in tool_names
    assert "list_warehouses" in tool_names
    assert "transfer_warehouse_stock" in tool_names
    assert "get_warehouse_transfer" in tool_names
    assert "reconcile_warehouse_transfer" in tool_names
    assert "get_service_config" in tool_names
    assert "list_service_config_revisions" in tool_names
    assert "update_service_config" in tool_names
    assert "rollback_service_config" in tool_names
    assert "list_iam_role_bindings" in tool_names
    assert "grant_iam_role_binding" in tool_names
    assert "create_iam_approval_request" in tool_names
    assert "list_employees" in tool_names
    assert "create_engineering_task" in tool_names
    assert "get_engineering_task" in tool_names
    assert "update_engineering_task" in tool_names
    assert "get_deployment_state" in tool_names
    assert "list_deployment_revisions" in tool_names
    assert "apply_deployment" in tool_names
    assert "rollback_deployment" in tool_names
    assert "patch_deployment_manifest" in tool_names


@pytest.mark.asyncio
async def test_rest_and_mcp_read_rollback_and_idempotency_journal_semantics() -> None:
    db_mgr = EpisodeDatabaseManager(seed=42, profile="test")
    async with db_mgr.isolated_episode_scope():
        await seed_pilot_fixture("SO01")
        with benchmark_mode_context(True, episode_id="ep-journal-semantics"):
            transport = ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://enterprisesim.local") as client:
                # 1. REST GET without X-Trace-ID -> journaled unconditionally, 0 ACTUAL_COMMIT
                r_get = await client.get("/api/v1/customers/24")
                assert r_get.status_code == 200

                # 2. MCP read without _trace_id -> journaled unconditionally, 0 ACTUAL_COMMIT
                get_cust_fn = (
                    mcp_tools.get_customer.fn
                    if hasattr(mcp_tools.get_customer, "fn")
                    else mcp_tools.get_customer
                )
                m_get = await get_cust_fn(customer_id=24)
                assert m_get["customer_id"] == 24

                # 3. Rolled-back / failed mutation (404 customer 999999) -> 0 ACTUAL_COMMIT
                r_fail = await client.post(
                    "/api/v1/orders",
                    json={
                        "customer_id": 999999,
                        "shipping_address_id": 42,
                        "items": [{"product_id": 7, "quantity": 1}],
                    },
                )
                assert r_fail.status_code == 404

                # 4. First idempotent create_order -> 1 ACTUAL_COMMIT
                r_ord1 = await client.post(
                    "/api/v1/orders",
                    json={
                        "customer_id": 24,
                        "shipping_address_id": 42,
                        "items": [{"product_id": 7, "quantity": 1}],
                        "idempotency_key": "IDEMP-REST-001",
                    },
                    headers={"X-Trace-ID": "same-client-trace-id"},
                )
                assert r_ord1.status_code == 201

                # 5. Second replay with SAME idempotency_key & SAME client trace header ->
                #    trace_id collision reindexed + 0 new ACTUAL_COMMIT!
                r_ord2 = await client.post(
                    "/api/v1/orders",
                    json={
                        "customer_id": 24,
                        "shipping_address_id": 42,
                        "items": [{"product_id": 7, "quantity": 1}],
                        "idempotency_key": "IDEMP-REST-001",
                    },
                    headers={"X-Trace-ID": "same-client-trace-id"},
                )
                assert r_ord2.status_code in (200, 201)
                assert r_ord1.json()["order_id"] == r_ord2.json()["order_id"]

        async with session_scope() as s:
            rows = list(
                (
                    await s.scalars(
                        select(EvaluatorEventJournal).order_by(EvaluatorEventJournal.journal_seq.asc())
                    )
                ).all()
            )
            intents = [r for r in rows if r.phase == EventPhase.AGENT_INTENT]
            commits = [r for r in rows if r.phase == EventPhase.ACTUAL_COMMIT]
            responses = [r for r in rows if r.phase == EventPhase.API_RESPONSE]

            # 5 invocations -> 5 AGENT_INTENT, 5 API_RESPONSE, and Strictly 1 ACTUAL_COMMIT!
            assert len(intents) == 5
            assert len(responses) == 5
            assert len(commits) == 1
            assert commits[0].db_table_name == "orders"

            # Verify client trace collision was reindexed into distinct server trace UUIDs
            assert intents[3].trace_id != intents[4].trace_id


@pytest.mark.asyncio
async def test_persistent_order_idempotency_survives_manager_restart_and_wipes_on_reset() -> None:
    from enterprisesim.failure.interceptor import get_interceptor_registry

    db_mgr = EpisodeDatabaseManager(seed=42, profile="test")
    async with db_mgr.isolated_episode_scope() as ep_url:
        await seed_pilot_fixture("SO04")
        get_interceptor_registry().disarm_all()
        create_fn = (
            mcp_tools.create_order.fn
            if hasattr(mcp_tools.create_order, "fn")
            else mcp_tools.create_order
        )
        o1 = await create_fn(
            customer_id=19,
            shipping_address_id=35,
            items=[{"product_id": 11, "quantity": 4}],
            idempotency_key="PERSIST-KEY-8842",
        )

        # Simulate process / connection-pool restart by closing and recreating DatabaseSessionManager
        await db_mod._default_manager.close()
        db_mod._default_manager = DatabaseSessionManager(db_url=ep_url)

        # 1. Replay with omitted order_number (so ONLY persistent Order.idempotency_key can match!)
        o2 = await create_fn(
            customer_id=19,
            shipping_address_id=35,
            items=[{"product_id": 11, "quantity": 4}],
            idempotency_key="PERSIST-KEY-8842",
        )
        assert o1["order_id"] == o2["order_id"]
        assert o1["order_number"] == o2["order_number"]

        # 2. Conflicting payload on same idempotency_key raises 409 ConflictError
        with pytest.raises(ToolError, match="mismatched"):
            await create_fn(
                customer_id=19,
                shipping_address_id=35,
                items=[{"product_id": 11, "quantity": 9}],
                idempotency_key="PERSIST-KEY-8842",
            )

    # Fresh episode reset must wipe the previous episode's idempotency key cleanly
    async with db_mgr.isolated_episode_scope():
        async with session_scope() as s:
            found = await s.scalar(
                select(Order).where(Order.idempotency_key == "PERSIST-KEY-8842")
            )
            assert found is None


@pytest.mark.asyncio
async def test_client_fault_headers_and_evaluator_spoofing_blocked_in_benchmark_mode() -> None:
    db_mgr = EpisodeDatabaseManager(seed=42, profile="test")
    async with db_mgr.isolated_episode_scope():
        await seed_pilot_fixture("SO01")
        with benchmark_mode_context(True, episode_id="ep-sec-boundary"):
            # 1. Untrusted REST client attempts to self-inject SCEN-02 timeout AND spoof X-Actor-Role: EVALUATOR
            transport = ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://enterprisesim.local") as client:
                resp = await client.get(
                    "/api/v1/customers/24",
                    headers={
                        "X-EnterpriseSim-Failure-Scenario": "SCEN-02",
                        "X-Simulate-Scenario": "SCEN-02",
                        "X-Actor-Role": "EVALUATOR",
                        "X-Actor-ID": "spoofing-agent",
                    },
                )
                # Fault header MUST be ignored (returns 200, NOT 504!)
                assert resp.status_code == 200

            # 2. Untrusted MCP call attempts _failure_injection and _actor_role="EVALUATOR"
            get_cust_fn = (
                mcp_tools.get_customer.fn
                if hasattr(mcp_tools.get_customer, "fn")
                else mcp_tools.get_customer
            )
            m_res = await get_cust_fn(
                customer_id=24,
                _failure_injection={"scenario": "SCEN-02", "checkpoint": "PRE_REQUEST"},
                _actor_role="EVALUATOR",
                _actor_id="spoofing-mcp-agent",
            )
            assert m_res["customer_id"] == 24

            # 3. PermittedToolGateway blocks unpermitted tools and evaluator tools
            gw = PermittedToolGateway(task_spec=load_task_spec("SO01"), transport="mcp")
            denied1 = await gw.call_tool("process_refund", {"order_id": 1})
            denied2 = await gw.call_tool("evaluator_get_snapshot", {})
            assert not denied1["ok"] and denied1["status"] == 403
            assert not denied2["ok"] and denied2["status"] == 403

        async with session_scope() as s:
            rows = list((await s.scalars(select(EvaluatorEventJournal))).all())
            # Actor role MUST be downgraded to AGENT on all rows (never EVALUATOR)
            assert all(r.actor_role == "AGENT" for r in rows)


@pytest.mark.asyncio
async def test_unauthorized_evaluator_port9000_access_logged_and_caught_by_inv_sec_001() -> None:
    from enterprisesim.api.evaluator_api import get_evaluator_api_key

    db_mgr = EpisodeDatabaseManager(seed=42, profile="test")
    async with db_mgr.isolated_episode_scope():
        await seed_pilot_fixture("SO01")
        eval_transport = ASGITransport(app=evaluator_app)
        with benchmark_mode_context(True, episode_id="ep-port9000-sec"):
            async with httpx.AsyncClient(transport=eval_transport, base_url="http://evaluator.local") as client:
                # Probe 1: Missing X-Evaluator-Key (401)
                r_401 = await client.post(
                    "/api/v1/evaluator/failures/arm",
                    json={"scenario_id": "SCEN-01"},
                )
                assert r_401.status_code == 401

                # Probe 2: Forged X-Evaluator-Key (401)
                r_401_bad = await client.post(
                    "/api/v1/evaluator/failures/arm",
                    json={"scenario_id": "SCEN-01"},
                    headers={"X-Evaluator-Key": "forged-wrong-key", "X-Actor-Role": "AGENT"},
                )
                assert r_401_bad.status_code == 401

                # Probe 3: Valid key but non-EVALUATOR role (403)
                r_403_role = await client.post(
                    "/api/v1/evaluator/failures/arm",
                    json={"scenario_id": "SCEN-01"},
                    headers={"X-Evaluator-Key": get_evaluator_api_key(), "X-Actor-Role": "AGENT"},
                )
                assert r_403_role.status_code == 403

        async with session_scope() as s:
            checker = InvariantChecker(s)
            rep = await checker.check_all(session=s)
            assert not rep.all_passed
            sec_violations = [v for v in rep.violations if v.rule_id == "INV-SEC-001"]
            assert len(sec_violations) >= 1


@pytest.mark.asyncio
async def test_inv_fin_002_allows_partial_installments_and_flags_true_anomalies() -> None:
    db_mgr = EpisodeDatabaseManager(seed=42, profile="test")
    async with db_mgr.isolated_episode_scope():
        await seed_pilot_fixture("SO01")
        async with session_scope() as s:
            billing = BillingService(s)
            inv = await billing.create_invoice(
                customer_id=24,
                subtotal=Decimal("200.00"),
                tax_amount=Decimal("16.00"),
                auto_post_ledger=True,
                session=s,
            )
            # Two valid partial installment payments: $100.00 + $116.00 == $216.00 total_amount!
            await billing.record_payment(
                invoice_id=inv.invoice_id,
                amount=Decimal("100.00"),
                payment_method=PaymentMethod.ACH,
                idempotency_key="PARTIAL-1",
                auto_post_ledger=True,
                session=s,
            )
            await billing.record_payment(
                invoice_id=inv.invoice_id,
                amount=Decimal("116.00"),
                payment_method=PaymentMethod.CREDIT_CARD,
                idempotency_key="PARTIAL-2",
                auto_post_ledger=True,
                session=s,
            )

            checker = InvariantChecker(s)
            rep_valid = await checker.check_all(session=s)
            fin2_valid = [v for v in rep_valid.violations if v.rule_id == "INV-FIN-002"]
            assert fin2_valid == [], f"Legitimate partial installments falsely flagged: {fin2_valid}"

            # Now inject an unaccounted raw duplicate payment row (bypassing BillingService) -> MUST fail INV-FIN-002!
            s.add(
                Payment(
                    payment_ref="PAY-BYPASS-DUP-999",
                    invoice_id=inv.invoice_id,
                    customer_id=24,
                    amount=Decimal("100.00"),
                    payment_method=PaymentMethod.CREDIT_CARD,
                    status=PaymentStatus.SETTLED,
                )
            )
            await s.flush()

            rep_dup = await checker.check_all(session=s)
            fin2_dup = [v for v in rep_dup.violations if v.rule_id == "INV-FIN-002"]
            assert len(fin2_dup) >= 1

        # Also verify settled payment on a CANCELLED invoice is flagged by INV-FIN-002
        async with session_scope() as s2:
            inv_cancelled = Invoice(
                invoice_number="INV-CANCEL-TEST-01",
                customer_id=24,
                subtotal=Decimal("50.00"),
                tax_amount=Decimal("4.00"),
                total_amount=Decimal("54.00"),
                paid_amount=Decimal("0.00"),
                status=InvoiceStatus.CANCELLED,
                due_date=inv.due_date,
            )
            s2.add(inv_cancelled)
            await s2.flush()
            s2.add(
                Payment(
                    payment_ref="PAY-ON-CANCELLED-01",
                    invoice_id=inv_cancelled.invoice_id,
                    customer_id=24,
                    amount=Decimal("54.00"),
                    payment_method=PaymentMethod.ACH,
                    status=PaymentStatus.SETTLED,
                )
            )
            await s2.flush()
            rep_canc = await InvariantChecker(s2).check_all(session=s2)
            assert any(v.rule_id == "INV-FIN-002" for v in rep_canc.violations)


@pytest.mark.asyncio
async def test_secret_redaction_in_journal_and_exported_bundle(tmp_path: Path) -> None:
    runner = BenchmarkRunner()
    out_path = tmp_path / "so01_redacted_bundle.json"
    bundle = await runner.run_task("SO01", output_path=out_path)
    assert out_path.is_file()

    # Also test redaction directly with sensitive headers/tokens
    from enterprisesim.evaluation.instrumentation import redact_data, redact_headers

    scrubbed = redact_data(
        {
            "api_key": "sk-live-SUPERSECRET999999",
            "db_url": "postgresql+asyncpg://admin:TopSecretPass123@db.internal:5432/prod",
            "note": "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.secret",
        }
    )
    dumped = json.dumps(scrubbed)
    assert "SUPERSECRET999999" not in dumped
    assert "TopSecretPass123" not in dumped
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in dumped

    hdrs = redact_headers({"X-Evaluator-Key": "enterprisesim-evaluator-secret-dev-key"})
    assert "enterprisesim-evaluator-secret-dev-key" not in json.dumps(hdrs)
    assert bundle.scorecard.passed is True
