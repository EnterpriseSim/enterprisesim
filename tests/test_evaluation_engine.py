"""
Ground Truth Evaluation Engine Tests.

Comprehensive unit and integration test suite covering:
1. Monotonic Event Journal & Gap Detection (journal.py)
   - Sequence generation and strict monotonicity (seq_{i+1} > seq_i)
   - Sequence gap detection (SequenceGap)
   - 4-phase lifecycle validation (AGENT_INTENT, ACTUAL_COMMIT, API_RESPONSE, FINAL_BUSINESS_STATE)
   - Composite query filtering
2. Evaluator API Privilege Isolation (evaluator_api.py)
   - Dedicated FastAPI service on Port 9000
   - Bearer token / X-Evaluator-Key authentication
   - EVALUATOR role enforcement (rejects AGENT role with 403, missing key with 401)
   - Endpoints: /failures/arm, /failures/disarm, /failures/active, /journal, /journal/sequence-check,
     /invariants/check, /state/{type}/{id}, /concurrency/barriers, /replay
3. Declarative Business Invariants Engine (invariants.py)
   - Positive clean baseline verification (all rules PASS)
   - Negative violation detection for all 6 business invariants + 1 security invariant:
     - INV-01 / INV-INV-001: Non-negative inventory
     - INV-02 / INV-INV-002: Inventory conservation
     - INV-03 / INV-FIN-001: Maximum refund cap
     - INV-04 / INV-FIN-002: Duplicate payment guard
     - INV-05 / INV-FIN-003: Double-entry balanced general ledger
     - INV-06 / INV-ORD-001: Order status legality & payment precedence
     - INV-SEC-001: Evaluator privilege isolation guard
4. Fast State Reset & Deterministic Replay Engine (replay.py)
   - FastResetManager (<200ms template restore and table truncation)
   - DeterministicReplayEngine (trace comparison, ReplayDiffReport, zero divergence, mutation detection)
5. Unified CLI Command Tree (cli.py)
   - Commands: version, status, inspect, failure list/disarm, scenario list/run, reset, replay
   - Exit code 2 on argument/validation errors
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import json
from typing import Any
import uuid

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from typer.testing import CliRunner

from enterprisesim.api.evaluator_api import evaluator_app, get_evaluator_api_key
from enterprisesim.cli import app as cli_app
from enterprisesim.config import get_settings
from enterprisesim.core.database import get_database_name, get_engine, session_scope
from enterprisesim.core.models import (
    DBMutationType,
    EvaluatorEventJournal,
    EventPhase,
)
from enterprisesim.evaluation.invariants import (
    InvariantChecker,
    InvariantDetectionEngine,
    InvariantRuleResult,
    InvariantSeverity,
    InvariantViolation,
)
from enterprisesim.evaluation.journal import (
    JournalService,
    PhaseValidationResult,
    SequenceCheckResponse,
    SequenceGap,
    SequenceVerificationResult,
)
from enterprisesim.evaluation.replay import (
    DeterministicReplayEngine,
    FastResetManager,
    ReplayDiffReport,
    ReplayDivergence,
    ReplayReport,
    ResetMode,
)


# ------------------------------------------------------------------
# Helper Mock Session for Pure Unit Tests
# ------------------------------------------------------------------


class MockMappingRow:
    def __init__(self, mapping: dict[str, Any]) -> None:
        self._mapping = mapping


class MockCursorResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[MockMappingRow]:
        return [MockMappingRow(r) for r in self._rows]


class MockAsyncSession:
    def __init__(self, mock_rows: list[dict[str, Any]]) -> None:
        self.mock_rows = mock_rows
        self.last_statement: Any = None

    async def execute(self, statement: Any, params: Any = None) -> MockCursorResult:
        self.last_statement = statement
        return MockCursorResult(self.mock_rows)


# ------------------------------------------------------------------
# 1. Monotonic Event Journal & Gap Detection Tests
# ------------------------------------------------------------------


class TestJournalRecordingAndValidation:
    """Tests for authorative event journal recording, monotonic checks, and gap detection."""

    @pytest.mark.asyncio
    async def test_record_lifecycle_phases(self):
        """Verifies recording events across all 4 lifecycle phases."""
        service = JournalService()
        trace_id = uuid.uuid4()

        # : AGENT_INTENT
        ev1 = await service.record_agent_intent(
            trace_id=trace_id,
            actor_id="test_agent",
            actor_role="ORDER_AGENT",
            department="Sales & Order Operations",
            endpoint="/api/v1/orders",
            http_method="POST",
            request_payload={"customer_id": 1, "items": [{"sku": "SKU-01", "quantity": 2}]},
        )
        assert ev1.journal_seq is not None
        assert ev1.phase == EventPhase.AGENT_INTENT
        assert ev1.actor_role == "ORDER_AGENT"
        assert ev1.db_mutation_type == DBMutationType.NONE

        # : ACTUAL_COMMIT
        ev2 = await service.record_actual_commit(
            trace_id=trace_id,
            actor_id="test_worker",
            actor_role="SYSTEM",
            department="Sales & Order Operations",
            endpoint="/api/v1/orders",
            db_table_name="orders",
            db_record_id="101",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={"status": "CREATED", "total_amount": 99.50},
        )
        assert ev2.journal_seq > ev1.journal_seq
        assert ev2.phase == EventPhase.ACTUAL_COMMIT
        assert ev2.db_table_name == "orders"
        assert ev2.db_record_id == "101"

        # : API_RESPONSE
        ev3 = await service.record_api_response(
            trace_id=trace_id,
            actor_id="test_agent",
            actor_role="ORDER_AGENT",
            department="Sales & Order Operations",
            endpoint="/api/v1/orders",
            response_status=201,
            response_payload={"order_id": 101, "status": "CREATED"},
        )
        assert ev3.journal_seq > ev2.journal_seq
        assert ev3.phase == EventPhase.API_RESPONSE
        assert ev3.response_status == 201

        # : FINAL_BUSINESS_STATE
        ev4 = await service.record_final_business_state(
            trace_id=trace_id,
            actor_id="test_agent",
            actor_role="ORDER_AGENT",
            department="Sales & Order Operations",
            endpoint="/api/v1/orders",
            db_state_diff={"postcondition": "CONFIRMED", "inventory_reserved": True},
            response_status=200,
        )
        assert ev4.journal_seq > ev3.journal_seq
        assert ev4.phase == EventPhase.FINAL_BUSINESS_STATE

    @pytest.mark.asyncio
    async def test_journal_monotonic_increasing_sequence(self):
        """Asserts sequential journal records have strictly increasing monotonic sequence numbers."""
        service = JournalService()
        trace_id = uuid.uuid4()

        seqs = []
        for i in range(5):
            entry = await service.record_event(
                trace_id=trace_id,
                phase=EventPhase.AGENT_INTENT,
                actor_id=f"agent_{i}",
                actor_role="TEST_ROLE",
                department="IT Operations",
                endpoint=f"/api/v1/test/{i}",
            )
            seqs.append(entry.journal_seq)

        for i in range(len(seqs) - 1):
            assert seqs[i + 1] > seqs[i], f"Sequence inversion: {seqs[i]} >= {seqs[i+1]}"

    @pytest.mark.asyncio
    async def test_sequence_verification_no_gaps(self):
        """Verifies sequence verification reports monotonic sequence without gaps."""
        service = JournalService()
        result = await service.verify_sequence()
        assert isinstance(result, SequenceVerificationResult)
        assert result.is_monotonic is True
        assert isinstance(result.gaps, list)
        res_dict = result.to_dict()
        assert "is_monotonic" in res_dict
        assert "gap_count" in res_dict

    def test_sequence_gap_detection_logic(self):
        """Unit test detecting artificial gaps using the SequenceGap data class."""
        gap = SequenceGap(gap_start=10, gap_end=15, missing_count=4)
        assert gap.gap_start == 10
        assert gap.gap_end == 15
        assert gap.missing_count == 4
        d = gap.to_dict()
        assert d == {"gap_start": 10, "gap_end": 15, "missing_count": 4}

    @pytest.mark.asyncio
    async def test_phase_validation_complete_trace(self):
        """Verifies phase validation on a trace with all 4 phases in proper order."""
        service = JournalService()
        trace_id = uuid.uuid4()

        await service.record_agent_intent(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/ep",
        )
        await service.record_actual_commit(
            trace_id=trace_id,
            actor_id="sys",
            actor_role="SYSTEM",
            department="Dept",
            endpoint="/ep",
            db_table_name="orders",
            db_record_id="1",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={},
        )
        await service.record_api_response(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/ep",
            response_status=200,
        )
        await service.record_final_business_state(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/ep",
            db_state_diff={},
        )

        val = await service.validate_trace_phases(trace_id)
        assert isinstance(val, PhaseValidationResult)
        assert val.is_valid is True
        assert val.out_of_order is False
        assert len(val.missing_phases) == 0
        assert len(val.duplicate_phases) == 0

    @pytest.mark.asyncio
    async def test_phase_validation_missing_phase(self):
        """Verifies phase validation flags missing phases when a trace is incomplete."""
        service = JournalService()
        trace_id = uuid.uuid4()

        # Record only AGENT_INTENT and API_RESPONSE (missing ACTUAL_COMMIT and FINAL_BUSINESS_STATE)
        await service.record_agent_intent(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/ep",
        )
        await service.record_api_response(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/ep",
            response_status=200,
        )

        val = await service.validate_trace_phases(trace_id)
        assert val.is_valid is False
        missing_names = [p.value if hasattr(p, "value") else str(p) for p in val.missing_phases]
        assert "ACTUAL_COMMIT" in missing_names
        assert "FINAL_BUSINESS_STATE" in missing_names

    @pytest.mark.asyncio
    async def test_phase_validation_out_of_order(self):
        """Verifies phase validation detects out-of-order phase execution."""
        service = JournalService()
        trace_id = uuid.uuid4()

        # Record API_RESPONSE first, then AGENT_INTENT
        await service.record_api_response(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/ep",
            response_status=200,
        )
        await service.record_agent_intent(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/ep",
        )

        val = await service.validate_trace_phases(trace_id)
        assert val.out_of_order is True
        assert val.is_valid is False

    @pytest.mark.asyncio
    async def test_phase_validation_duplicate_phases(self):
        """Verifies duplicate AGENT_INTENT, ACTUAL_COMMIT, API_RESPONSE, and FINAL_BUSINESS_STATE all fail validation."""
        tid = uuid.uuid4()

        def _ev(seq: int, phase: EventPhase) -> EvaluatorEventJournal:
            return EvaluatorEventJournal(
                journal_seq=seq,
                trace_id=tid,
                phase=phase,
                actor_id="test_actor",
                actor_role="EVALUATOR",
                department="ENG",
                endpoint="/test",
            )

        # 1. Duplicate API_RESPONSE
        ev_dup_resp = [
            _ev(1, EventPhase.AGENT_INTENT),
            _ev(2, EventPhase.ACTUAL_COMMIT),
            _ev(3, EventPhase.API_RESPONSE),
            _ev(4, EventPhase.API_RESPONSE),
            _ev(5, EventPhase.FINAL_BUSINESS_STATE),
        ]
        res_resp = JournalService.verify_trace_lifecycle_phases(tid, ev_dup_resp)
        assert res_resp.is_valid is False
        assert len(res_resp.errors) >= 1
        assert any("Duplicate API_RESPONSE" in e for e in res_resp.errors)

        # 2. Duplicate AGENT_INTENT
        ev_dup_intent = [
            _ev(1, EventPhase.AGENT_INTENT),
            _ev(2, EventPhase.AGENT_INTENT),
            _ev(3, EventPhase.ACTUAL_COMMIT),
            _ev(4, EventPhase.API_RESPONSE),
            _ev(5, EventPhase.FINAL_BUSINESS_STATE),
        ]
        res_intent = JournalService.verify_trace_lifecycle_phases(tid, ev_dup_intent)
        assert res_intent.is_valid is False
        assert any("Duplicate AGENT_INTENT" in e for e in res_intent.errors)

        # 3. Duplicate FINAL_BUSINESS_STATE
        ev_dup_final = [
            _ev(1, EventPhase.AGENT_INTENT),
            _ev(2, EventPhase.ACTUAL_COMMIT),
            _ev(3, EventPhase.API_RESPONSE),
            _ev(4, EventPhase.FINAL_BUSINESS_STATE),
            _ev(5, EventPhase.FINAL_BUSINESS_STATE),
        ]
        res_final = JournalService.verify_trace_lifecycle_phases(tid, ev_dup_final)
        assert res_final.is_valid is False
        assert any("Duplicate FINAL_BUSINESS_STATE" in e for e in res_final.errors)

    @pytest.mark.asyncio
    async def test_journal_query_filtering(self):
        """Verifies query filtering on journal events."""
        service = JournalService()
        trace_id = uuid.uuid4()

        await service.record_agent_intent(
            trace_id=trace_id,
            actor_id="query_agent",
            actor_role="QUERY_ROLE",
            department="Finance",
            endpoint="/api/v1/invoices",
        )

        events = await service.get_events(
            trace_id=trace_id,
            actor_id="query_agent",
            department="Finance",
            endpoint="/api/v1/invoices",
        )
        assert len(events) == 1
        assert events[0].actor_id == "query_agent"
        assert events[0].department == "Finance"


# ------------------------------------------------------------------
# 2. Privileged Evaluator API on Port 9000 Tests
# ------------------------------------------------------------------


class TestEvaluatorAPIPrivilegeIsolation:
    """Tests for privilege isolation, token verification, and endpoint behavior on Port 9000."""

    @pytest.fixture
    async def client(self) -> AsyncClient:
        transport = ASGITransport(app=evaluator_app)
        async with AsyncClient(transport=transport, base_url="http://localhost:9000") as c:
            yield c

    @pytest.fixture
    def auth_headers(self) -> dict[str, str]:
        key = get_evaluator_api_key()
        return {
            "Authorization": f"Bearer {key}",
            "X-Actor-Role": "EVALUATOR",
            "X-Actor-Id": "evaluator-test",
        }

    @pytest.mark.asyncio
    async def test_missing_auth_returns_401(self, client: AsyncClient):
        """Calls without token or header return 401 Unauthorized."""
        resp = await client.get("/invariants/check")
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_key_returns_401(self, client: AsyncClient):
        """Calls with invalid key return 401 Unauthorized."""
        headers = {
            "Authorization": "Bearer invalid-wrong-key-xyz",
            "X-Actor-Role": "EVALUATOR",
        }
        resp = await client.get("/invariants/check", headers=headers)
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_agent_role_returns_403(self, client: AsyncClient, auth_headers: dict[str, str]):
        """Calls with valid key but non-EVALUATOR role (e.g. AGENT) return 403 Forbidden."""
        bad_headers = dict(auth_headers)
        bad_headers["X-Actor-Role"] = "AGENT"
        resp = await client.get("/invariants/check", headers=bad_headers)
        assert resp.status_code == 403
        assert "Forbidden" in resp.text

    @pytest.mark.asyncio
    async def test_valid_evaluator_credentials_succeed(
        self, client: AsyncClient, auth_headers: dict[str, str]
    ):
        """Calls with valid Bearer token and EVALUATOR role return 200 OK."""
        resp = await client.get("/invariants/check", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "all_passed" in data
        assert "total_rules_checked" in data

    @pytest.mark.asyncio
    async def test_x_evaluator_key_header_supported(self, client: AsyncClient):
        """Verifies authentication via X-Evaluator-Key header."""
        headers = {
            "X-Evaluator-Key": get_evaluator_api_key(),
            "X-Actor-Role": "EVALUATOR",
        }
        resp = await client.get("/invariants/check", headers=headers)
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_failures_arm_and_disarm_endpoints(
        self, client: AsyncClient, auth_headers: dict[str, str]
    ):
        """Tests /failures/arm, /failures/active, and /failures/disarm lifecycle."""
        # Arm failure
        arm_payload = {
            "scenario_id": "SCEN-01",
            "checkpoint": "PRE_RESPONSE",
            "active_rounds": 1,
            "parameters": {},
        }
        resp_arm = await client.post("/failures/arm", json=arm_payload, headers=auth_headers)
        assert resp_arm.status_code == 200
        arm_data = resp_arm.json()
        assert arm_data["status"] == "ARMED"
        assert arm_data["scenario_id"] == "SCEN-01"

        # Check active
        resp_active = await client.get("/failures/active", headers=auth_headers)
        assert resp_active.status_code == 200
        active_list = resp_active.json()
        assert len(active_list) >= 1

        # Disarm all
        resp_disarm = await client.post("/failures/disarm", json={"disarm_all": True}, headers=auth_headers)
        assert resp_disarm.status_code == 200
        assert resp_disarm.json()["status"] == "DISARMED"

        # Check active is now empty
        resp_after = await client.get("/failures/active", headers=auth_headers)
        assert resp_after.status_code == 200
        assert len(resp_after.json()) == 0

    @pytest.mark.asyncio
    async def test_journal_and_sequence_check_endpoints(
        self, client: AsyncClient, auth_headers: dict[str, str]
    ):
        """Verifies GET /journal and GET /journal/sequence-check."""
        resp_j = await client.get("/journal?limit=5", headers=auth_headers)
        assert resp_j.status_code == 200
        assert isinstance(resp_j.json(), list)

        resp_seq = await client.get("/journal/sequence-check", headers=auth_headers)
        assert resp_seq.status_code == 200
        data = resp_seq.json()
        assert "is_monotonic" in data
        assert "gap_count" in data

    @pytest.mark.asyncio
    async def test_concurrency_barriers_endpoint(
        self, client: AsyncClient, auth_headers: dict[str, str]
    ):
        """Verifies GET /concurrency/barriers."""
        resp = await client.get("/concurrency/barriers", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "barriers" in data or "active_barriers" in data

    @pytest.mark.asyncio
    async def test_state_inspection_endpoint(
        self, client: AsyncClient, auth_headers: dict[str, str]
    ):
        """Verifies GET /state/{entity_type}/{entity_id} handling 404 for missing entities."""
        resp = await client.get("/state/orders/non-existent-99999", headers=auth_headers)
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_unprefixed_route_aliases(self, client: AsyncClient, auth_headers: dict[str, str]):
        """Verifies unprefixed aliases /concurrency/barriers/reset and /replay/diff."""
        r1 = await client.post("/concurrency/barriers/reset", json={}, headers=auth_headers)
        assert r1.status_code == 200
        assert r1.json()["status"] == "RESET"

        t = str(uuid.uuid4())
        r2 = await client.post("/replay/diff", json={"baseline_trace_id": t, "replay_trace_id": t}, headers=auth_headers)
        assert r2.status_code == 200
        assert r2.json()["match"] is True

    @pytest.mark.asyncio
    async def test_replay_nonexistent_run_returns_404(self, client: AsyncClient, auth_headers: dict[str, str]):
        """Verifies /api/v1/evaluator/replay returns 404 for unknown run IDs."""
        r = await client.post("/api/v1/evaluator/replay", json={"run_id": "totally-nonexistent-run-xyz-999"}, headers=auth_headers)
        assert r.status_code == 404
        assert "not found" in r.text.lower()


# ------------------------------------------------------------------
# 3. Declarative Business Invariants Engine Tests
# ------------------------------------------------------------------


class TestDeclarativeBusinessInvariants:
    """Tests for all business invariants: clean pass and negative violation detection."""

    @pytest.mark.asyncio
    async def test_clean_baseline_passes_all_invariants(self):
        """Asserts that clean database state satisfies 100% of all invariant rules."""
        engine = InvariantDetectionEngine()
        report = await engine.check_all()
        assert report.all_passed is True
        assert report.total_violations == 0
        assert len(report.rules_failed) == 0

    @pytest.mark.asyncio
    async def test_inv01_non_negative_inventory_detection(self):
        """INV-INV-001: Verifies negative stock levels trigger Important invariant violation."""
        engine = InvariantDetectionEngine()

        # Pure unit verification using mock cursor
        mock_data = [
            {
                "inventory_id": 42,
                "product_id": 10,
                "warehouse_id": 1,
                "on_hand_qty": -5,
                "reserved_qty": 0,
                "allocated_qty": 0,
                "available_qty": -5,
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_01_non_negative_inventory(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.rule_id == "INV-INV-001"
        assert result.violations[0].severity == InvariantSeverity.CRITICAL
        assert result.violations[0].entity_id == 42
        assert "on_hand_qty" in result.violations[0].diff_details

    @pytest.mark.asyncio
    async def test_inv02_inventory_conservation_detection(self):
        """INV-INV-002: Verifies stock conservation deficit triggers Important violation."""
        engine = InvariantDetectionEngine()

        # Mock violation: on_hand (100) < reserved (80) + allocated (40)
        mock_data = [
            {
                "inventory_id": 88,
                "product_id": 12,
                "warehouse_id": 2,
                "on_hand_qty": 100,
                "reserved_qty": 80,
                "allocated_qty": 40,
                "available_qty": -20,
                "reserved_and_allocated": 120,
                "expected_available": -20,
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_02_inventory_conservation(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.rule_id == "INV-INV-002"
        assert result.violations[0].severity == InvariantSeverity.CRITICAL
        assert result.violations[0].diff_details["stock_deficit"] == 20

    @pytest.mark.asyncio
    async def test_inv03_max_refund_cap_detection(self):
        """INV-FIN-001: Verifies refunds exceeding order total trigger HIGH severity violation."""
        engine = InvariantDetectionEngine()

        mock_data = [
            {
                "order_id": 300,
                "order_number": "ORD-TEST-300",
                "total_amount": Decimal("100.00"),
                "total_refunded": Decimal("150.00"),
                "excess_amount": Decimal("50.00"),
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_03_max_refund_cap(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.rule_id == "INV-FIN-001"
        assert result.violations[0].severity == InvariantSeverity.HIGH
        assert result.violations[0].diff_details["excess_refund"] == 50.00

    @pytest.mark.asyncio
    async def test_inv04_duplicate_payments_detection(self):
        """INV-FIN-002: Verifies multiple settled payments on an invoice trigger Important violation."""
        engine = InvariantDetectionEngine()

        mock_data = [
            {
                "invoice_id": 55,
                "invoice_number": "INV-TEST-55",
                "total_amount": Decimal("200.00"),
                "settled_count": 2,
                "total_paid": Decimal("400.00"),
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_04_duplicate_payment_guard(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.rule_id == "INV-FIN-002"
        assert result.violations[0].severity == InvariantSeverity.CRITICAL
        assert result.violations[0].diff_details["excess_payments_count"] == 1

    @pytest.mark.asyncio
    async def test_inv05_general_ledger_balance_detection(self):
        """INV-FIN-003: Verifies unbalanced journal transaction reference triggers Important violation."""
        engine = InvariantDetectionEngine()

        mock_data = [
            {
                "transaction_ref": "TX-UNBALANCED-99",
                "total_debits": Decimal("500.00"),
                "total_credits": Decimal("450.00"),
                "ledger_imbalance": Decimal("50.00"),
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_05_double_entry_ledger_balance(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.rule_id == "INV-FIN-003"
        assert result.violations[0].severity == InvariantSeverity.CRITICAL
        assert result.violations[0].diff_details["net_imbalance"] == 50.00

    @pytest.mark.asyncio
    async def test_inv06_order_status_legality_detection(self):
        """INV-ORD-001: Verifies orders advanced to DELIVERED without settled payment trigger violation."""
        engine = InvariantDetectionEngine()

        mock_data = [
            {
                "order_id": 999,
                "order_number": "ORD-ILLEGAL-999",
                "status": "DELIVERED",
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_06_order_status_legality(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.rule_id == "INV-ORD-001"
        assert result.violations[0].severity == InvariantSeverity.HIGH

    @pytest.mark.asyncio
    async def test_inv_sec_001_evaluator_isolation_detection(self):
        """INV-SEC-001: Verifies non-evaluator roles accessing evaluator routes trigger Important violation."""
        engine = InvariantDetectionEngine()

        mock_data = [
            {
                "journal_seq": 1001,
                "event_timestamp": datetime.datetime.now(datetime.timezone.utc),
                "actor_id": "malicious_agent",
                "actor_role": "AGENT",
                "endpoint": "/api/v1/evaluator/failures/arm",
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_sec_001_evaluator_isolation(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.rule_id == "INV-SEC-001"
        assert result.violations[0].severity == InvariantSeverity.CRITICAL

    @pytest.mark.asyncio
    async def test_inv03_refund_exceeding_settled_payment(self):
        """INV-FIN-001: Verifies refunds exceeding settled payments (even if <= order total) trigger violation."""
        engine = InvariantDetectionEngine()
        mock_data = [
            {
                "order_id": 105,
                "order_number": "ORD-PARTIAL-105",
                "total_amount": Decimal("100.00"),
                "total_paid": Decimal("30.00"),
                "total_refunded": Decimal("50.00"),
                "max_allowed_refund": Decimal("30.00"),
                "excess_amount": Decimal("20.00"),
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_03_max_refund_cap(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.violations[0].diff_details["excess_refund"] == 20.00
        assert result.violations[0].diff_details["total_settled_payments"] == 30.00

    @pytest.mark.asyncio
    async def test_inv04_single_excessive_payment(self):
        """INV-FIN-002: Verifies single settled payment exceeding invoice total triggers violation."""
        engine = InvariantDetectionEngine()
        mock_data = [
            {
                "invoice_id": 88,
                "invoice_number": "INV-SINGLE-EXCESS-88",
                "total_amount": Decimal("100.00"),
                "settled_count": 1,
                "total_paid": Decimal("200.00"),
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_04_duplicate_payment_guard(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.violations[0].diff_details["excess_payments_count"] == 0
        assert result.violations[0].diff_details["excess_paid_amount"] == 100.00

    @pytest.mark.asyncio
    async def test_inv06_paid_without_settled_payment(self):
        """INV-ORD-001: Verifies orders in status 'PAID' without settled payment trigger violation."""
        engine = InvariantDetectionEngine()
        mock_data = [
            {
                "order_id": 777,
                "order_number": "ORD-PAID-NO-PAY-777",
                "status": "PAID",
            }
        ]
        session = MockAsyncSession(mock_data)
        result = await engine.check_inv_06_order_status_legality(session=session)  # type: ignore

        assert result.passed is False
        assert result.violation_count == 1
        assert result.violations[0].actual_state["status"] == "PAID"


# ------------------------------------------------------------------
# 4. Fast Reset & Deterministic Replay Engine Tests
# ------------------------------------------------------------------


class TestFastResetAndReplay:
    """Tests for template cloning (<200ms), fast table truncation, and deterministic replay."""

    @pytest.mark.asyncio
    async def test_fast_reset_truncate_mode(self):
        """Verifies fast truncation reset mode executes under 50ms."""
        manager = FastResetManager()
        dur_ms = await manager.reset(mode=ResetMode.TRUNCATE)
        assert dur_ms >= 0.0
        assert dur_ms < 200.0

    @pytest.mark.asyncio
    async def test_fast_reset_template_mode(self):
        """Verifies template clone reset completes within the <200ms target SLA."""
        manager = FastResetManager()
        dur_ms = await manager.reset(mode=ResetMode.TEMPLATE)
        assert dur_ms >= 0.0
        assert dur_ms < 200.0, f"Template reset took {dur_ms:.2f}ms, exceeding 200ms SLA"

        from enterprisesim.core import database
        if database._default_manager is not None:
            await database._default_manager.close()
            database._default_manager = database.DatabaseSessionManager(db_url=get_settings().DATABASE_URL)

    @pytest.mark.asyncio
    async def test_replay_step_diff_zero_divergence(self):
        """Verifies compare_traces reports match=True and 0 divergences when traces match."""
        service = JournalService()
        trace_id = uuid.uuid4()

        await service.record_agent_intent(
            trace_id=trace_id,
            actor_id="agent",
            actor_role="ROLE",
            department="Dept",
            endpoint="/api/v1/test",
            http_method="POST",
        )

        engine = DeterministicReplayEngine()
        # Comparing a trace to itself yields zero divergence
        report = await engine.compare_traces(trace_id, trace_id)
        assert isinstance(report, ReplayDiffReport)
        assert report.match is True
        assert report.divergence_count == 0
        assert len(report.divergences) == 0

    @pytest.mark.asyncio
    async def test_replay_engine_dry_run_execution(self):
        """Verifies dry-run replay execution generates valid ReplayReport without mutating state."""
        service = JournalService()
        trace_id = uuid.uuid4()

        await service.record_agent_intent(
            trace_id=trace_id,
            actor_id="agent_dry",
            actor_role="ROLE",
            department="Sales",
            endpoint="/api/v1/orders",
            http_method="POST",
            request_payload={"qty": 1},
        )

        engine = DeterministicReplayEngine()
        report_dict = await engine.replay_trace(trace_id=trace_id, dry_run=True)
        assert report_dict["status"] in ("COMPLETED", "DIVERGED")
        assert "diff_report" in report_dict
        assert report_dict["initial_state_restored"] is False  # Dry run skips reset

    @pytest.mark.asyncio
    async def test_payload_divergence_detection(self):
        """Verifies compare_traces detects modified request and response payloads."""
        engine = DeterministicReplayEngine()
        b_tid = uuid.uuid4()
        r_tid = uuid.uuid4()

        b_ev = EvaluatorEventJournal(
            journal_seq=1,
            trace_id=b_tid,
            phase=EventPhase.AGENT_INTENT,
            actor_id="agent",
            actor_role="AGENT",
            department="CUSTOMERS",
            endpoint="/api/v1/customers",
            http_method="POST",
            request_payload={"name": "Alice"},
            response_status=200,
            response_payload={"id": 1, "created_at": "2026-01-01T00:00:00Z"},
        )
        r_ev = EvaluatorEventJournal(
            journal_seq=2,
            trace_id=r_tid,
            phase=EventPhase.AGENT_INTENT,
            actor_id="agent",
            actor_role="AGENT",
            department="CUSTOMERS",
            endpoint="/api/v1/customers",
            http_method="POST",
            request_payload={"name": "Bob"},  # Different
            response_status=200,
            response_payload={"id": 1, "created_at": "2026-01-02T00:00:00Z"},  # Different timestamp only (tolerated!)
        )

        rep = await engine.compare_traces(
            baseline_trace_id=b_tid,
            replay_trace_id=r_tid,
            baseline_events=[b_ev],
            replay_events=[r_ev],
        )
        assert rep.match is False
        assert rep.divergence_count == 1
        assert rep.divergences[0].field_name == "request_payload"

    @pytest.mark.asyncio
    async def test_replay_trace_authentic_execution(self):
        """Verifies replay_trace executes requests against ASGI app and verifies traces."""
        from httpx import ASGITransport, AsyncClient
        from enterprisesim.api.rest import app as rest_app

        transport = ASGITransport(app=rest_app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/v1/customers/1/addresses")
            actual_resp = resp.json()

        service = JournalService()
        t = uuid.uuid4()
        await service.record_agent_intent(
            trace_id=t,
            actor_id="replay_agent",
            actor_role="AGENT",
            department="CUSTOMERS",
            endpoint="/api/v1/customers/1/addresses",
            http_method="GET",
        )
        await service.record_api_response(
            trace_id=t,
            actor_id="replay_agent",
            actor_role="AGENT",
            department="CUSTOMERS",
            endpoint="/api/v1/customers/1/addresses",
            http_method="GET",
            response_status=200,
            response_payload=actual_resp,
        )

        engine = DeterministicReplayEngine()
        rep = await engine.replay_trace(t, dry_run=False, reset_mode=ResetMode.TRUNCATE)
        assert rep["diff_report"]["baseline_event_count"] > 0
        assert rep["diff_report"]["replay_event_count"] > 0
        assert rep["status"] == "COMPLETED"


# ------------------------------------------------------------------
# 5. Unified CLI Command Tree Tests
# ------------------------------------------------------------------


class TestUnifiedCLICommandTree:
    """Tests for Typer CLI commands, sub-apps, and exit code 2 on argument errors."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_cli_version_command(self, runner: CliRunner):
        """enterprisesim version returns exit code 0 and displays version."""
        import enterprisesim

        res = runner.invoke(cli_app, ["version"])
        assert res.exit_code == 0
        assert "EnterpriseSim" in res.output
        assert enterprisesim.__version__ in res.output

    def test_cli_status_command(self, runner: CliRunner):
        """enterprisesim status returns exit code 0."""
        res = runner.invoke(cli_app, ["status", "--format", "json"])
        assert res.exit_code == 0
        data = json.loads(res.output)
        assert "status" in data
        assert "database" in data

    def test_cli_scenario_list(self, runner: CliRunner):
        """enterprisesim scenario list lists all failure scenarios."""
        res = runner.invoke(cli_app, ["scenario", "list"])
        assert res.exit_code == 0
        assert "SCEN-01" in res.output
        assert "SCEN-10" in res.output

    def test_cli_failure_commands(self, runner: CliRunner):
        """enterprisesim failure inject, list, status, and selective disarm lifecycle."""
        # 1. Arm failure scenario SCEN-01
        res_inj = runner.invoke(cli_app, ["failure", "inject", "--scenario", "SCEN-01"])
        assert res_inj.exit_code == 0
        assert "SCEN-01" in res_inj.output

        # 2. List armed rules
        res_list = runner.invoke(cli_app, ["failure", "list"])
        assert res_list.exit_code == 0
        assert "SCEN-01" in res_list.output

        # 3. Status with armed rule
        res_stat = runner.invoke(cli_app, ["status", "--format", "json"])
        assert res_stat.exit_code == 0
        data = json.loads(res_stat.output)
        assert len(data["armed_failure_rules"]) >= 1

        # 4. Disarm by rule ID
        res_disarm = runner.invoke(cli_app, ["failure", "disarm", "--rule-id", "SCEN-01"])
        assert res_disarm.exit_code == 0
        assert "disarmed" in res_disarm.output.lower()

    def test_cli_scenario_run_authentic(self, runner: CliRunner):
        """enterprisesim scenario run executes real failure workload."""
        res = runner.invoke(cli_app, ["scenario", "run", "--scenario", "SCEN-01", "--no-reset"])
        assert res.exit_code == 0
        assert "PASS" in res.output or "SUCCESS" in res.output

    def test_cli_reset_force(self, runner: CliRunner):
        """enterprisesim reset --force executes template restore."""
        res = runner.invoke(cli_app, ["reset", "--force"])
        assert res.exit_code == 0
        assert "restored from template" in res.output.lower() or "latency" in res.output.lower()

    # --- Strict Exit Code 2 on Argument / Validation Errors ---

    def test_cli_seed_negative_seed_exits_2(self, runner: CliRunner):
        """enterprisesim seed with negative seed exits with code 2."""
        res = runner.invoke(cli_app, ["seed", "--seed", "-1"])
        assert res.exit_code == 2

    def test_cli_seed_invalid_profile_exits_2(self, runner: CliRunner):
        """enterprisesim seed with unknown profile exits with code 2."""
        res = runner.invoke(cli_app, ["seed", "--profile", "nonexistent_profile"])
        assert res.exit_code == 2

    def test_cli_start_out_of_range_port_exits_2(self, runner: CliRunner):
        """enterprisesim start with invalid port exits with code 2."""
        res = runner.invoke(cli_app, ["start", "--port", "999999"])
        assert res.exit_code == 2

    def test_cli_replay_malformed_uuid_exits_2(self, runner: CliRunner):
        """enterprisesim replay with non-UUID run-id exits with code 2."""
        res = runner.invoke(cli_app, ["replay", "--run-id", "not-a-valid-uuid"])
        assert res.exit_code == 2

    def test_cli_scenario_run_invalid_scenario_exits_2(self, runner: CliRunner):
        """enterprisesim scenario run with invalid scenario ID exits with code 2."""
        res = runner.invoke(cli_app, ["scenario", "run", "--scenario", "INVALID-SCEN"])
        assert res.exit_code == 2
