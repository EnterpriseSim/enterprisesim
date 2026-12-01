"""
Ground-Truth Event Journal Service.

Provides monotonic sequence recording, query filtering, sequence verification,
gap detection, and 4-phase lifecycle validation:
AGENT_INTENT -> ACTUAL_COMMIT -> API_RESPONSE -> FINAL_BUSINESS_STATE.
"""

from __future__ import annotations

import datetime
import enum
import uuid
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import asc, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.core.database import DatabaseSessionManager, get_db_manager, session_scope
from enterprisesim.core.models import DBMutationType, EvaluatorEventJournal, EventPhase


# ------------------------------------------------------------------
# Domain Data Transfer Objects
# ------------------------------------------------------------------


@dataclass(frozen=True)
class SequenceGap:
    """Represents a gap in sequence numbers."""

    gap_start: int
    gap_end: int
    missing_count: int

    def to_dict(self) -> dict[str, int]:
        return {
            "gap_start": self.gap_start,
            "gap_end": self.gap_end,
            "missing_count": self.missing_count,
        }


@dataclass
class PhaseValidationResult:
    """Result of trace lifecycle phase verification."""

    trace_id: uuid.UUID
    is_valid: bool
    phases_present: list[EventPhase]
    missing_phases: list[EventPhase]
    out_of_order: bool
    duplicate_phases: list[EventPhase]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": str(self.trace_id),
            "is_valid": self.is_valid,
            "phases_present": [p.value if hasattr(p, "value") else str(p) for p in self.phases_present],
            "missing_phases": [p.value if hasattr(p, "value") else str(p) for p in self.missing_phases],
            "out_of_order": self.out_of_order,
            "duplicate_phases": [p.value if hasattr(p, "value") else str(p) for p in self.duplicate_phases],
            "errors": self.errors,
        }


@dataclass
class SequenceVerificationResult:
    """Result of global journal sequence monotonicity and gap verification."""

    is_monotonic: bool
    total_events: int
    min_seq: int | None
    max_seq: int | None
    gaps: list[SequenceGap]
    violations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_monotonic": self.is_monotonic,
            "total_events": self.total_events,
            "min_seq": self.min_seq,
            "max_seq": self.max_seq,
            "gap_count": len(self.gaps),
            "gaps": [g.to_dict() for g in self.gaps],
            "violations": self.violations,
        }


# ------------------------------------------------------------------
# Pydantic Schemas for API Serialization
# ------------------------------------------------------------------


class JournalEventCreate(BaseModel):
    """Input payload to record an event journal entry."""

    trace_id: uuid.UUID
    phase: EventPhase
    actor_id: str
    actor_role: str
    department: str
    endpoint: str
    http_method: str | None = None
    idempotency_key: str | None = None
    workflow_id: uuid.UUID | None = None
    scenario_id: str | None = None
    request_headers: dict[str, Any] | None = None
    request_payload: dict[str, Any] | None = None
    response_status: int | None = None
    response_payload: dict[str, Any] | None = None
    db_table_name: str | None = None
    db_record_id: str | None = None
    db_mutation_type: DBMutationType | None = None
    db_state_diff: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] | None = None


class JournalEventResponse(BaseModel):
    """Serialized journal entry returned by query APIs."""

    journal_seq: int
    event_timestamp: datetime.datetime
    trace_id: uuid.UUID
    workflow_id: uuid.UUID | None = None
    scenario_id: str | None = None
    phase: EventPhase
    actor_id: str
    actor_role: str
    department: str
    endpoint: str
    http_method: str | None = None
    idempotency_key: str | None = None
    request_headers: dict[str, Any] | None = None
    request_payload: dict[str, Any] | None = None
    response_status: int | None = None
    response_payload: dict[str, Any] | None = None
    db_table_name: str | None = None
    db_record_id: str | None = None
    db_mutation_type: str | None = None
    db_state_diff: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None

    class Config:
        from_attributes = True


class SequenceCheckResponse(BaseModel):
    """Response payload for sequence check and gap detection API."""

    is_monotonic: bool
    total_events: int
    min_seq: int | None = None
    max_seq: int | None = None
    gap_count: int
    gaps: list[dict[str, int]]
    violations: list[str]
    trace_validation: dict[str, Any] | None = None


# ------------------------------------------------------------------
# Journal Service Class Design
# ------------------------------------------------------------------


class JournalService:
    """
    Ground-Truth Event Journal Service.
    Records, filters, verifies monotonicity, and detects sequence/phase gaps.
    """

    def __init__(self, db_manager: DatabaseSessionManager | None = None) -> None:
        self._db_manager = db_manager

    def _get_manager(self) -> DatabaseSessionManager:
        return self._db_manager or get_db_manager()

    # --------------------------------------------------------------------------
    # Event Recording Methods
    # --------------------------------------------------------------------------

    async def record_event(
        self,
        trace_id: uuid.UUID | str,
        phase: EventPhase | str,
        actor_id: str,
        actor_role: str,
        department: str,
        endpoint: str,
        *,
        http_method: str | None = None,
        idempotency_key: str | None = None,
        workflow_id: uuid.UUID | str | None = None,
        scenario_id: str | None = None,
        request_headers: dict[str, Any] | None = None,
        request_payload: dict[str, Any] | None = None,
        response_status: int | None = None,
        response_payload: dict[str, Any] | None = None,
        db_table_name: str | None = None,
        db_record_id: str | None = None,
        db_mutation_type: DBMutationType | str | None = None,
        db_state_diff: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> EvaluatorEventJournal:
        """
        Record a ground truth event journal entry.
        Supports executing within caller-supplied AsyncSession or opens an independent session.
        """
        # Type coercions
        t_uuid = uuid.UUID(str(trace_id)) if not isinstance(trace_id, uuid.UUID) else trace_id
        w_uuid = (
            uuid.UUID(str(workflow_id))
            if workflow_id is not None and not isinstance(workflow_id, uuid.UUID)
            else workflow_id
        )
        phase_enum = EventPhase(str(phase)) if not isinstance(phase, EventPhase) else phase
        mutation_enum = (
            DBMutationType(str(db_mutation_type))
            if db_mutation_type is not None and not isinstance(db_mutation_type, DBMutationType)
            else db_mutation_type
        )

        # Merge metadata into request_headers if provided
        headers = dict(request_headers) if request_headers else {}
        if metadata:
            headers["_metadata"] = metadata

        entry = EvaluatorEventJournal(
            trace_id=t_uuid,
            workflow_id=w_uuid,
            scenario_id=scenario_id,
            phase=phase_enum,
            actor_id=actor_id,
            actor_role=actor_role,
            department=department,
            endpoint=endpoint,
            http_method=http_method,
            idempotency_key=idempotency_key,
            request_headers=headers if headers else None,
            request_payload=request_payload,
            response_status=response_status,
            response_payload=response_payload,
            db_table_name=db_table_name,
            db_record_id=db_record_id,
            db_mutation_type=mutation_enum,
            db_state_diff=db_state_diff,
            error_code=error_code,
            error_message=error_message,
        )

        if session is not None:
            session.add(entry)
            await session.flush()
            return entry

        from enterprisesim.evaluation.instrumentation import open_journal_session

        async with open_journal_session() as s:
            s.add(entry)
            await s.flush()
            await s.refresh(entry)
            return entry

    async def record_agent_intent(
        self,
        trace_id: uuid.UUID | str,
        actor_id: str,
        actor_role: str,
        department: str,
        endpoint: str,
        request_payload: dict[str, Any] | None = None,
        *,
        http_method: str | None = None,
        idempotency_key: str | None = None,
        workflow_id: uuid.UUID | str | None = None,
        scenario_id: str | None = None,
        request_headers: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> EvaluatorEventJournal:
        """: Record AGENT_INTENT with unmutated input parameters and db_mutation_type=NONE."""
        return await self.record_event(
            trace_id=trace_id,
            phase=EventPhase.AGENT_INTENT,
            actor_id=actor_id,
            actor_role=actor_role,
            department=department,
            endpoint=endpoint,
            http_method=http_method,
            idempotency_key=idempotency_key,
            workflow_id=workflow_id,
            scenario_id=scenario_id,
            request_headers=request_headers,
            request_payload=request_payload,
            db_mutation_type=DBMutationType.NONE,
            metadata=metadata,
            session=session,
        )

    async def record_actual_commit(
        self,
        trace_id: uuid.UUID | str,
        actor_id: str,
        actor_role: str,
        department: str,
        endpoint: str,
        db_table_name: str,
        db_record_id: str,
        db_mutation_type: DBMutationType | str,
        db_state_diff: dict[str, Any],
        *,
        http_method: str | None = None,
        idempotency_key: str | None = None,
        workflow_id: uuid.UUID | str | None = None,
        scenario_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> EvaluatorEventJournal:
        """: Record ACTUAL_COMMIT upon successful PostgreSQL transaction commit."""
        return await self.record_event(
            trace_id=trace_id,
            phase=EventPhase.ACTUAL_COMMIT,
            actor_id=actor_id,
            actor_role=actor_role,
            department=department,
            endpoint=endpoint,
            http_method=http_method,
            idempotency_key=idempotency_key,
            workflow_id=workflow_id,
            scenario_id=scenario_id,
            db_table_name=db_table_name,
            db_record_id=db_record_id,
            db_mutation_type=db_mutation_type,
            db_state_diff=db_state_diff,
            metadata=metadata,
            session=session,
        )

    async def record_api_response(
        self,
        trace_id: uuid.UUID | str,
        actor_id: str,
        actor_role: str,
        department: str,
        endpoint: str,
        response_status: int,
        response_payload: dict[str, Any] | None = None,
        *,
        http_method: str | None = None,
        idempotency_key: str | None = None,
        workflow_id: uuid.UUID | str | None = None,
        scenario_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> EvaluatorEventJournal:
        """: Record API_RESPONSE with HTTP/MCP status code and payload."""
        return await self.record_event(
            trace_id=trace_id,
            phase=EventPhase.API_RESPONSE,
            actor_id=actor_id,
            actor_role=actor_role,
            department=department,
            endpoint=endpoint,
            http_method=http_method,
            idempotency_key=idempotency_key,
            workflow_id=workflow_id,
            scenario_id=scenario_id,
            response_status=response_status,
            response_payload=response_payload,
            error_code=error_code,
            error_message=error_message,
            metadata=metadata,
            session=session,
        )

    async def record_final_business_state(
        self,
        trace_id: uuid.UUID | str,
        actor_id: str,
        actor_role: str,
        department: str,
        endpoint: str,
        state_payload: dict[str, Any] | None = None,
        *,
        http_method: str | None = None,
        idempotency_key: str | None = None,
        workflow_id: uuid.UUID | str | None = None,
        scenario_id: str | None = None,
        response_status: int = 200,
        db_state_diff: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> EvaluatorEventJournal:
        """: Record FINAL_BUSINESS_STATE reflecting verified business post-conditions."""
        payload = state_payload or db_state_diff or {}
        return await self.record_event(
            trace_id=trace_id,
            phase=EventPhase.FINAL_BUSINESS_STATE,
            actor_id=actor_id,
            actor_role=actor_role,
            department=department,
            endpoint=endpoint,
            http_method=http_method,
            idempotency_key=idempotency_key,
            workflow_id=workflow_id,
            scenario_id=scenario_id,
            response_status=response_status,
            response_payload=payload,
            db_state_diff=db_state_diff or payload,
            metadata=metadata,
            session=session,
        )

    # --------------------------------------------------------------------------
    # Query & Filtering Methods
    # --------------------------------------------------------------------------

    async def get_events(
        self,
        trace_id: uuid.UUID | str | None = None,
        scenario_id: str | None = None,
        workflow_id: uuid.UUID | str | None = None,
        phase: EventPhase | str | None = None,
        actor_id: str | None = None,
        actor_role: str | None = None,
        department: str | None = None,
        endpoint: str | None = None,
        from_seq: int | None = None,
        to_seq: int | None = None,
        limit: int = 100,
        offset: int = 0,
        session: AsyncSession | None = None,
    ) -> list[EvaluatorEventJournal]:
        """Query events with composite filtering, ordered strictly by journal_seq ASC."""

        async def _query(s: AsyncSession) -> list[EvaluatorEventJournal]:
            stmt = select(EvaluatorEventJournal)
            if trace_id is not None:
                t_uuid = uuid.UUID(str(trace_id)) if not isinstance(trace_id, uuid.UUID) else trace_id
                stmt = stmt.where(EvaluatorEventJournal.trace_id == t_uuid)
            if scenario_id is not None:
                stmt = stmt.where(EvaluatorEventJournal.scenario_id == scenario_id)
            if workflow_id is not None:
                w_uuid = uuid.UUID(str(workflow_id)) if not isinstance(workflow_id, uuid.UUID) else workflow_id
                stmt = stmt.where(EvaluatorEventJournal.workflow_id == w_uuid)
            if phase is not None:
                p_enum = EventPhase(str(phase)) if not isinstance(phase, EventPhase) else phase
                stmt = stmt.where(EvaluatorEventJournal.phase == p_enum)
            if actor_id is not None:
                stmt = stmt.where(EvaluatorEventJournal.actor_id == actor_id)
            if actor_role is not None:
                stmt = stmt.where(EvaluatorEventJournal.actor_role == actor_role)
            if department is not None:
                stmt = stmt.where(EvaluatorEventJournal.department == department)
            if endpoint is not None:
                stmt = stmt.where(EvaluatorEventJournal.endpoint.like(f"%{endpoint}%"))
            if from_seq is not None:
                stmt = stmt.where(EvaluatorEventJournal.journal_seq >= from_seq)
            if to_seq is not None:
                stmt = stmt.where(EvaluatorEventJournal.journal_seq <= to_seq)

            stmt = stmt.order_by(EvaluatorEventJournal.journal_seq.asc()).offset(offset).limit(limit)
            result = await s.scalars(stmt)
            return list(result.all())

        if session is not None:
            return await _query(session)
        async with session_scope() as s:
            return await _query(s)

    async def get_event_by_seq(self, seq: int) -> EvaluatorEventJournal | None:
        """Fetch single event by its monotonic sequence number."""
        async with session_scope() as s:
            stmt = select(EvaluatorEventJournal).where(EvaluatorEventJournal.journal_seq == seq)
            return await s.scalar(stmt)

    async def get_trace_events(
        self,
        trace_id: uuid.UUID | str,
        session: AsyncSession | None = None,
    ) -> list[EvaluatorEventJournal]:
        """Fetch all events associated with a specific correlation trace ID."""
        return await self.get_events(trace_id=trace_id, limit=1000, session=session)

    async def verify_sequence(
        self,
        trace_id: uuid.UUID | str | None = None,
        limit: int = 1000,
        session: AsyncSession | None = None,
    ) -> SequenceVerificationResult:
        """Verify journal sequence monotonicity and detect sequence gaps."""
        events = await self.get_events(trace_id=trace_id, limit=limit, session=session)
        is_mono, violations = self.verify_sequence_monotonicity(events)
        gaps = self.detect_sequence_gaps(events)
        return SequenceVerificationResult(
            is_monotonic=is_mono,
            total_events=len(events),
            min_seq=events[0].journal_seq if events else None,
            max_seq=events[-1].journal_seq if events else None,
            gaps=gaps,
            violations=violations,
        )

    async def validate_trace_phases(
        self,
        trace_id: uuid.UUID | str,
        session: AsyncSession | None = None,
    ) -> PhaseValidationResult:
        """Verify 4-phase lifecycle progression for a given correlation trace ID."""
        events = await self.get_trace_events(trace_id, session=session)
        return self.verify_trace_lifecycle_phases(trace_id, events)

    # --------------------------------------------------------------------------
    # Sequence Monotonicity & Gap Detection Algorithms
    # --------------------------------------------------------------------------

    @staticmethod
    def verify_sequence_monotonicity(
        events: list[EvaluatorEventJournal],
    ) -> tuple[bool, list[str]]:
        """
        Verify that event sequence numbers are strictly monotonically increasing:
        seq_{i+1} > seq_i.
        Detects duplicates and sequence inversions.
        """
        if not events or len(events) < 2:
            return True, []

        violations: list[str] = []
        for i in range(len(events) - 1):
            curr_seq = events[i].journal_seq
            next_seq = events[i + 1].journal_seq
            if next_seq <= curr_seq:
                violations.append(
                    f"Monotonicity violation at index {i}: seq {curr_seq} >= next seq {next_seq} "
                    f"(trace {events[i].trace_id} vs {events[i + 1].trace_id})"
                )
        return len(violations) == 0, violations

    @staticmethod
    def detect_sequence_gaps(
        events: list[EvaluatorEventJournal],
        expected_min_seq: int | None = None,
        expected_max_seq: int | None = None,
    ) -> list[SequenceGap]:
        """
        Detect gaps in contiguous sequence numbers.
        If seq_{i+1} - seq_i > 1, a gap is recorded.
        """
        if not events:
            return []

        seqs = [e.journal_seq for e in events]
        gaps: list[SequenceGap] = []

        # Optional prefix gap check
        if expected_min_seq is not None and seqs[0] > expected_min_seq:
            gaps.append(
                SequenceGap(
                    gap_start=expected_min_seq,
                    gap_end=seqs[0] - 1,
                    missing_count=seqs[0] - expected_min_seq,
                )
            )

        # Contiguous adjacency check
        for i in range(len(seqs) - 1):
            diff = seqs[i + 1] - seqs[i]
            if diff > 1:
                gaps.append(
                    SequenceGap(
                        gap_start=seqs[i] + 1,
                        gap_end=seqs[i + 1] - 1,
                        missing_count=diff - 1,
                    )
                )

        # Optional suffix gap check
        if expected_max_seq is not None and seqs[-1] < expected_max_seq:
            gaps.append(
                SequenceGap(
                    gap_start=seqs[-1] + 1,
                    gap_end=expected_max_seq,
                    missing_count=expected_max_seq - seqs[-1],
                )
            )

        return gaps

    @staticmethod
    def verify_trace_lifecycle_phases(
        trace_id: uuid.UUID | str,
        events: list[EvaluatorEventJournal],
    ) -> PhaseValidationResult:
        """
        Verify that a single trace adheres to the 4-phase lifecycle rules:
        1. Required phases: AGENT_INTENT, ACTUAL_COMMIT, API_RESPONSE, FINAL_BUSINESS_STATE.
        2. Chronological progression: seq(INTENT) < seq(COMMIT) < seq(RESPONSE) < seq(FINAL_STATE).
        3. No duplicate ACTUAL_COMMIT events for single transaction.
        4. Detect missing ACTUAL_COMMIT when AGENT_INTENT and API_RESPONSE exist.
        """
        t_uuid = uuid.UUID(str(trace_id)) if not isinstance(trace_id, uuid.UUID) else trace_id
        trace_events = [e for e in events if e.trace_id == t_uuid]
        trace_events.sort(key=lambda e: e.journal_seq)

        phases_present = [e.phase for e in trace_events]
        expected_phases = [
            EventPhase.AGENT_INTENT,
            EventPhase.ACTUAL_COMMIT,
            EventPhase.API_RESPONSE,
            EventPhase.FINAL_BUSINESS_STATE,
        ]

        missing_phases = [p for p in expected_phases if p not in phases_present]
        duplicate_phases: list[EventPhase] = []
        seen: set[EventPhase] = set()
        for p in phases_present:
            if p in seen and p not in duplicate_phases:
                duplicate_phases.append(p)
            seen.add(p)

        errors: list[str] = []
        out_of_order = False

        # Phase Ordering Verification
        phase_order_map = {
            EventPhase.AGENT_INTENT: 1,
            EventPhase.ACTUAL_COMMIT: 2,
            EventPhase.API_RESPONSE: 3,
            EventPhase.FINAL_BUSINESS_STATE: 4,
        }

        order_values = [phase_order_map.get(p, 99) for p in phases_present]
        if order_values != sorted(order_values):
            out_of_order = True
            errors.append(f"Phase ordering inversion detected for trace {t_uuid}: {phases_present}")

        # Duplicate phase detection across ALL phases: AGENT_INTENT, ACTUAL_COMMIT, API_RESPONSE, FINAL_BUSINESS_STATE
        for p in duplicate_phases:
            p_val = p.value if hasattr(p, "value") else str(p)
            errors.append(f"Duplicate {p_val} phase recorded for trace {t_uuid}")

        if (
            EventPhase.AGENT_INTENT in phases_present
            and EventPhase.API_RESPONSE in phases_present
            and EventPhase.ACTUAL_COMMIT not in phases_present
        ):
            errors.append(f"Trace {t_uuid} has INTENT and RESPONSE but is missing ACTUAL_COMMIT")

        is_valid = len(errors) == 0 and len(missing_phases) == 0

        return PhaseValidationResult(
            trace_id=t_uuid,
            is_valid=is_valid,
            phases_present=phases_present,
            missing_phases=missing_phases,
            out_of_order=out_of_order,
            duplicate_phases=duplicate_phases,
            errors=errors,
        )
