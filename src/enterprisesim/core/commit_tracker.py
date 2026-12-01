"""
Committed Transaction-Boundary Commit Tracker.

Hooks directly into SQLAlchemy's Session flush/rollback lifecycle and
DatabaseSessionManager commit completion so that ACTUAL_COMMIT journal events
are emitted ONLY when real PostgreSQL business-table mutations commit -
never on read-only GETs, idempotent no-op replays, or rolled-back transactions,
and Always preserved even when a POST_COMMIT fault drops the client response.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
import re
import time
from typing import Any
import uuid

from sqlalchemy import event, inspect as sa_inspect
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

# Journal table itself is excluded so auditing never self-triggers commit tracking
EXCLUDED_TABLES: frozenset[str] = frozenset({"evaluator_event_journal"})

# Priority rank when selecting the primary business table for a multi-row transaction
PRIMARY_TABLE_PRIORITY: dict[str, int] = {
    "orders": 100,
    "refunds": 98,
    "payments": 96,
    "invoices": 94,
    "warehouse_transfers": 93,
    "inventory_levels": 92,
    "fulfillment_orders": 90,
    "purchase_orders": 88,
    "workflow_instances": 86,
    "support_tickets": 84,
    "service_deployments": 84,
    "service_configs": 83,
    "iam_role_bindings": 83,
    "engineering_tasks": 83,
    "it_incidents": 82,
    "service_deployment_revisions": 82,
    "outbound_webhook_outbox": 82,
    "service_config_revisions": 81,
    "iam_approval_requests": 81,
    "it_services": 80,
    "customers": 78,
    "subscriptions": 76,
    "customer_addresses": 74,
    "ticket_comments": 72,
    "products": 70,
    "warehouses": 68,
    "employees": 66,
    "departments": 64,
    "order_items": 50,
    "workflow_steps": 45,
    "ledger_entries": 40,
    "ledger_accounts": 35,
}

_RAW_DML_RE = re.compile(
    r"^\s*(INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
    re.IGNORECASE,
)


def _json_safe(val: Any) -> Any:
    """Convert ORM attribute value into a JSON-serializable primitive."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (datetime.datetime, datetime.date, datetime.time)):
        return val.isoformat()
    if isinstance(val, uuid.UUID):
        return str(val)
    if hasattr(val, "value"):
        return _json_safe(val.value)
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_json_safe(v) for v in val]
    return str(val)


@dataclass
class CommittedMutation:
    """Single committed row or DML mutation captured at the PostgreSQL commit boundary."""

    table_name: str
    record_id: str
    mutation_type: str  # INSERT | UPDATE | DELETE
    state_diff: dict[str, Any] = field(default_factory=dict)
    committed_at_ns: int = field(default_factory=time.time_ns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_name": self.table_name,
            "record_id": self.record_id,
            "mutation_type": self.mutation_type,
            "state_diff": self.state_diff,
            "committed_at_ns": self.committed_at_ns,
        }


@dataclass
class InvocationCommitTracker:
    """Collects committed committed mutations across one REST/MCP/service invocation."""

    committed_mutations: list[CommittedMutation] = field(default_factory=list)
    rolled_back_count: int = 0

    @property
    def has_commits(self) -> bool:
        return len(self.committed_mutations) > 0

    def record_committed(self, mutations: list[CommittedMutation]) -> None:
        if mutations:
            self.committed_mutations.extend(mutations)

    def primary_mutation(self) -> CommittedMutation | None:
        if not self.committed_mutations:
            return None
        return max(
            self.committed_mutations,
            key=lambda m: PRIMARY_TABLE_PRIORITY.get(m.table_name, 60),
        )


_current_commit_tracker: ContextVar[InvocationCommitTracker | None] = ContextVar(
    "current_commit_tracker", default=None
)


def get_current_commit_tracker() -> InvocationCommitTracker | None:
    """Return active invocation commit tracker if bound."""
    return _current_commit_tracker.get()


@contextmanager
def track_invocation_commits() -> Iterator[InvocationCommitTracker]:
    """Bind a fresh InvocationCommitTracker for the duration of a public/service call."""
    tracker = InvocationCommitTracker()
    tok = _current_commit_tracker.set(tracker)
    try:
        yield tracker
    finally:
        _current_commit_tracker.reset(tok)


def _extract_pk_str(obj: Any) -> str:
    try:
        insp = sa_inspect(obj)
        if insp.identity:
            return ":".join(str(x) for x in insp.identity)
        mapper = insp.mapper
        vals = [getattr(obj, col.key, None) for col in mapper.primary_key]
        if any(v is not None for v in vals):
            return ":".join(str(v) for v in vals)
    except Exception:
        pass
    return "unknown"


def _extract_state_diff(obj: Any, mutation_type: str) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    try:
        insp = sa_inspect(obj)
        mapper = insp.mapper
        if mutation_type == "UPDATE":
            before: dict[str, Any] = {}
            after: dict[str, Any] = {}
            for attr in mapper.column_attrs:
                hist = getattr(insp.attrs, attr.key).history
                if hist.has_changes():
                    old_val = hist.deleted[0] if hist.deleted else None
                    new_val = hist.added[0] if hist.added else getattr(obj, attr.key, None)
                    before[attr.key] = _json_safe(old_val)
                    after[attr.key] = _json_safe(new_val)
            if after:
                diff = {"before": before, "after": after, **after}
            else:
                diff = {
                    attr.key: _json_safe(getattr(obj, attr.key, None))
                    for attr in mapper.column_attrs
                }
        else:
            diff = {
                attr.key: _json_safe(getattr(obj, attr.key, None))
                for attr in mapper.column_attrs
            }
    except Exception:
        pass
    return diff


@event.listens_for(Session, "after_flush")
def _on_session_after_flush(session: Session, flush_context: Any) -> None:
    """Stage flushed ORM row mutations in session.info until session.commit() succeeds."""
    if session.info.get("_journal_internal"):
        return

    staged: list[CommittedMutation] = session.info.setdefault("_staged_mutations", [])

    for obj in session.new:
        tbl = getattr(getattr(obj, "__table__", None), "name", None)
        if not tbl or tbl in EXCLUDED_TABLES:
            continue
        staged.append(
            CommittedMutation(
                table_name=tbl,
                record_id=_extract_pk_str(obj),
                mutation_type="INSERT",
                state_diff=_extract_state_diff(obj, "INSERT"),
            )
        )

    for obj in session.dirty:
        tbl = getattr(getattr(obj, "__table__", None), "name", None)
        if not tbl or tbl in EXCLUDED_TABLES:
            continue
        if not session.is_modified(obj, include_collections=False):
            continue
        staged.append(
            CommittedMutation(
                table_name=tbl,
                record_id=_extract_pk_str(obj),
                mutation_type="UPDATE",
                state_diff=_extract_state_diff(obj, "UPDATE"),
            )
        )

    for obj in session.deleted:
        tbl = getattr(getattr(obj, "__table__", None), "name", None)
        if not tbl or tbl in EXCLUDED_TABLES:
            continue
        staged.append(
            CommittedMutation(
                table_name=tbl,
                record_id=_extract_pk_str(obj),
                mutation_type="DELETE",
                state_diff=_extract_state_diff(obj, "DELETE"),
            )
        )


@event.listens_for(Session, "after_rollback")
def _on_session_after_rollback(session: Session) -> None:
    """Discard any staged mutations when a transaction rolls back."""
    had_staged = bool(session.info.pop("_staged_mutations", None))
    tracker = _current_commit_tracker.get()
    if tracker is not None and had_staged:
        tracker.rolled_back_count += 1


def record_raw_dml_if_applicable(
    async_session: AsyncSession, statement: Any, result: Any
) -> None:
    """Capture non-ORM SQL INSERT/UPDATE/DELETE statements that affect >= 1 row."""
    sync_sess = async_session.sync_session
    if sync_sess.info.get("_journal_internal"):
        return
    sql_str = str(statement)
    match = _RAW_DML_RE.match(sql_str)
    if not match:
        return
    verb_raw, table_name = match.group(1).upper(), match.group(2).lower()
    if table_name in EXCLUDED_TABLES:
        return
    rowcount = getattr(result, "rowcount", None)
    if rowcount is not None and rowcount <= 0:
        return
    mut_type = (
        "INSERT"
        if verb_raw.startswith("INSERT")
        else ("UPDATE" if verb_raw.startswith("UPDATE") else "DELETE")
    )
    staged: list[CommittedMutation] = sync_sess.info.setdefault("_staged_mutations", [])
    staged.append(
        CommittedMutation(
            table_name=table_name,
            record_id=f"dml_rows:{rowcount if rowcount is not None else 1}",
            mutation_type=mut_type,
            state_diff={"rowcount": rowcount if rowcount is not None else 1},
        )
    )


def promote_session_commits(async_session: AsyncSession) -> list[CommittedMutation]:
    """
    Called immediately after `await session.commit()` succeeds (and BEFORE POST_COMMIT
    fault hooks execute) to promote staged mutations into the active InvocationCommitTracker.
    """
    sync_sess = async_session.sync_session
    staged: list[CommittedMutation] = sync_sess.info.pop("_staged_mutations", [])
    if not staged:
        return []
    now_ns = time.time_ns()
    for m in staged:
        m.committed_at_ns = now_ns
    tracker = _current_commit_tracker.get()
    if tracker is not None:
        tracker.record_committed(staged)
    return staged
