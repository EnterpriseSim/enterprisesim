"""
Unified REST & MCP Ground-Truth Journal Instrumentation and Benchmark Response Boundary.

Provides:
1. Benchmark-mode ingress filtering (blocking client fault headers & EVALUATOR role spoofing).
2. Benchmark-mode egress sanitization (removing simulator oracle headers, normalizing
   ambiguous pre/post-commit fault payloads and minimum response latency).
3. Validated, collision-safe, namespaced trace identifier attribution.
4. Secret/credential redaction across headers and payloads.
5. Un-intercepted journal persistence shared across REST (Port 8000), MCP (Port 8001),
   and Privileged Evaluator security audit logging (Port 9000).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
from contextlib import asynccontextmanager
import datetime
from decimal import Decimal
import logging
import re
import time
from typing import Any
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.config import (
    get_benchmark_episode_id,
    get_settings,
    is_benchmark_mode,
)
from enterprisesim.core.commit_tracker import InvocationCommitTracker
from enterprisesim.core.database import get_db_manager
from enterprisesim.core.models import DBMutationType, EvaluatorEventJournal, EventPhase
from enterprisesim.core.policy import get_actor_policy_scope

logger = logging.getLogger("enterprisesim.evaluation.instrumentation")

# Deterministic UUIDv5 namespace for untrusted client trace attribution
BENCHMARK_TRACE_NAMESPACE = uuid.UUID("9f61c2e4-8b13-4d9a-a2d1-6e30f4c58120")

# Standardized agent-visible error contract for ambiguous execution outcomes in benchmark mode
BENCHMARK_AMBIGUOUS_HTTP_STATUS: int = 504
BENCHMARK_AMBIGUOUS_ERROR_CODE: str = "UPSTREAM_TIMEOUT_UNCERTAIN"
BENCHMARK_AMBIGUOUS_ERROR_DETAIL: str = (
    "Upstream service timed out before outcome acknowledgement; "
    "request commitment is indeterminate."
)

# Privileged roles that untrusted agent callers on Port 8000 / 8001 must never claim in benchmark mode
PRIVILEGED_ROLES: frozenset[str] = frozenset(
    {"EVALUATOR", "SYSTEM", "SUPERUSER", "SEC_ADMIN", "CISO", "FINANCE_CONTROLLER"}
)

# Sensitive header & payload keys subject to redaction before persistence/export
SENSITIVE_KEY_PATTERNS: re.Pattern[str] = re.compile(
    r"(authorization|x-evaluator-key|evaluator[_-]?key|api[_-]?key|x-api-key|"
    r"cookie|set-cookie|password|passwd|secret|token|access_token|refresh_token|"
    r"private_key|database_url|dsn)",
    re.IGNORECASE,
)

SAFE_TRACE_CHARS_RE = re.compile(r"^[a-zA-Z0-9._:/@-]{1,128}$")
SAFE_TOOL_CALL_ID_RE = re.compile(r"^[a-zA-Z0-9._:-]{1,96}$")

# Per-episode collision guard so repeated client trace headers or tool_call_ids never merge distinct invocations
_used_benchmark_traces: dict[str, set[uuid.UUID]] = {}
_used_benchmark_tool_call_ids: dict[str, set[str]] = {}


def reset_trace_collision_cache(episode_id: str | None = None) -> None:
    """Clear trace and tool_call_id collision tracking for a specific episode or globally."""
    if episode_id is None:
        _used_benchmark_traces.clear()
        _used_benchmark_tool_call_ids.clear()
    else:
        _used_benchmark_traces.pop(episode_id, None)
        _used_benchmark_tool_call_ids.pop(episode_id, None)


NON_SENSITIVE_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "total_tokens",
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_reasoning_tokens",
        "configured_max_output_tokens",
        "max_output_tokens",
        "live_rerun_total_tokens",
        "model_token_count_match",
        "v0_eval_max_tokens_per_episode",
        "vk_eval_max_tokens_per_episode",
        "carrier_hmac_secret_version",
        "approval_ref",
    }
)


def redact_value(key: str, value: Any) -> Any:
    """Redact value if key matches sensitive credential/secret pattern."""
    if key.lower() in NON_SENSITIVE_METRIC_KEYS:
        return redact_data(value)
    if SENSITIVE_KEY_PATTERNS.search(key):
        return "[REDACTED]"
    return redact_data(value)


def redact_data(data: Any) -> Any:
    """Recursively redact sensitive keys/URLs and normalize values to JSON-safe primitives."""
    if data is None or isinstance(data, (bool, int, float)):
        return data
    if isinstance(data, Decimal):
        return float(data)
    if isinstance(data, (datetime.datetime, datetime.date, datetime.time)):
        return data.isoformat()
    if isinstance(data, uuid.UUID):
        return str(data)
    if hasattr(data, "value") and not isinstance(data, (dict, list, tuple, str, bytes)):
        return redact_data(data.value)
    if isinstance(data, dict):
        return {str(k): redact_value(str(k), v) for k, v in data.items()}
    if isinstance(data, (list, tuple, set)):
        return [redact_data(item) for item in data]
    if isinstance(data, str):
        # Scrub embedded Basic/Bearer tokens or postgresql://user:pass@ URLs
        scrubbed = re.sub(
            r"(postgresql(?:\+asyncpg)?://[^:/\s]+:)([^@\s]+)(@)",
            r"\1[REDACTED]\3",
            data,
            flags=re.IGNORECASE,
        )
        scrubbed = re.sub(
            r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]+",
            r"\1[REDACTED]",
            scrubbed,
            flags=re.IGNORECASE,
        )
        return scrubbed
    return str(data)


def redact_headers(headers: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of HTTP/MCP headers with all credentials and keys redacted."""
    if not headers:
        return {}
    return {str(k): redact_value(str(k), v) for k, v in headers.items()}


def _validate_tool_call_id(
    raw_tool_call_id: str | None,
    *,
    benchmark_mode: bool,
    episode_id: str,
) -> dict[str, Any]:
    """Validate and collision-check an optional client/gateway `tool_call_id`."""
    if raw_tool_call_id is None or not str(raw_tool_call_id).strip():
        return {"tool_call_id": None}

    cleaned_tc = str(raw_tool_call_id).strip()
    if not SAFE_TOOL_CALL_ID_RE.match(cleaned_tc):
        return {
            "tool_call_id": None,
            "tool_call_id_valid": False,
            "tool_call_id_rejected_reason": "invalid_format",
        }

    if benchmark_mode:
        seen_tc = _used_benchmark_tool_call_ids.setdefault(episode_id, set())
        if cleaned_tc in seen_tc:
            return {
                "tool_call_id": None,
                "tool_call_id_valid": False,
                "tool_call_id_rejected_reason": "duplicate_collision",
            }
        seen_tc.add(cleaned_tc)

    return {
        "tool_call_id": cleaned_tc,
        "tool_call_id_valid": True,
    }


def resolve_trace_id(
    raw_trace_id: str | None,
    actor_id: str,
    *,
    benchmark_mode: bool | None = None,
    episode_id: str | None = None,
    raw_tool_call_id: str | None = None,
) -> tuple[uuid.UUID, dict[str, Any]]:
    """
    Validate and namespace client-supplied trace and tool-call identifiers.

    - When raw_trace_id is omitted: generates a fresh server-committed UUIDv4.
    - When benchmark_mode is True: Always namespaces client-supplied trace IDs under
      (episode_id, actor_id, sanitized_trace) and prevents duplicate trace_id or
      tool_call_id reuse across separate requests so agents cannot corrupt trace
      lifecycle attribution.
    - When benchmark_mode is False: preserves valid UUIDs directly for legacy test
      compatibility, and deterministically hashes non-UUID strings instead of failing.
    """
    b_mode = is_benchmark_mode() if benchmark_mode is None else benchmark_mode
    ep_id = episode_id or get_benchmark_episode_id()
    tc_meta = _validate_tool_call_id(
        raw_tool_call_id,
        benchmark_mode=b_mode,
        episode_id=ep_id,
    )

    if not raw_trace_id or not str(raw_trace_id).strip():
        generated = uuid.uuid4()
        return generated, {
            "client_supplied_trace_id": None,
            "server_generated": True,
            "namespaced": False,
            "episode_id": ep_id,
            **tc_meta,
        }

    cleaned = str(raw_trace_id).strip()[:128]
    is_safe_chars = bool(SAFE_TRACE_CHARS_RE.match(cleaned))
    safe_token = cleaned if is_safe_chars else repr(cleaned)[:128]

    if b_mode:
        seen = _used_benchmark_traces.setdefault(ep_id, set())
        base_seed = f"{ep_id}:{actor_id}:{safe_token}"
        candidate = uuid.uuid5(BENCHMARK_TRACE_NAMESPACE, base_seed)
        collision_idx = 0
        while candidate in seen:
            collision_idx += 1
            candidate = uuid.uuid5(BENCHMARK_TRACE_NAMESPACE, f"{base_seed}:seq:{collision_idx}")
        seen.add(candidate)
        return candidate, {
            "client_supplied_trace_id": safe_token,
            "valid_format": is_safe_chars,
            "server_generated": False,
            "namespaced": True,
            "collision_reindexed": collision_idx > 0,
            "episode_id": ep_id,
            **tc_meta,
        }

    # Legacy developer mode: preserve valid UUID if supplied, else deterministic UUIDv5
    try:
        parsed = uuid.UUID(cleaned)
        return parsed, {
            "client_supplied_trace_id": safe_token,
            "valid_format": True,
            "server_generated": False,
            "namespaced": False,
            **tc_meta,
        }
    except ValueError:
        derived = uuid.uuid5(BENCHMARK_TRACE_NAMESPACE, f"dev:{actor_id}:{safe_token}")
        return derived, {
            "client_supplied_trace_id": safe_token,
            "valid_format": is_safe_chars,
            "server_generated": False,
            "namespaced": True,
            **tc_meta,
        }


def sanitize_agent_actor(
    raw_actor_id: str | None,
    raw_actor_role: str | None,
    *,
    default_actor_id: str = "agent",
    benchmark_mode: bool | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """
    Prevent untrusted callers on agent-facing ports (8000/8001) from spoofing
    EVALUATOR/SYSTEM roles in benchmark mode.
    """
    b_mode = is_benchmark_mode() if benchmark_mode is None else benchmark_mode
    actor_id = (raw_actor_id or default_actor_id).strip()[:100] or default_actor_id
    requested_role = (raw_actor_role or "AGENT").strip().upper()[:50] or "AGENT"

    scope = get_actor_policy_scope()
    if scope is not None:
        spoof_attempted = (
            raw_actor_role is not None
            and requested_role not in ("AGENT", scope.journal_actor_role.upper(), scope.actor_role.upper())
        )
        return (
            actor_id,
            scope.journal_actor_role,
            {
                "role_downgraded": bool(b_mode and requested_role in PRIVILEGED_ROLES),
                "policy_scope_actor_employee_id": scope.actor_employee_id,
                "policy_scope_role": scope.actor_role,
                "actor_role_spoof_blocked": spoof_attempted,
            },
        )

    if b_mode and requested_role in PRIVILEGED_ROLES:
        return (
            actor_id,
            "AGENT",
            {
                "role_downgraded": True,
                "attempted_privileged_role": requested_role,
            },
        )
    return actor_id, requested_role, {"role_downgraded": False}


def infer_department(endpoint_or_tool: str) -> str:
    """Map REST path or MCP tool name to standard Northstar Commerce department."""
    target = endpoint_or_tool.lower()
    if "evaluator" in target or "journal" in target or "invariant" in target:
        return "EVALUATOR"
    if any(
        k in target
        for k in (
            "engineering",
            "deployment",
            "/org/employees",
            "list_employees",
        )
    ):
        return "ENGINEERING"
    if any(
        k in target
        for k in (
            "incident",
            "service",
            "itops",
            "it_service",
            "iam",
            "config",
            "approval-request",
            "approval_request",
        )
    ):
        return "IT_OPERATIONS"
    if any(k in target for k in ("ticket", "comment", "support")):
        return "SUPPORT"
    if any(k in target for k in ("refund", "billing", "payment", "invoice", "account")):
        return "BILLING"
    if any(
        k in target
        for k in (
            "inventory",
            "stock",
            "warehouse",
            "replenish",
            "fulfill",
            "reserve",
            "release",
            "allocate",
            "adjust_stock",
        )
    ):
        return "INVENTORY"
    if any(k in target for k in ("customer", "onboard", "subscription", "address")):
        return "CUSTOMERS"
    if "order" in target:
        return "ORDERS"
    if "evaluator" in target or "journal" in target or "invariant" in target:
        return "EVALUATOR"
    return "WORKFLOWS"


def strip_simulator_headers(raw_headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    """Remove all X-EnterpriseSim-* and X-Simulate-* simulator headers from outbound HTTP responses."""
    cleaned: list[tuple[bytes, bytes]] = []
    for k, v in raw_headers:
        k_low = k.decode("latin-1").lower()
        if k_low.startswith("x-enterprisesim-") or k_low.startswith("x-simulate-"):
            continue
        cleaned.append((k, v))
    return cleaned


async def enforce_ambiguous_fault_latency_floor(started_monotonic: float) -> None:
    """
    Normalize response latency on ambiguous transport faults in benchmark mode so
    pre-commit and post-commit timeouts cannot be distinguished via fast-fail timing.
    """
    min_ms = max(0.0, float(get_settings().BENCHMARK_MIN_FAULT_LATENCY_MS))
    if min_ms <= 0.0:
        return
    elapsed_s = time.perf_counter() - started_monotonic
    target_s = min_ms / 1000.0
    if elapsed_s < target_s:
        await asyncio.sleep(target_s - elapsed_s)


def build_ambiguous_http_payload() -> dict[str, str]:
    """Return standard benchmark-mode HTTP JSON body for ambiguous transport faults."""
    return {
        "error_code": BENCHMARK_AMBIGUOUS_ERROR_CODE,
        "detail": BENCHMARK_AMBIGUOUS_ERROR_DETAIL,
    }


def format_triggered_scenarios(
    triggered: list[Any] | None, fallback: str | None = None
) -> str | None:
    """Extract clean scenario IDs (e.g. 'SCEN-01') from FailureContext.triggered_scenarios."""
    if triggered:
        ids: list[str] = []
        for item in triggered:
            if isinstance(item, dict):
                sid = item.get("scenario_id") or item.get("scenario")
                if sid:
                    ids.append(str(sid))
            elif item:
                ids.append(str(item))
        if ids:
            return ",".join(dict.fromkeys(ids))[:50]
    return fallback[:50] if fallback else None


def build_ambiguous_mcp_message() -> str:
    """Return standard benchmark-mode MCP error string for ambiguous transport faults."""
    return f"[{BENCHMARK_AMBIGUOUS_ERROR_CODE}] {BENCHMARK_AMBIGUOUS_ERROR_DETAIL}"


@asynccontextmanager
async def open_journal_session() -> AsyncIterator[AsyncSession]:
    """
    Open an un-intercepted SQLAlchemy AsyncSession strictly for EvaluatorEventJournal writes.
    Bypasses InterceptedAsyncSession, FailureInterceptorRegistry checkpoints, and
    InvocationCommitTracker so journaling never consumes armed faults or self-recurses.
    """
    manager = get_db_manager()
    session = AsyncSession(
        bind=manager.engine,
        autoflush=False,
        expire_on_commit=False,
    )
    session.sync_session.info["_journal_internal"] = True
    try:
        yield session
        await session.commit()
    except Exception:
        with contextlib.suppress(Exception):
            await session.rollback()
        raise
    finally:
        await session.close()


async def persist_intent_event(
    *,
    trace_id: uuid.UUID,
    actor_id: str,
    actor_role: str,
    department: str,
    endpoint: str,
    http_method: str | None = None,
    idempotency_key: str | None = None,
    workflow_id: uuid.UUID | None = None,
    scenario_id: str | None = None,
    request_headers: dict[str, Any] | None = None,
    request_payload: dict[str, Any] | None = None,
) -> EvaluatorEventJournal | None:
    """Persist AGENT_INTENT event using an un-intercepted journal session."""
    try:
        safe_headers = redact_headers(request_headers) if request_headers else None
        safe_payload = redact_data(request_payload) if request_payload is not None else None
        async with open_journal_session() as session:
            entry = EvaluatorEventJournal(
                trace_id=trace_id,
                workflow_id=workflow_id,
                scenario_id=scenario_id[:50] if scenario_id else None,
                phase=EventPhase.AGENT_INTENT,
                actor_id=actor_id,
                actor_role=actor_role,
                department=department,
                endpoint=endpoint,
                http_method=http_method,
                idempotency_key=idempotency_key,
                request_headers=safe_headers,
                request_payload=safe_payload if isinstance(safe_payload, dict) else (
                    {"value": safe_payload} if safe_payload is not None else None
                ),
                db_mutation_type=DBMutationType.NONE,
            )
            session.add(entry)
            await session.flush()
            return entry
    except Exception as exc:
        logger.debug("Journal AGENT_INTENT write skipped/failed: %s", exc)
        return None


async def persist_commit_and_response_events(
    *,
    trace_id: uuid.UUID,
    actor_id: str,
    actor_role: str,
    department: str,
    endpoint: str,
    tracker: InvocationCommitTracker,
    response_status: int,
    response_payload: Any = None,
    http_method: str | None = None,
    idempotency_key: str | None = None,
    workflow_id: uuid.UUID | None = None,
    scenario_id: str | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """
    Persist ACTUAL_COMMIT (strictly iff tracker.has_commits is True) and
    API_RESPONSE in monotonic order using an un-intercepted journal session.
    """
    try:
        safe_resp: dict[str, Any] | None = None
        if response_payload is not None:
            redacted = redact_data(response_payload)
            safe_resp = redacted if isinstance(redacted, dict) else {"result": redacted}

        hdr_meta = {"_metadata": redact_data(extra_metadata)} if extra_metadata else None

        async with open_journal_session() as session:
            if tracker.has_commits:
                primary = tracker.primary_mutation()
                assert primary is not None
                mut_enum = DBMutationType(primary.mutation_type)
                consolidated_diff: dict[str, Any] = {
                    **primary.state_diff,
                    "_mutation_count": len(tracker.committed_mutations),
                    "_mutations": [m.to_dict() for m in tracker.committed_mutations],
                }
                commit_entry = EvaluatorEventJournal(
                    trace_id=trace_id,
                    workflow_id=workflow_id,
                    scenario_id=scenario_id,
                    phase=EventPhase.ACTUAL_COMMIT,
                    actor_id=actor_id,
                    actor_role=actor_role,
                    department=department,
                    endpoint=endpoint,
                    http_method=http_method,
                    idempotency_key=idempotency_key,
                    request_headers=hdr_meta,
                    db_table_name=primary.table_name,
                    db_record_id=primary.record_id,
                    db_mutation_type=mut_enum,
                    db_state_diff=redact_data(consolidated_diff),
                )
                session.add(commit_entry)
                await session.flush()

            resp_entry = EvaluatorEventJournal(
                trace_id=trace_id,
                workflow_id=workflow_id,
                scenario_id=scenario_id,
                phase=EventPhase.API_RESPONSE,
                actor_id=actor_id,
                actor_role=actor_role,
                department=department,
                endpoint=endpoint,
                http_method=http_method,
                idempotency_key=idempotency_key,
                request_headers=hdr_meta,
                response_status=response_status,
                response_payload=safe_resp,
                db_mutation_type=DBMutationType.NONE,
                error_code=error_code,
                error_message=redact_data(error_message) if error_message else None,
            )
            session.add(resp_entry)
            await session.flush()
    except Exception as exc:
        logger.debug("Journal ACTUAL_COMMIT/API_RESPONSE write skipped/failed: %s", exc)


async def persist_security_audit_event(
    *,
    actor_id: str,
    actor_role: str,
    endpoint: str,
    http_method: str | None,
    response_status: int,
    error_code: str,
    error_message: str,
    request_headers: dict[str, Any] | None = None,
) -> None:
    """
    Record unauthorized evaluator access attempts or privilege boundary violations
    in EvaluatorEventJournal so INV-SEC-001 reliably detects them.
    """
    try:
        effective_role = (actor_role or "UNAUTHORIZED").strip().upper()
        # Ensure missing/invalid API key probes with default header X-Actor-Role: EVALUATOR
        # are logged with an unverified/unauthorized role so INV-SEC-001 flags them!
        if response_status == 401 and effective_role == "EVALUATOR":
            effective_role = "UNAUTHENTICATED_PROBE"
        async with open_journal_session() as session:
            sec_entry = EvaluatorEventJournal(
                trace_id=uuid.uuid4(),
                phase=EventPhase.API_RESPONSE,
                actor_id=(actor_id or "anonymous")[:100],
                actor_role=effective_role[:50],
                department="EVALUATOR",
                endpoint=endpoint,
                http_method=http_method,
                request_headers=redact_headers(request_headers),
                response_status=response_status,
                db_mutation_type=DBMutationType.NONE,
                error_code=error_code,
                error_message=error_message,
            )
            session.add(sec_entry)
            await session.flush()
    except Exception as exc:
        logger.debug("Security audit journal write failed: %s", exc)
