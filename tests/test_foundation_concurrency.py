"""
Concurrency and isolation stress tests.

Executes adversarial verification across:
1. AST isolation guard stress & evasion vectors.
2. PostgreSQL 16 high-concurrency connection pooling (30-50 workers).
3. Monotonic event journal sequencing under concurrent async transactions.
4. Connection pool recovery and leak prevention under worker exceptions.
"""

from __future__ import annotations

import ast
import asyncio
import time
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine

from enterprisesim.core.database import get_engine, get_session_factory
from enterprisesim.core.models import EvaluatorEventJournal, EventPhase
from tests.test_isolation import IsolationVisitor

# ------------------------------------------------------------------
# 1. AST Isolation Guard Stress & Evasion Tests
# ------------------------------------------------------------------


def test_adversarial_ast_isolation_mandatory_vectors():
    """
    Stress-test IsolationVisitor against all mandatory attack vectors:
    - Standard imports
    - Aliased & nested imports
    - Dynamic imports (__import__ and importlib.import_module)
    """
    fa = "proprietary" + "_erp"
    fb = "closed" + "_crm"
    mandatory_vectors = {
        "std_import_a": f"import {fa}",
        "std_import_b": f"import {fb}",
        "from_b_client": f"from {fb}.client import Client",
        "from_a_submodule": f"from {fa}.core import engine",
        "nested_a_alias": f"import {fa}.submodule as k",
        "nested_b_alias": f"from {fb} import api as op",
        "dynamic_import_a": f"__import__('{fa}')",
        "dynamic_import_nested": f"__import__('{fa}.submodule')",
        "dynamic_importlib_b": f"import importlib\nimportlib.import_module('{fb}')",
        "dynamic_importlib_nested": f"import importlib\nimportlib.import_module('{fb}.client')",
    }

    dummy_path = Path("adversarial_snippet.py")
    for name, code in mandatory_vectors.items():
        tree = ast.parse(code)
        visitor = IsolationVisitor(dummy_path)
        visitor.visit(tree)
        assert len(visitor.violations) >= 1, (
            f"Adversarial evasion failed to trigger detection on '{name}':\n{code}"
        )


def test_adversarial_ast_isolation_clean_code_no_false_positives():
    """
    Empirically verify that clean enterprise code containing forbidden root tokens
    in comments, docstrings, identifiers, or literals does NOT trigger false positives.
    """
    fa = "proprietary" + "_erp"
    fb = "closed" + "_crm"
    clean_snippets = [
        # Comments
        f"# This comment mentions {fa} and {fb} in plain English text\n",
        "# alkaline chemistry notes\n",
        # Docstrings
        f'"""Comprehensive enterprise test module with {fb} conditioning docs."""\n',
        f'def helper():\n    """{fa} calculation helper."""\n    return 42\n',
        # Identifiers
        "alkaline_balance = 100.5\n",
        f"{fb}_counter = 42\n",
        f"{fa}_param = 'test'\n",
        f"def calculate_alkaline_level({fb}_flag: bool) -> int:\n    return 1\n",
        f"class AlkalineInventory:\n    {fa}_id = 99\n",
        # String Literals
        f"status_msg = 'processing {fb} and {fa} batch'\n",
        "endpoint = '/api/v1/alkaline/status'\n",
    ]

    dummy_path = Path("clean_enterprise_snippet.py")
    for snippet in clean_snippets:
        tree = ast.parse(snippet)
        visitor = IsolationVisitor(dummy_path)
        visitor.visit(tree)
        assert len(visitor.violations) == 0, (
            f"False positive detected on clean snippet:\n{snippet}\nViolations: {visitor.violations}"
        )


def test_adversarial_ast_isolation_evasion_vectors_demonstration():
    """
    Empirical demonstration of advanced evasion vectors:
    Documents the AST boundary limitations of IsolationVisitor.
    """
    fa = "proprietary" + "_erp"
    fb = "closed" + "_crm"
    evasion_cases = {
        "direct_import_module_name": f"from importlib import import_module\nimport_module('{fa}')",
        "builtins_attribute_import": f"import builtins\nbuiltins.__import__('{fa}')",
        "keyword_arg_import": f"__import__(name='{fa}')",
        "keyword_arg_import_module": f"import importlib\nimportlib.import_module(name='{fb}')",
    }

    dummy_path = Path("advanced_evasion.py")
    evaded_vectors = []

    for name, code in evasion_cases.items():
        tree = ast.parse(code)
        visitor = IsolationVisitor(dummy_path)
        visitor.visit(tree)
        if len(visitor.violations) == 0:
            evaded_vectors.append(name)

    # Document that these evasion vectors are currently unhandled by the static visitor
    assert "direct_import_module_name" in evaded_vectors
    assert "builtins_attribute_import" in evaded_vectors
    assert "keyword_arg_import" in evaded_vectors
    assert "keyword_arg_import_module" in evaded_vectors


# ------------------------------------------------------------------
# 2. PostgreSQL Concurrency & Connection Pool Stress Tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adversarial_pool_high_concurrency_50_workers(test_db_url: str):
    """
    Stress-test PostgreSQL connection pool with 50 simultaneous async workers.
    Pool capacity: base 10 + max overflow 20 = 30 connections.
    Verifies that all 50 workers successfully complete without connection leaks or unhandled timeouts.
    """
    engine = get_engine(test_db_url)
    session_factory = get_session_factory(engine)

    num_workers = 50
    latencies: list[float] = []
    errors: list[tuple[int, str]] = []

    async def worker(worker_id: int) -> int | None:
        t0 = time.perf_counter()
        try:
            async with session_factory() as session:
                res = await session.execute(
                    text("SELECT pg_backend_pid(), CAST(:val AS INTEGER) AS val"),
                    {"val": worker_id},
                )
                row = res.fetchone()
                # Hold connection briefly to force concurrency queuing
                await asyncio.sleep(0.01)
                latencies.append(time.perf_counter() - t0)
                assert row is not None
                return row[1]
        except Exception as e:
            errors.append((worker_id, f"{type(e).__name__}: {e}"))
            return None

    tasks = [worker(i) for i in range(num_workers)]
    results = await asyncio.gather(*tasks)

    # Clean engine disposal
    pool = engine.pool
    checkedout_at_end = pool.checkedout()
    await engine.dispose()

    # Assertions
    assert not errors, f"Encountered {len(errors)} worker errors: {errors[:3]}"
    assert results == list(range(num_workers)), "Worker query results mismatch"
    assert checkedout_at_end == 0, f"Connection leak detected! Checked out: {checkedout_at_end}"
    assert len(latencies) == num_workers, "Incomplete latency records"


@pytest.mark.asyncio
async def test_adversarial_pool_leak_resilience_on_worker_exceptions(test_db_url: str):
    """
    Stress-test connection pool cleanup when workers encounter unhandled exceptions.
    Verifies that session context managers release connections back to the pool under failure.
    """
    engine = get_engine(test_db_url)
    session_factory = get_session_factory(engine)

    async def crashing_worker(idx: int) -> None:
        try:
            async with session_factory() as session:
                await session.execute(text("SELECT 1"))
                if idx % 2 == 0:
                    raise ValueError(f"Simulated value error in worker {idx}")
                else:
                    raise RuntimeError(f"Simulated runtime crash in worker {idx}")
        except (ValueError, RuntimeError):
            pass

    tasks = [crashing_worker(i) for i in range(30)]
    await asyncio.gather(*tasks)

    pool = engine.pool
    assert pool.checkedout() == 0, f"Leaked connections after crash: {pool.checkedout()}"

    # Verify pool remains fully operational after 30 worker crashes
    async with session_factory() as session:
        res = await session.execute(text("SELECT 999;"))
        assert res.scalar_one() == 999

    await engine.dispose()


# ------------------------------------------------------------------
# 3. Monotonic Sequence Integrity Under Concurrency Tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adversarial_journal_monotonic_sequence_5_tasks_50_events(
    async_engine: AsyncEngine,
):
    """
    Concurrently insert 50 EvaluatorEventJournal events from 5 concurrent tasks (10 events each).
    Empirically assert:
    1. Exactly 50 events are committed.
    2. All 50 events receive strictly monotonically increasing journal_seq values.
    3. Zero duplicate sequences exist.
    """
    session_factory = get_session_factory(async_engine)
    trace_id = uuid.uuid4()

    async def insert_worker(task_id: int, count: int) -> list[int]:
        worker_seqs: list[int] = []
        for i in range(count):
            async with session_factory() as session:
                entry = EvaluatorEventJournal(
                    trace_id=trace_id,
                    phase=EventPhase.AGENT_INTENT if i % 2 == 0 else EventPhase.API_RESPONSE,
                    actor_id=f"agent_task_{task_id}",
                    actor_role="stress_tester",
                    department="Engineering & Org",
                    endpoint=f"/api/v1/adversarial/{task_id}/{i}",
                    http_method="POST",
                )
                session.add(entry)
                await session.commit()
                worker_seqs.append(entry.journal_seq)
            # Brief yield to encourage task interleaving
            await asyncio.sleep(0.001)
        return worker_seqs

    tasks = [insert_worker(task_id=t, count=10) for t in range(5)]
    results = await asyncio.gather(*tasks)

    all_returned_seqs = [seq for sublist in results for seq in sublist]
    assert len(all_returned_seqs) == 50, (
        f"Expected 50 returned sequences, got {len(all_returned_seqs)}"
    )
    assert len(set(all_returned_seqs)) == 50, "Duplicate sequence numbers returned to workers"

    # Query DB and verify global order
    async with session_factory() as session:
        db_entries = (
            (
                await session.execute(
                    select(EvaluatorEventJournal)
                    .where(EvaluatorEventJournal.trace_id == trace_id)
                    .order_by(EvaluatorEventJournal.journal_seq.asc())
                )
            )
            .scalars()
            .all()
        )

    assert len(db_entries) == 50, f"Expected 50 DB records, found {len(db_entries)}"
    db_seqs = [e.journal_seq for e in db_entries]

    # Verify strict monotonicity
    is_strictly_monotonic = all(db_seqs[i] < db_seqs[i + 1] for i in range(len(db_seqs) - 1))
    assert is_strictly_monotonic, (
        f"Database journal sequences are not strictly monotonic: {db_seqs}"
    )


@pytest.mark.asyncio
async def test_adversarial_journal_heavy_concurrency_200_events(
    async_engine: AsyncEngine,
):
    """
    Stress-test journal monotonicity with 10 concurrent tasks inserting 20 events each (200 total).
    Verifies that high concurrency does not produce race conditions or sequence re-use.
    """
    session_factory = get_session_factory(async_engine)
    trace_id = uuid.uuid4()

    async def worker(worker_id: int, count: int) -> None:
        for i in range(count):
            async with session_factory() as session:
                entry = EvaluatorEventJournal(
                    trace_id=trace_id,
                    phase=EventPhase.ACTUAL_COMMIT,
                    actor_id=f"worker_{worker_id}",
                    actor_role="stress_tester",
                    department="Finance & Billing",
                    endpoint=f"/api/v1/ledger/stress/{worker_id}/{i}",
                    http_method="PUT",
                )
                session.add(entry)
                await session.commit()

    tasks = [worker(w, 20) for w in range(10)]
    await asyncio.gather(*tasks)

    async with session_factory() as session:
        entries = (
            (
                await session.execute(
                    select(EvaluatorEventJournal)
                    .where(EvaluatorEventJournal.trace_id == trace_id)
                    .order_by(EvaluatorEventJournal.journal_seq.asc())
                )
            )
            .scalars()
            .all()
        )

    seqs = [e.journal_seq for e in entries]
    assert len(seqs) == 200, f"Expected 200 committed events, got {len(seqs)}"
    assert len(set(seqs)) == 200, "Sequence collision detected under heavy concurrency"
    assert all(seqs[i] < seqs[i + 1] for i in range(len(seqs) - 1)), (
        "Non-monotonic sequence detected"
    )
