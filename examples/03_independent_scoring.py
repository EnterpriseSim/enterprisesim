"""
Example 03: Independent Zero-LLM-Judge Scoring, 8 Global Invariants & Causal Journal.

Demonstrates:
1. Committed SQL-backed task assertions (zero LLM-as-a-judge) on `dev_public`
   task `SO01`.
2. Running all 8 declarative global relational invariants (`InvariantChecker`)
   directly against PostgreSQL 16.
3. Auditing the append-only 4-phase `EvaluatorEventJournal` causal log.

Usage:
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/03_independent_scoring.py
"""

from __future__ import annotations

import asyncio
import json
import uuid

from sqlalchemy import func, select

from enterprisesim.benchmark.agents import PilotReferenceAgent
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.runner import BenchmarkRunner
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import EvaluatorEventJournal
from enterprisesim.evaluation.invariants import InvariantChecker


async def main() -> None:
    # Part A: Run standard dev_public task SO01 and inspect SQL assertions
    runner = BenchmarkRunner(
        worker_id=f"ex03_run_{uuid.uuid4().hex[:6]}",
        cleanup_worker_db=True,
    )
    bundle = await runner.run_task(
        "SO01",
        PilotReferenceAgent(),
        transport="mcp",
        seed=42,
    )

    # Part B: Run InvariantChecker & inspect EvaluatorEventJournal directly on an episode DB
    db_mgr = EpisodeDatabaseManager(
        seed=42,
        profile="test",
        worker_id=f"ex03_inv_{uuid.uuid4().hex[:6]}",
        cleanup_on_exit=True,
    )
    async with db_mgr.isolated_episode_scope():
        await seed_pilot_fixture("SO01")
        async with session_scope() as session:
            inv_report = await InvariantChecker(session).check_all(
                session=session, include_ops_invariant=True
            )
            journal_count = (
                await session.execute(select(func.count()).select_from(EvaluatorEventJournal))
            ).scalar_one()

    output = {
        "example": "03_independent_scoring",
        "task_id": bundle.scorecard.task_id,
        "passed": bundle.scorecard.passed,
        "llm_judge_used": False,
        "sql_assertion_count": bundle.scorecard.assertions_total,
        "sql_assertions_passed": bundle.scorecard.assertions_passed,
        "global_invariants_checked": inv_report.total_rules_checked,
        "global_invariants_all_passed": inv_report.all_passed,
        "invariant_ids": list(inv_report.rules_passed),
        "seeded_journal_events": int(journal_count),
        "episode_journal_events_in_bundle": len(bundle.evaluator_only_evidence.journal_events),
    }
    print(json.dumps(output, indent=2))
    assert bundle.scorecard.passed is True
    assert inv_report.all_passed is True
    assert inv_report.total_rules_checked == 8


if __name__ == "__main__":
    asyncio.run(main())
