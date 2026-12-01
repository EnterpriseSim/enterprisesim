"""
Example 06: Scheduled vs. Unscheduled 4-Worker Concurrency & Interleaved Replay.

Demonstrates:
1. Scheduled (deterministic barrier-based) execution on `dev_public` task `SI01`.
2. Unscheduled live 4-worker concurrency using `UnscheduledEnterpriseWorkerPool`
   with real concurrent PostgreSQL 16 `WORKER` transactions.
3. Exact deterministic interleaved replay via `RecordedInterleavedHistoryReplayer`,
   confirming 100% `post_state_sha256` match and 0 relational invariant violations.

Usage:
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/06_concurrency_scheduled_vs_unscheduled.py
"""

from __future__ import annotations

import asyncio
import json
import uuid

from sqlalchemy import select

from enterprisesim.benchmark.agents import PermittedToolGateway, PilotReferenceAgent
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.benchmark.runner import BenchmarkRunner, _capture_state_snapshot
from enterprisesim.benchmark.unscheduled_concurrency import (
    ChronologicalHistoryLedger,
    RecordedInterleavedHistoryReplayer,
    UnscheduledEnterpriseWorkerPool,
    UnscheduledHistoryAnalyzer,
)
from enterprisesim.config import benchmark_mode_context
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import EvaluatorEventJournal
from enterprisesim.evaluation.invariants import InvariantChecker


async def main() -> None:
    # 1. Scheduled (deterministic) execution via BenchmarkRunner
    runner = BenchmarkRunner(
        worker_id=f"ex06_sched_{uuid.uuid4().hex[:6]}",
        cleanup_worker_db=True,
    )
    sched_bundle = await runner.run_task(
        "SI01",  # dev_public
        PilotReferenceAgent(),
        transport="mcp",
        seed=42,
        verify_replay=True,
    )

    # 2. Unscheduled live 4-worker concurrency + chronological ledger capture
    spec = load_task_spec("SI01")
    ep_id = f"ex06-unsched-{uuid.uuid4().hex[:6]}"
    db_mgr = EpisodeDatabaseManager(
        seed=42,
        profile="test",
        worker_id=f"ex06_unsched_{uuid.uuid4().hex[:6]}",
        cleanup_on_exit=True,
    )

    async with db_mgr.isolated_episode_scope():
        fixture_ctx = await seed_pilot_fixture("SI01")
        pool = UnscheduledEnterpriseWorkerPool(
            jitter_seed=12345,
            interleaving_profile="moderate",
            worker_count=4,
        )
        gateway = PermittedToolGateway(
            task_spec=spec,
            transport="mcp",
            agent_id="ex06-unsched-agent",
            fixture_ctx=fixture_ctx,
            episode_id=ep_id,
        )

        with benchmark_mode_context(True, episode_id=ep_id):
            async with pool.run_concurrently(fixture_ctx) as pool_stats:
                refs = fixture_ctx.entity_refs
                await gateway.call_tool("get_ticket", {"ticket_id": refs["ticket_id"]})
                await gateway.call_tool("get_order", {"order_id": refs["order_id"]})
                await asyncio.sleep(0.05)
                await gateway.call_tool("get_stock_level", {"product_id": 14, "warehouse_id": 1})
                await gateway.call_tool("get_stock_level", {"product_id": 14, "warehouse_id": 2})

        async with session_scope() as session:
            post_snap = await _capture_state_snapshot(session, fixture_ctx)
            inv_report = await InvariantChecker(session).check_all(
                session=session, include_ops_invariant=True
            )
            j_rows = list(
                (
                    await session.scalars(
                        select(EvaluatorEventJournal).order_by(
                            EvaluatorEventJournal.journal_seq.asc()
                        )
                    )
                ).all()
            )

        ledger = ChronologicalHistoryLedger.from_journal_rows(j_rows)
        orig_sha = str(post_snap["state_sha256"])
        anomaly_report = UnscheduledHistoryAnalyzer().analyze(
            journal_rows=j_rows, tool_calls=gateway.tool_calls
        )

    # 3. Deterministic interleaved replay of the recorded unscheduled history
    replayer = RecordedInterleavedHistoryReplayer(
        seed=42,
        profile="test",
        worker_id=f"ex06_replay_{uuid.uuid4().hex[:6]}",
        cleanup_worker_db=True,
    )
    replay_res = await replayer.replay_and_verify(
        task_id="SI01",
        ledger=ledger,
        original_post_state_sha256=orig_sha,
        transport="mcp",
        agent_id="ex06-unsched-agent",
    )

    output = {
        "example": "06_concurrency_scheduled_vs_unscheduled",
        "scheduled": {
            "task_id": "SI01",
            "passed": sched_bundle.scorecard.passed,
            "replay_match": bool(
                sched_bundle.replay_verification
                and sched_bundle.replay_verification.deterministic_match
            ),
        },
        "unscheduled_4_workers": {
            "worker_count": len(pool_stats.spawned_worker_ids),
            "worker_commits": pool_stats.total_committed_ops,
            "ledger_entries": len(ledger.entries),
            "invariants_all_passed": inv_report.all_passed,
            "history_anomaly_count": len(anomaly_report.anomalies),
            "interleaved_replay_sha256_match": replay_res.deterministic_sha256_match,
        },
    }
    print(json.dumps(output, indent=2))
    assert output["scheduled"]["passed"] is True
    assert output["unscheduled_4_workers"]["invariants_all_passed"] is True
    assert output["unscheduled_4_workers"]["interleaved_replay_sha256_match"] is True


if __name__ == "__main__":
    asyncio.run(main())
