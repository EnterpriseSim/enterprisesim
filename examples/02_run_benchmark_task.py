"""
Example 02: Running a Standard `dev_public` Benchmark Task.

Demonstrates:
1. Executing a standard `dev_public` benchmark task (`SI01`: Silent Order-Warehouse
   Reservation Drift Reconciliation) using `BenchmarkRunner` and `PilotReferenceAgent`.
2. Inspecting the resulting `BenchmarkRunBundle` scorecard, tool call count,
   and relational invariant status.

Usage:
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/02_run_benchmark_task.py
"""

from __future__ import annotations

import asyncio
import json
import uuid

from enterprisesim.benchmark.agents import PilotReferenceAgent
from enterprisesim.benchmark.runner import BenchmarkRunner


async def main() -> None:
    runner = BenchmarkRunner(
        worker_id=f"ex02_{uuid.uuid4().hex[:6]}",
        cleanup_worker_db=True,
    )
    bundle = await runner.run_task(
        "SI01",  # dev_public standard task
        PilotReferenceAgent(),
        transport="mcp",
        seed=42,
        verify_replay=False,
    )

    sc = bundle.scorecard
    post_sha = str(bundle.evaluator_only_evidence.post_state_reference["state_sha256"])
    summary = {
        "example": "02_run_benchmark_task",
        "task_id": sc.task_id,
        "variant_id": sc.variant_id,
        "transport": bundle.identity.transport,
        "passed": sc.passed,
        "score": sc.score,
        "problem_discovered": sc.problem_discovered,
        "remediation_succeeded": sc.remediation_succeeded,
        "invariants_all_passed": sc.invariants_all_passed,
        "tool_call_count": sc.tool_call_count,
        "post_state_sha256": post_sha[:16] + "...",
    }
    print(json.dumps(summary, indent=2))
    assert sc.passed is True
    assert sc.invariants_all_passed is True


if __name__ == "__main__":
    asyncio.run(main())
