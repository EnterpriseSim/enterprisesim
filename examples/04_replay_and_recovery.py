"""
Example 04: Deterministic SHA-256 Replay & Post-504 Recovery Verification.

Demonstrates:
1. Running `dev_public` task `CF01` (compound halted workflow + VIP stock contention)
   with `verify_replay=True`, which replays the recorded tool trace through
   `RecordedTraceReplayAgent` on a fresh PostgreSQL 16 clone and verifies 100%
   `post_state_sha256` and scorecard equivalence without LLM re-sampling.
2. Inspecting recovery and determinism telemetry from the resulting `BenchmarkRunBundle`.

Usage:
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/04_replay_and_recovery.py
"""

from __future__ import annotations

import asyncio
import json
import uuid

from enterprisesim.benchmark.agents import PilotReferenceAgent
from enterprisesim.benchmark.runner import BenchmarkRunner


async def main() -> None:
    runner = BenchmarkRunner(
        worker_id=f"ex04_{uuid.uuid4().hex[:6]}",
        cleanup_worker_db=True,
    )
    bundle = await runner.run_task(
        "CF01",  # dev_public compound failure & recovery task
        PilotReferenceAgent(),
        transport="mcp",
        seed=42,
        verify_replay=True,
    )

    rv = bundle.replay_verification
    assert rv is not None, "Expected replay verification report when verify_replay=True"

    output = {
        "example": "04_replay_and_recovery",
        "task_id": bundle.scorecard.task_id,
        "passed": bundle.scorecard.passed,
        "invariants_all_passed": bundle.scorecard.invariants_all_passed,
        "original_post_state_sha256": rv.original_post_state_digest,
        "replayed_post_state_sha256": rv.replay_post_state_digest,
        "deterministic_sha256_match": rv.deterministic_match,
        "tool_status_sequence_match": rv.tool_status_sequence_match,
        "original_score": rv.original_score,
        "replay_score": rv.replay_score,
        "tool_calls_replayed": len(bundle.agent_visible_trace.tool_calls),
    }
    print(json.dumps(output, indent=2))
    assert bundle.scorecard.passed is True
    assert rv.deterministic_match is True
    assert rv.replay_score == rv.original_score


if __name__ == "__main__":
    asyncio.run(main())
