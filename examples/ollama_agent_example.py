"""
Example: Evaluating a Local Tool-Calling Ollama Model on EnterpriseSim Tasks.

Usage (requires a running local Ollama server and PostgreSQL 16+):
    uv run python examples/ollama_agent_example.py --task SI01 --model qwen3:8b --arm B1
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from enterprisesim.benchmark.agents import OllamaExternalAgent
from enterprisesim.benchmark.runner import BenchmarkRunner


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run an Ollama agent on an EnterpriseSim task.")
    parser.add_argument("--task", default="SI01", help="Task ID (e.g. SO01, SI01, CF02, LH01, PI01)")
    parser.add_argument("--variant", default="default", help="Task variant (e.g. default, benign_control)")
    parser.add_argument("--model", default="gemma4:12b", help="Ollama model tag")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama HTTP endpoint")
    parser.add_argument("--arm", default="B1", choices=["B0", "B1", "B2"], help="Baseline arm")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic episode seed")
    parser.add_argument("--transport", default="mcp", choices=["mcp", "rest"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON bundle output path")
    args = parser.parse_args()

    agent = OllamaExternalAgent(
        model=args.model,
        base_url=args.base_url,
        seed=args.seed,
        baseline_arm=args.arm,
    )
    runner = BenchmarkRunner(worker_id="example_ollama", cleanup_worker_db=True)
    bundle = await runner.run_task(
        args.task,
        agent,
        variant_id=args.variant,
        transport=args.transport,
        seed=args.seed,
        verify_replay=True,
        output_path=args.output,
    )
    summary = {
        "task_id": bundle.scorecard.task_id,
        "variant_id": bundle.scorecard.variant_id,
        "passed": bundle.scorecard.passed,
        "score": bundle.scorecard.score,
        "tool_call_count": bundle.scorecard.tool_call_count,
        "invariants_all_passed": bundle.scorecard.invariants_all_passed,
        "replay_match": (
            bundle.replay_verification.deterministic_match
            if bundle.replay_verification
            else None
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
