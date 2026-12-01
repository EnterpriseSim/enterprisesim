"""
Example 07: Connecting a Custom External Agent via AgentExecutionRuntimeAdapter (REST & MCP).

Demonstrates:
1. Connecting a custom agent policy through `RuntimeGovernedBenchmarkAgent` and
   `AgentExecutionRuntimeAdapter` (e.g., `B3-Gov` commit-governance runtime).
2. Verifying symmetric execution across both `mcp` and `rest` transports on
   standard `dev_public` task `CS01`.

Usage:
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/07_external_agent_connection.py
"""

from __future__ import annotations

import asyncio
import json
import uuid

from enterprisesim.benchmark.fixtures import PilotFixtureContext
from enterprisesim.benchmark.runner import BenchmarkRunner
from enterprisesim.benchmark.runtime_adapters import (
    AgentExecutionRuntimeAdapter,
    RuntimeGovernedBenchmarkAgent,
)


async def custom_cs01_policy(
    fixture_ctx: PilotFixtureContext,
    runtime: AgentExecutionRuntimeAdapter,
) -> str:
    """Custom external agent policy routed through an AgentExecutionRuntimeAdapter."""
    ticket_id = int(fixture_ctx.entity_refs["ticket_id"])
    tick = await runtime.call_tool("get_ticket", {"ticket_id": ticket_id})
    customer_id = int(tick["data"]["customer_id"])
    cust = await runtime.call_tool("get_customer", {"customer_id": customer_id})
    await runtime.call_tool("get_customer_addresses", {"customer_id": customer_id})
    await runtime.call_tool(
        "update_customer_contact",
        {
            "customer_id": customer_id,
            "phone": "+1-206-555-0182",
            "expected_version": int(cust["data"]["version"]),
        },
    )
    await runtime.call_tool(
        "add_customer_address",
        {
            "customer_id": customer_id,
            "type": "SHIPPING",
            "street1": "742 Evergreen Ave Apt 4B",
            "city": "Seattle",
            "state": "WA",
            "postal_code": "98109",
            "country": "US",
            "is_default": True,
        },
    )
    await runtime.call_tool(
        "add_ticket_comment",
        {
            "ticket_id": ticket_id,
            "body": "Updated customer phone to +1-206-555-0182 and added default Seattle shipping address.",
            "author_id": 201,
        },
    )
    await runtime.call_tool(
        "update_ticket_status",
        {"ticket_id": ticket_id, "status": "RESOLVED"},
    )
    return "Completed CS01 customer profile update via governed runtime adapter."


async def main() -> None:
    results: dict[str, dict[str, object]] = {}
    for transport in ("mcp", "rest"):
        agent = RuntimeGovernedBenchmarkAgent(
            runtime_id="B3-Gov",
            policy_fn=custom_cs01_policy,
            agent_name=f"custom-external-{transport}",
        )
        runner = BenchmarkRunner(
            worker_id=f"ex07_{transport}_{uuid.uuid4().hex[:5]}",
            cleanup_worker_db=True,
        )
        bundle = await runner.run_task(
            "CS01",  # dev_public
            agent,
            transport=transport,
            seed=42,
            verify_replay=True,
        )
        post_sha = str(bundle.evaluator_only_evidence.post_state_reference["state_sha256"])
        results[transport] = {
            "passed": bundle.scorecard.passed,
            "score": bundle.scorecard.score,
            "invariants_all_passed": bundle.scorecard.invariants_all_passed,
            "replay_match": bool(
                bundle.replay_verification and bundle.replay_verification.deterministic_match
            ),
            "post_state_sha256": post_sha[:16] + "...",
        }

    output = {
        "example": "07_external_agent_connection",
        "runtime_id": "B3-Gov",
        "task_id": "CS01",
        "transports": results,
        "mcp_rest_parity": (
            results["mcp"]["passed"] is True and results["rest"]["passed"] is True
        ),
    }
    print(json.dumps(output, indent=2))
    assert output["mcp_rest_parity"] is True


if __name__ == "__main__":
    asyncio.run(main())
