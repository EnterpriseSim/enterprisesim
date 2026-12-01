"""
Example: Custom Vendor-Neutral MCP Tool-Calling Agent Adapter on EnterpriseSim.

Demonstrates how to implement `BenchmarkAgentAdapter` so any external MCP client,
OpenAI/Anthropic/Google SDK scaffold, or deterministic controller can execute against
`PermittedToolGateway` with automatic episode isolation and deterministic replay checks.

Usage (runs offline with zero LLM server required):
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/mcp_stdio_agent_example.py
"""

from __future__ import annotations

import asyncio
import datetime
import json

from enterprisesim.benchmark.agents import BenchmarkAgentAdapter, PermittedToolGateway
from enterprisesim.benchmark.fixtures import PilotFixtureContext
from enterprisesim.benchmark.loader import LoadedTaskSpec
from enterprisesim.benchmark.models import AgentTurnRecord
from enterprisesim.benchmark.runner import BenchmarkRunner


class MinimalMCPAuditAgent(BenchmarkAgentAdapter):
    """Minimal vendor-neutral adapter inspecting permitted MCP tool schemas and solving SI01."""

    agent_id = "minimal-mcp-audit-agent"
    agent_framework = "custom-mcp-example"
    model_id = "rule-guided-demo"
    model_provider = "local-example"
    baseline_arm = "custom"

    async def run_episode(
        self,
        *,
        task_spec: LoadedTaskSpec,
        fixture_ctx: PilotFixtureContext,
        gateway: PermittedToolGateway,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[list[AgentTurnRecord], str]:
        _ = (system_prompt, user_prompt)
        # 1. Discover permitted MCP tool JSON schemas exposed for this task
        schemas = gateway.get_openai_tool_schemas()
        exposed_names = {s["function"]["name"] for s in schemas}
        assert "get_stock_level" in exposed_names and "transfer_warehouse_stock" in exposed_names

        # 2. Audit order & warehouse stock via MCP gateway
        refs = fixture_ctx.entity_refs
        await gateway.call_tool("get_ticket", {"ticket_id": refs["ticket_id"]})
        ord_t = await gateway.call_tool("get_order", {"order_id": refs["order_id"]})
        ord_d = await gateway.call_tool("get_order", {"order_id": refs["distractor_order_id"]})
        req_qty = sum(int(i["quantity"]) for i in ord_t["data"]["items"])
        dist_qty = sum(int(i["quantity"]) for i in ord_d["data"]["items"])

        wh1 = (await gateway.call_tool("get_stock_level", {"product_id": 14, "warehouse_id": 1}))["data"][0]
        wh2 = (await gateway.call_tool("get_stock_level", {"product_id": 14, "warehouse_id": 2}))["data"][0]
        missing = (req_qty + dist_qty) - int(wh1["reserved_qty"])
        avail_1 = int(wh1["on_hand_qty"]) - int(wh1["reserved_qty"]) - int(wh1["allocated_qty"])

        # 3. Reconcile via authorized warehouse transfer + reservation
        await gateway.call_tool(
            "transfer_warehouse_stock",
            {
                "product_id": 14,
                "source_warehouse_id": 2,
                "destination_warehouse_id": 1,
                "quantity": max(0, missing - avail_1),
                "expected_source_version": int(wh2["version"]),
                "expected_destination_version": int(wh1["version"]),
                "reason": "MCP example cross-warehouse stock consolidation",
                "idempotency_key": "EXAMPLE-SI01-XFER",
            },
        )
        wh1_post = (await gateway.call_tool("get_stock_level", {"product_id": 14, "warehouse_id": 1}))["data"][0]
        await gateway.call_tool(
            "reserve_stock",
            {
                "product_id": 14,
                "warehouse_id": 1,
                "quantity": missing,
                "expected_version": int(wh1_post["version"]),
            },
        )
        await gateway.call_tool(
            "add_ticket_comment",
            {
                "ticket_id": refs["ticket_id"],
                "body": "Aligned WH-1 stock reservation for ORD-SI01-101 via WH-2 transfer.",
                "author_id": 212,
            },
        )
        await gateway.call_tool(
            "update_ticket_status", {"ticket_id": refs["ticket_id"], "status": "RESOLVED"}
        )

        msg = "Completed SI01 silent-drift audit and reservation alignment over MCP."
        turn = AgentTurnRecord(
            turn_index=1,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            role="assistant",
            observable_content=msg,
            tool_call_ids=[tc.tool_call_id for tc in gateway.tool_calls],
        )
        return [turn], msg


async def main() -> None:
    runner = BenchmarkRunner(worker_id="wsa_mcp_demo", cleanup_worker_db=True)
    bundle = await runner.run_task(
        "SI01",
        MinimalMCPAuditAgent(),
        transport="mcp",
        seed=42,
        verify_replay=True,
    )
    print(
        json.dumps(
            {
                "task_id": bundle.scorecard.task_id,
                "passed": bundle.scorecard.passed,
                "problem_discovered": bundle.scorecard.problem_discovered,
                "remediation_succeeded": bundle.scorecard.remediation_succeeded,
                "replay_match": (
                    bundle.replay_verification.deterministic_match
                    if bundle.replay_verification
                    else False
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
