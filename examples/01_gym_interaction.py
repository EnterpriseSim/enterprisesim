"""
Example 01: Stateful Virtual Enterprise Gym Interaction (PostgreSQL 16).

Demonstrates:
1. Isolated PostgreSQL 16 episode reset via `EpisodeDatabaseManager`.
2. Loading a standard `dev_public` task (`CS01`) and invoking permitted tools
   through `PermittedToolGateway` (MCP transport).
3. Inspecting committed PostgreSQL 16 relational state directly via SQLAlchemy.

Usage:
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/01_gym_interaction.py
"""

from __future__ import annotations

import asyncio
import json
import uuid

from sqlalchemy import select

from enterprisesim.benchmark.agents import PermittedToolGateway
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.config import benchmark_mode_context
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import Customer


async def main() -> None:
    task_id = "CS01"  # dev_public standard task
    spec = load_task_spec(task_id)
    episode_id = f"ex01-{uuid.uuid4().hex[:8]}"

    db_mgr = EpisodeDatabaseManager(
        seed=42,
        profile="test",
        worker_id=f"ex01_{uuid.uuid4().hex[:6]}",
        cleanup_on_exit=True,
    )

    async with db_mgr.isolated_episode_scope():
        fixture_ctx = await seed_pilot_fixture(task_id)
        gateway = PermittedToolGateway(
            task_spec=spec,
            transport="mcp",
            agent_id="example-gym-agent",
            fixture_ctx=fixture_ctx,
            episode_id=episode_id,
        )

        # Inspect exposed tool schemas (evaluator tools are automatically stripped)
        tool_names = sorted(s["function"]["name"] for s in gateway.get_openai_tool_schemas())
        customer_id = int(fixture_ctx.entity_refs["customer_id"])

        with benchmark_mode_context(True, episode_id=episode_id):
            before = await gateway.call_tool("get_customer", {"customer_id": customer_id})
            update_res = await gateway.call_tool(
                "update_customer_contact",
                {
                    "customer_id": customer_id,
                    "email": "verified.contact@northstar-client.example",
                    "expected_version": int(before["data"]["version"]),
                },
            )
            after = await gateway.call_tool("get_customer", {"customer_id": customer_id})

        # Verify committed committed PostgreSQL 16 state directly
        async with session_scope() as session:
            db_row = (
                await session.execute(select(Customer).where(Customer.customer_id == customer_id))
            ).scalar_one()
            committed_email = db_row.email

        output = {
            "example": "01_gym_interaction",
            "task_id": task_id,
            "evaluation_split": spec.evaluation_split,
            "permitted_tool_count": len(tool_names),
            "customer_id": customer_id,
            "email_before": before["data"]["email"],
            "update_ok": update_res["ok"],
            "email_after_tool": after["data"]["email"],
            "email_in_postgres": committed_email,
            "db_matches_tool_view": committed_email == after["data"]["email"],
        }
        print(json.dumps(output, indent=2))
        assert output["update_ok"] is True
        assert output["db_matches_tool_view"] is True


if __name__ == "__main__":
    asyncio.run(main())
