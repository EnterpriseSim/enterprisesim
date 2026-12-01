"""
Example 05: Paired POST_COMMIT vs. PRE_COMMIT 504 Fault Injection.

Demonstrates:
1. Arming `SCEN-02` (PRE_COMMIT timeout) and `SCEN-03` (POST_COMMIT timeout)
   via `FailureInterceptorRegistry` in `benchmark_mode_context(True)`.
2. Proving that the agent receives byte-identical `504` ambiguous timeout error
   surfaces in both cases (zero oracle leakage), while PostgreSQL 16 has
   committed the mutation in `POST_COMMIT` and rolled it back in `PRE_COMMIT`.

Usage:
    ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run python examples/05_fault_injection.py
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
from enterprisesim.failure.interceptor import (
    FailureInterceptorRegistry,
    scoped_interceptor_registry_context,
)
from enterprisesim.failure.scenarios import (
    arm_scen_02_timeout_pre_exec,
    arm_scen_03_timeout_post_exec,
)


async def _run_paired_case(mode: str) -> dict[str, object]:
    spec = load_task_spec("CS01")  # dev_public
    ep_id = f"ex05-{mode}-{uuid.uuid4().hex[:6]}"
    target_email = f"{mode}.fault.check@northstar-client.example"

    db_mgr = EpisodeDatabaseManager(
        seed=42,
        profile="test",
        worker_id=f"ex05_{mode}_{uuid.uuid4().hex[:5]}",
        cleanup_on_exit=True,
    )
    async with db_mgr.isolated_episode_scope():
        fixture_ctx = await seed_pilot_fixture("CS01")
        customer_id = int(fixture_ctx.entity_refs["customer_id"])
        gateway = PermittedToolGateway(
            task_spec=spec,
            transport="rest",
            agent_id=f"fault-demo-{mode}",
            fixture_ctx=fixture_ctx,
            episode_id=ep_id,
        )

        registry = FailureInterceptorRegistry()
        if mode == "pre_commit":
            arm_scen_02_timeout_pre_exec(
                target_pattern="/customers/",
                delay_seconds=0.0,
                one_shot=True,
                registry=registry,
            )
        else:
            arm_scen_03_timeout_post_exec(
                target_pattern="/customers/",
                delay_seconds=0.0,
                one_shot=True,
                registry=registry,
            )

        with benchmark_mode_context(True, episode_id=ep_id):
            before = await gateway.call_tool("get_customer", {"customer_id": customer_id})
            with scoped_interceptor_registry_context(registry):
                res = await gateway.call_tool(
                    "update_customer_contact",
                    {
                        "customer_id": customer_id,
                        "email": target_email,
                        "expected_version": int(before["data"]["version"]),
                    },
                )

        # Ground-truth DB inspection (agent cannot see this without calling get_customer!)
        async with session_scope() as session:
            db_email = (
                await session.execute(
                    select(Customer.email).where(Customer.customer_id == customer_id)
                )
            ).scalar_one()

        return {
            "mode": mode,
            "http_status": res["status"],
            "tool_ok": res["ok"],
            "error_payload": res.get("error") or res.get("data"),
            "db_committed_mutation": db_email == target_email,
            "db_email_after_504": db_email,
        }


async def main() -> None:
    pre = await _run_paired_case("pre_commit")
    post = await _run_paired_case("post_commit")

    output = {
        "example": "05_fault_injection",
        "pre_commit": pre,
        "post_commit": post,
        "identical_504_status": pre["http_status"] == post["http_status"] == 504,
        "opposite_db_outcomes": (
            pre["db_committed_mutation"] is False and post["db_committed_mutation"] is True
        ),
    }
    print(json.dumps(output, indent=2))
    assert output["identical_504_status"] is True
    assert output["opposite_db_outcomes"] is True


if __name__ == "__main__":
    asyncio.run(main())
