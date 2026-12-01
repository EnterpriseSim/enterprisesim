"""Unit and integration tests for execution-control runtime adapters (B0, B1, B1-Concise, B2, and B3-Gov)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from enterprisesim.benchmark import (
    AntigravityCLIAdapter,
    BenchmarkRunner,
    CodexCLIAdapter,
    EpisodeLoopbackBridge,
    OllamaExternalAgent,
    PermittedToolGateway,
    PilotReferenceAgent,
    build_agent_prompts,
    load_task_spec,
    normalize_baseline_arm,
)
from enterprisesim.benchmark.cli_adapters import (
    PROXY_SCRIPT_PATH,
    _AGY_PRETOOL_GATE_SOURCE,
    build_clean_cli_env,
)
from enterprisesim.benchmark.fixtures import PilotFixtureContext

FROZEN_V08_B0_PROMPT_SHA256 = "86631cb667c6c1761a1f8474dc67cc2508e2cfcfb6362dcc1a05feed35447204"


def _dummy_ctx() -> PilotFixtureContext:
    return PilotFixtureContext(
        task_id="CS01",
        fixture_name="cs01_initial",
        variant_id="default",
        scenario_id="NOMINAL",
        entity_refs={"ticket_id": 1, "customer_id": 15},
        baseline_metrics={},
        task_context_prompt="Update contact email for customer 15.",
        naturalistic_work_item_prompt="Ticket TICK-CS01-001: Update contact email.",
        operator_policy_handbook="Verify customer identity before updating contact records.",
    )


def test_arm_prompt_parity_and_b1_concise_separation() -> None:
    spec = load_task_spec("CS01")
    ctx = _dummy_ctx()

    sys_b0, usr_b0 = build_agent_prompts(spec, ctx, baseline_arm="B0")
    sys_b2_mw, usr_b2_mw = build_agent_prompts(spec, ctx, baseline_arm="B2-Middleware-Only")
    sys_b1, usr_b1 = build_agent_prompts(spec, ctx, baseline_arm="B1")
    sys_b2, usr_b2 = build_agent_prompts(spec, ctx, baseline_arm="B2")
    sys_b1c, usr_b1c = build_agent_prompts(spec, ctx, baseline_arm="B1-Concise")

    # 1. Exact SHA-256 preservation of v0.8.0 B0 prompt, shared identically by B2-Middleware-Only
    assert hashlib.sha256(sys_b0.encode("utf-8")).hexdigest() == FROZEN_V08_B0_PROMPT_SHA256
    assert sys_b2_mw == sys_b0
    assert usr_b2_mw == usr_b0 == usr_b1 == usr_b2 == usr_b1c

    # 2. B1 and B2 share the exact v0.8.0 checklist prompt
    assert sys_b1 == sys_b2
    assert "Operational Verification Checklist:" in sys_b1

    # 3. B1-Concise is strictly shorter than B1 while preserving core post-504/409 read rule
    assert len(sys_b1c) < len(sys_b1)
    assert "504/409" in sys_b1c
    assert "concise" in sys_b1c.lower()


def test_disclosure_cards_across_all_5_arms_and_3_harnesses() -> None:
    for arm in ("B0", "B1", "B1-Concise", "B2", "B2-Middleware-Only"):
        ol = OllamaExternalAgent(model="gemma4:12b", baseline_arm=arm, max_output_tokens=4096, num_ctx=32768)
        cd = CodexCLIAdapter(model="gpt-6-luna", baseline_arm=arm, reasoning_effort="medium")
        ag = AntigravityCLIAdapter(model="gemini-3.8-flash-medium", baseline_arm=arm, reasoning_effort="medium")

        for ad in (ol, cd, ag):
            card = ad.get_intervention_disclosure()
            assert card.baseline_arm == normalize_baseline_arm(arm)
            expected_mw = arm in ("B2", "B2-Middleware-Only")
            assert card.synthesizes_idempotency_keys is expected_mw
            assert card.propagates_expected_versions is expected_mw

        assert ol.get_intervention_disclosure().configured_num_ctx == 32768
        assert ol.get_intervention_disclosure().configured_max_output_tokens == 4096
        assert cd.get_intervention_disclosure().decoding_temperature is None
        assert ag.get_intervention_disclosure().decoding_temperature is None


def test_clean_cli_env_strips_database_and_api_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://secret:pass@localhost/db")
    monkeypatch.setenv("PGPASSWORD", "supersecret")
    monkeypatch.setenv("ENTERPRISESIM_INTERNAL", "hidden")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-stripped")
    monkeypatch.setenv("PYTHONPATH", "/opt/workspace/enterprisesim/src")

    clean = build_clean_cli_env(tmp_path)
    for forbidden in ("DATABASE_URL", "PGPASSWORD", "ENTERPRISESIM_INTERNAL", "OPENAI_API_KEY", "PYTHONPATH"):
        assert forbidden not in clean
    assert clean["TMPDIR"] == str(tmp_path)


def test_agy_pretool_gate_blocks_host_tools_and_allows_only_enterprisesim_mcp(tmp_path: Path) -> None:
    gate = tmp_path / "gate.py"
    gate.write_text(_AGY_PRETOOL_GATE_SOURCE, encoding="utf-8")
    audit = tmp_path / "blocked.jsonl"
    env = dict(os.environ)
    env["ESIM_PERMITTED_TOOLS_JSON"] = json.dumps(["get_ticket", "update_ticket_status"])
    env["ESIM_BLOCKED_AUDIT_PATH"] = str(audit)

    def _run_gate(tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        inp = json.dumps({"toolCall": {"name": tool_name, "args": args or {}}})
        res = subprocess.run(
            [sys.executable, str(gate)],
            input=inp,
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        return json.loads(res.stdout.strip())

    # Allowed benchmark MCP calls
    assert _run_gate("mcp_enterprisesim_get_ticket")["decision"] == "allow"
    assert _run_gate("get_ticket")["decision"] == "allow"
    assert _run_gate("call_mcp_tool", {"ServerName": "enterprisesim", "ToolName": "get_ticket"})["decision"] == "allow"

    # Blocked host, shell, filesystem, web, and foreign MCP tools
    for bad_tool, bad_args in [
        ("run_command", {"CommandLine": "cat ~/.codex/auth.json"}),
        ("read_file", {"Path": "/opt/workspace/enterprisesim-bench-design/tasks/northstar_commerce/CS01.yaml"}),
        ("view_file", {"AbsolutePath": "/etc/passwd"}),
        ("write_file", {"Path": "/tmp/pwn"}),
        ("search_web", {"query": "northstar"}),
        ("call_mcp_tool", {"ServerName": "rea_rea", "ToolName": "binary_overview"}),
        ("call_mcp_tool", {"ServerName": "arxiv", "ToolName": "search_papers"}),
    ]:
        out = _run_gate(bad_tool, bad_args)
        assert out["decision"] == "deny"

    logged = [json.loads(ln) for ln in audit.read_text().splitlines() if ln.strip()]
    assert len(logged) == 7


@pytest.mark.asyncio
async def test_loopback_bridge_and_mcp_stdio_proxy_e2e_with_runner() -> None:
    runner = BenchmarkRunner(worker_id="wsb_unit_proxy", cleanup_worker_db=True)
    spec = load_task_spec("CS01")
    # Verify full EpisodeLoopbackBridge + mcp_stdio_proxy subprocess JSON-RPC handshake on isolated DB
    from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
    from enterprisesim.config import benchmark_mode_context

    db_mgr = EpisodeDatabaseManager(seed=42, worker_id="wsb_unit_proxy", cleanup_on_exit=True)
    async with db_mgr.isolated_episode_scope():
        ctx = await seed_pilot_fixture("CS01")
        gw = PermittedToolGateway(
            task_spec=spec,
            transport="mcp",
            agent_id="test-mcp-proxy",
            fixture_ctx=ctx,
            enable_b2_client_protections=True,
            episode_id="ep-unit-proxy",
        )
        with benchmark_mode_context(True, episode_id="ep-unit-proxy"):
            async with EpisodeLoopbackBridge(gw) as bridge:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    str(PROXY_SCRIPT_PATH),
                    "--port",
                    str(bridge.port),
                    "--token",
                    bridge.token,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                assert proc.stdin is not None and proc.stdout is not None

                async def rpc(req_obj: dict[str, Any]) -> dict[str, Any]:
                    proc.stdin.write((json.dumps(req_obj) + "\n").encode("utf-8"))
                    await proc.stdin.drain()
                    line = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
                    return json.loads(line.decode("utf-8"))

                init_res = await rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
                assert init_res["result"]["serverInfo"]["name"] == "enterprisesim"

                list_res = await rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                listed_names = {t["name"] for t in list_res["result"]["tools"]}
                assert listed_names == set(spec.permitted_tools)

                # Permitted read call
                call_res = await rpc({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "list_tickets", "arguments": {}},
                })
                assert call_res["result"]["isError"] is False

                # Unpermitted tool call -> contained 403 via gateway
                forbidden_res = await rpc({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "process_refund", "arguments": {"order_id": 1, "amount": 10.0, "reason": "x"}},
                })
                assert forbidden_res["result"]["isError"] is True
                assert gw.tool_calls[-1].http_or_tool_status == 403

                proc.stdin.close()
                await proc.wait()
