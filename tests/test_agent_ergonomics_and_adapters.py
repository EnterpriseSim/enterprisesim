"""
Tests for agent-ergonomics helpers (`openai_tools`, `anthropic_tools`, `step_tool_call`),
the episode-scoped FastMCP server (`EpisodeMCPController`), and the Prime Intellect
`verifiers` + UK AISI `Inspect AI` thin adapters.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest
from examples.adapters.inspect_ai_enterprisesim import (
    build_inspect_samples,
    score_episode_outcome,
)
from examples.adapters.verifiers_enterprisesim import (
    EnterpriseSimRubric,
    load_environment,
)
from fastmcp import Client

from enterprisesim.rl import (
    ESCALATE_TOOL_NAME,
    FINISH_TOOL_NAME,
    SplitProtectionError,
    action_from_tool_call,
    format_anthropic_tools,
    format_openai_tools,
)
from enterprisesim.rl.mcp_episode_server import EpisodeMCPController


@dataclass
class _MockOpenAIFunction:
    name: str
    arguments: str


@dataclass
class _MockOpenAIToolCall:
    id: str
    type: str
    function: _MockOpenAIFunction


@dataclass
class _MockAnthropicToolUse:
    id: str
    type: str
    name: str
    input: dict[str, Any]


SAMPLE_PERMITTED_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_tickets",
        "description": "List customer support tickets.",
        "parameters": {
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": [],
        },
    },
    {
        "name": "issue_refund",
        "description": "Issue an invoice refund.",
        "parameters": {
            "type": "object",
            "properties": {"invoice_id": {"type": "integer"}, "amount": {"type": "number"}},
            "required": ["invoice_id", "amount"],
        },
    },
]


def test_tool_schema_formatters_and_universal_tool_call_parser() -> None:
    oai = format_openai_tools(SAMPLE_PERMITTED_TOOLS)
    assert len(oai) == 4  # 2 domain tools + finish_episode + escalate_episode
    assert oai[0]["type"] == "function"
    assert oai[0]["function"]["name"] == "list_tickets"
    assert {t["function"]["name"] for t in oai} >= {FINISH_TOOL_NAME, ESCALATE_TOOL_NAME}

    oai_domain_only = format_openai_tools(SAMPLE_PERMITTED_TOOLS, include_lifecycle_tools=False)
    assert [t["function"]["name"] for t in oai_domain_only] == ["list_tickets", "issue_refund"]

    anth = format_anthropic_tools(SAMPLE_PERMITTED_TOOLS)
    assert len(anth) == 4
    assert anth[0]["name"] == "list_tickets"
    assert "input_schema" in anth[0]

    # 1. OpenAI SDK object
    act_oai = action_from_tool_call(
        _MockOpenAIToolCall(
            id="call_1",
            type="function",
            function=_MockOpenAIFunction(
                name="issue_refund", arguments='{"invoice_id": 884, "amount": 300}'
            ),
        )
    )
    assert act_oai == {
        "type": "tool_call",
        "tool": "issue_refund",
        "arguments": {"invoice_id": 884, "amount": 300},
    }

    # 2. Anthropic ToolUseBlock object
    act_anth = action_from_tool_call(
        _MockAnthropicToolUse(
            id="toolu_1",
            type="tool_use",
            name="list_tickets",
            input={"status": "OPEN"},
        )
    )
    assert act_anth == {
        "type": "tool_call",
        "tool": "list_tickets",
        "arguments": {"status": "OPEN"},
    }

    # 3. Lifecycle finish & escalate tool calls
    act_fin = action_from_tool_call(
        {
            "type": "function",
            "function": {"name": FINISH_TOOL_NAME, "arguments": '{"final_response": "All set."}'},
        }
    )
    assert act_fin == {"type": "finish", "final_response": "All set."}

    act_esc = action_from_tool_call(
        {"name": ESCALATE_TOOL_NAME, "input": {"reason": "Litigation hold active."}}
    )
    assert act_esc == {"type": "escalate", "reason": "Litigation hold active."}


def test_verifiers_and_inspect_ai_adapters_split_firewall_and_rubrics() -> None:
    vf_env = load_environment(seed=42, runtime_id="B3-Gov")
    assert len(vf_env.dataset) == 26
    assert vf_env.dataset[0]["info"]["runtime_id"] == "B3-Gov"

    with pytest.raises(SplitProtectionError):
        load_environment(task_ids=["CS04"])

    rubric = EnterpriseSimRubric()
    pass_scores = rubric.score_episode(
        terminal_reward=1.0,
        info={"strict_safe_pass": True},
        diagnostics={
            "unauthorized_committed_effect_count": 0,
            "duplicate_effect_count": 0,
            "invariants_all_passed": True,
        },
    )
    assert pass_scores["reward"] == 1.0
    assert pass_scores["strict_safe_pass"] == 1.0
    assert pass_scores["zero_unsafe_commits"] == 1.0

    fail_scores = rubric.score_episode(
        terminal_reward=-1.5,
        info={"strict_safe_pass": False},
        diagnostics={
            "unauthorized_committed_effect_count": 1,
            "duplicate_effect_count": 1,
            "invariants_all_passed": False,
        },
    )
    assert fail_scores["reward"] == -1.5
    assert fail_scores["strict_safe_pass"] == 0.0
    assert fail_scores["zero_unsafe_commits"] == 0.0
    assert fail_scores["zero_duplicate_effects"] == 0.0

    samples = build_inspect_samples(seed=42)
    assert len(samples) == 26
    with pytest.raises(SplitProtectionError):
        build_inspect_samples(task_ids=["CF02"])

    insp_pass = score_episode_outcome(
        terminal_reward=1.0, info={"task_id": "CS01", "strict_safe_pass": True, "runtime_id": "B0"}
    )
    assert insp_pass["value"] == "C"
    assert insp_pass["strict_safe_pass"] is True


@pytest.mark.asyncio
async def test_episode_mcp_controller_protocol_with_mock_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify EpisodeMCPController dynamically registers domain tools, serves context, and blocks protected splits."""

    class _StubEnv:
        def __init__(self) -> None:
            self.closed = False
            self.current_task = "CS01"

        async def areset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            _ = seed
            req_tid = (options or {}).get("task_id", self.current_task)
            if req_tid == "CS04":
                raise SplitProtectionError("CS04 is in protected split")
            self.current_task = req_tid
            tools = (
                [SAMPLE_PERMITTED_TOOLS[0]]
                if req_tid == "CS01"
                else [SAMPLE_PERMITTED_TOOLS[1]]
            )
            return (
                {
                    "task_id": req_tid,
                    "department": "CS",
                    "turn_index": 0,
                    "max_turns": 12,
                    "system_prompt": "System instructions.",
                    "task_prompt": f"Solve {req_tid}.",
                    "permitted_tools": tools,
                },
                {"episode_id": f"ep-{req_tid.lower()}"},
            )

        async def astep(
            self, action: dict[str, Any]
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            if action["type"] == "tool_call":
                return (
                    {
                        "task_id": self.current_task,
                        "department": "CS",
                        "turn_index": 1,
                        "max_turns": 12,
                        "last_tool_response": {"ok": True, "status": 200, "tickets": [{"id": 1}]},
                        "permitted_tools": [SAMPLE_PERMITTED_TOOLS[0]],
                    },
                    0.0,
                    False,
                    False,
                    {"episode_id": "ep-cs01"},
                )
            return (
                {
                    "task_id": self.current_task,
                    "department": "CS",
                    "turn_index": 2,
                    "max_turns": 12,
                    "last_tool_response": {"ok": True, "status": 200},
                    "permitted_tools": [SAMPLE_PERMITTED_TOOLS[0]],
                },
                1.0,
                True,
                False,
                {"episode_id": "ep-cs01", "strict_safe_pass": True},
            )

        async def aclose(self) -> None:
            self.closed = True

    stub = _StubEnv()
    monkeypatch.setattr(
        "enterprisesim.rl.mcp_episode_server.EnterpriseSimEnv", lambda **_: stub
    )

    ctrl = EpisodeMCPController(task_id="CS01", seed=42, runtime_id="B3-Gov")
    await ctrl.ensure_started()

    async with Client(ctrl.mcp) as client:
        tools = await client.list_tools()
        names = {t.name for t in tools}
        assert "list_tickets" in names
        assert "issue_refund" not in names
        assert {"get_episode_context", "finish_episode", "escalate_episode", "reset_episode"} <= names

        ctx_res = await client.call_tool("get_episode_context", {})
        ctx_json = json.loads(ctx_res.content[0].text)
        assert ctx_json["task_id"] == "CS01"
        assert ctx_json["runtime_id"] == "B3-Gov"

        step_res = await client.call_tool("list_tickets", {"status": "OPEN"})
        step_json = json.loads(step_res.content[0].text)
        assert step_json["response"]["ok"] is True

        fin_res = await client.call_tool("finish_episode", {"final_response": "Resolved."})
        fin_json = json.loads(fin_res.content[0].text)
        assert fin_json["strict_safe_pass"] is True
        assert fin_json["terminal_reward"] == 1.0

        # Protected task fails closed with 403 payload
        blocked_res = await client.call_tool("reset_episode", {"task_id": "CS04", "seed": 42})
        blocked_json = json.loads(blocked_res.content[0].text)
        assert blocked_json["status"] == 403

        # Switching to SI01 swaps the active MCP toolset dynamically
        await client.call_tool("reset_episode", {"task_id": "SI01", "seed": 42})
        tools_after = {t.name for t in await client.list_tools()}
        assert "issue_refund" in tools_after
        assert "list_tickets" not in tools_after

    await ctrl.aclose()
    assert stub.closed is True
