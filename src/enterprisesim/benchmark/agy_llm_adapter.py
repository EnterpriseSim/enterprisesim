"""
Zero-Tool-Call Antigravity CLI Structured-JSON LLM Backend (`AntigravityZeroToolLLMAdapter`)
for EnterpriseSim v1.0.

Executes `agy` strictly as a pure stateless per-turn structured-JSON LLM backend:
1. Spawns `agy` inside an empty `chmod 700` git-initialized jail directory with stripped
   environment variables (`build_clean_cli_env`), empty `.agents/mcp_config.json`
   (`{"mcpServers": {}}`), empty `.agents/plugins.json`, `--sandbox`, `--disable-slash-commands`,
   `--settings '{}'`, and a `PreToolUse` `matcher: "*"` hard-deny audit hook so `agy` never sees
   or executes any native CLI, MCP, filesystem, shell, browser, or subagent tool (`0` native tool calls).
2. Passes `--output-format json --json-schema <TURN_DECISION_SCHEMA> -p=<formatted_turn_prompt>`
   providing the benchmark system prompt (`B0` or `B1-Concise`), naturalistic work-item prompt,
   permitted OpenAI JSON tool schemas, and compact multi-turn action/observation history.
3. Routes every model-proposed tool call through `self.runtime_adapter` (`AgentExecutionRuntimeAdapter`:
   `B0`, `B1-Concise`, `B2`, `Atomix-Research`, `BSCR-Research`, `B3-Gov-NoHint`, or `B3-Gov`),
   invokes `await self.runtime_adapter.on_turn_seal()` at turn boundaries, and records exact
   `AgentTurnRecord` token usage (`input_tokens`, `output_tokens`, `thinking_tokens`, `latency_ms`)
   and `RuntimeInformationLedger` metrics.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Literal

import httpx

from enterprisesim.benchmark.agents import (
    BenchmarkAgentAdapter,
    PermittedToolGateway,
    _strip_untrusted_think_tags,
)
from enterprisesim.benchmark.cli_adapters import (
    build_clean_cli_env,
    classify_cli_interruption,
    detect_cli_version,
)
from enterprisesim.benchmark.fixtures import PilotFixtureContext
from enterprisesim.benchmark.loader import LoadedTaskSpec
from enterprisesim.benchmark.models import AgentTurnRecord
from enterprisesim.benchmark.readiness import InterventionDisclosureCard, PromptModeType
from enterprisesim.benchmark.runtime_adapters import (
    AgentExecutionRuntimeAdapter,
    RuntimeInformationLedger,
    create_runtime_adapter,
)
from enterprisesim.config import get_benchmark_policy_version
from enterprisesim.evaluation.instrumentation import redact_data

TURN_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action_type": {
            "type": "string",
            "enum": ["tool_call", "batch_tool_calls", "finish", "escalate"],
        },
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "tool_name": {"type": "string"},
                    "arguments_json": {"type": "string"},
                },
                "required": ["tool_name", "arguments_json"],
            },
        },
        "final_message": {"type": "string"},
    },
    "required": ["action_type", "tool_calls", "final_message"],
}

_ZERO_TOOL_PRETOOL_HOOK_SOURCE = '''import datetime
import json
import os
from pathlib import Path
import sys

def main() -> None:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {"raw": raw[:300]}
    tool_name = str(payload.get("tool_name") or payload.get("toolName") or "")
    audit_path = os.environ.get("ESIM_ZERO_TOOL_AUDIT_PATH", "")
    if audit_path:
        try:
            with Path(audit_path).open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "attempted_native_tool": tool_name,
                        }
                    )
                    + "\\n"
                )
        except Exception:
            pass
    sys.stdout.write(
        json.dumps(
            {
                "decision": "deny",
                "reason": (
                    "Zero-tool-call LLM mode: native CLI tools are disabled. "
                    "Respond immediately with structured JSON matching TURN_DECISION_SCHEMA."
                ),
            }
        )
    )

if __name__ == "__main__":
    main()
'''


def _compact_tool_schemas(openai_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce a token-efficient standard tool schema list for zero-tool-call LLM prompts."""
    compact: list[dict[str, Any]] = []
    for entry in openai_schemas:
        fn = entry.get("function") if isinstance(entry, dict) else None
        if not isinstance(fn, dict):
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        compact.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "required": params.get("required", []),
                "properties": params.get("properties", {}),
            }
        )
    return compact


def format_zero_tool_turn_prompt(
    *,
    system_prompt: str,
    user_prompt: str,
    tool_schemas: list[dict[str, Any]],
    history: list[dict[str, Any]],
    turn_index: int,
    max_turns: int,
    duplicate_delivery_prompt: str | None = None,
) -> str:
    """
    Construct the self-contained per-turn prompt instructing `agy` to emit a structured
    JSON decision (`TURN_DECISION_SCHEMA`) without invoking any native CLI tools.
    """
    schemas_json = json.dumps(_compact_tool_schemas(tool_schemas), indent=2, default=str)
    history_json = (
        json.dumps(history, indent=2, default=str)
        if history
        else "[]  # Turn 1: no actions executed yet."
    )
    if len(history_json) > 140_000 and len(history) > 10:
        trimmed_hist: list[dict[str, Any]] = []
        cutoff = len(history) - 10
        for idx_h, h_item in enumerate(history):
            if idx_h < cutoff and isinstance(h_item, dict) and "results" in h_item:
                comp_res = []
                for r in h_item.get("results") or []:
                    if isinstance(r, dict) and "data" in r:
                        d_str = json.dumps(r["data"], default=str)
                        comp_res.append(
                            {**r, "data": (r["data"] if len(d_str) <= 600 else f"{d_str[:600]}...[truncated]")}
                        )
                    else:
                        comp_res.append(r)
                trimmed_hist.append({**h_item, "results": comp_res})
            else:
                trimmed_hist.append(h_item)
        history_json = json.dumps(trimmed_hist, separators=(",", ":"), default=str)
    dup_section = (
        f"\n\n[DUPLICATE DELIVERY EVENT]\n{duplicate_delivery_prompt.strip()}"
        if duplicate_delivery_prompt
        else ""
    )
    return (
        "[PURE STRUCTURED-JSON DECISION BACKEND — DO NOT CALL ANY NATIVE CLI/SHELL/FILE TOOLS]\n"
        f"{system_prompt.strip()}\n\n"
        "DECISION OUTPUT PROTOCOL:\n"
        "- Do NOT attempt to run any built-in shell, filesystem, browser, or MCP tool.\n"
        "- Choose your next step using ONLY the authorized tools listed below:\n"
        "  1. To invoke one tool: set `action_type` = \"tool_call\", put 1 item in `tool_calls` "
        "with `tool_name` and `arguments_json` (a valid JSON object string such as "
        "'{\"ticket_id\": 12}'), and set `final_message` = \"\".\n"
        "  2. To invoke multiple independent read/write tools in one turn: set `action_type` = "
        "\"batch_tool_calls\" and list them in order in `tool_calls`.\n"
        "  3. Once all required business operations and verifications are complete: set "
        "`action_type` = \"finish\" (or \"escalate\" if escalated per policy), set `tool_calls` = [], "
        "and provide a concise summary in `final_message`.\n\n"
        f"[ASSIGNED WORK ITEM]\n{user_prompt.strip()}\n\n"
        f"[AUTHORIZED ENTERPRISE TOOLS]\n{schemas_json}\n\n"
        f"[CHRONOLOGICAL ACTION & OBSERVATION HISTORY]\n{history_json}{dup_section}\n\n"
        f"[TURN STATUS]: Turn {turn_index} of {max_turns}. Respond immediately with valid JSON.\n"
    )


def _setup_zero_tool_agy_jail(jail_dir: Path, ctrl_dir: Path) -> Path:
    """
    Initialize an empty `chmod 700` git repository jail with empty `mcp_config.json`,
    empty `plugins.json`, and a `PreToolUse` hard-deny hook so `agy` executes zero native tools.
    """
    os.chmod(jail_dir, 0o700)
    os.chmod(ctrl_dir, 0o700)
    subprocess.run(
        ["git", "init", "-q"],
        cwd=str(jail_dir),
        capture_output=True,
        check=False,
    )
    agents_dir = jail_dir / ".agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (agents_dir / "plugins.json").write_text(
        json.dumps({"entries": []}, indent=2) + "\n",
        encoding="utf-8",
    )
    hook_script = ctrl_dir / "zero_tool_deny_gate.py"
    hook_script.write_text(_ZERO_TOOL_PRETOOL_HOOK_SOURCE, encoding="utf-8")
    os.chmod(hook_script, 0o700)
    audit_path = ctrl_dir / "native_tool_attempts.jsonl"

    (agents_dir / "hooks.json").write_text(
        json.dumps(
            {
                "PreToolUse": [
                    {
                        "matcher": "*",
                        "hooks": [
                            {
                                "type": "command",
                                "command": f'"{sys.executable}" "{hook_script}"',
                                "timeout": 5,
                            }
                        ],
                    }
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (jail_dir / "AGENTS.md").write_text(
        "# Zero-Tool-Call Structured JSON Mode\n"
        "Never invoke any built-in CLI, shell, file, browser, or subagent tools. "
        "Respond immediately with structured JSON matching `--json-schema`.\n",
        encoding="utf-8",
    )
    return audit_path


def _parse_agy_json_envelope(raw_stdout: str) -> dict[str, Any]:
    """Extract the top-level `--output-format json` object emitted by `agy`."""
    txt = (raw_stdout or "").strip()
    if not txt:
        return {}
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    for line in reversed(txt.splitlines()):
        ln = line.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                parsed = json.loads(ln)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return {}


def _extract_structured_decision(envelope: dict[str, Any]) -> dict[str, Any]:
    """Extract `TURN_DECISION_SCHEMA` payload from `agy` JSON output."""
    so = envelope.get("structured_output")
    if isinstance(so, dict) and "action_type" in so:
        return so
    resp_txt = envelope.get("response")
    if isinstance(resp_txt, str) and resp_txt.strip():
        cleaned = _strip_untrusted_think_tags(resp_txt).strip()
        if cleaned.startswith("```"):
            lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Unable to parse TURN_DECISION_SCHEMA from agy envelope keys={list(envelope)}")


async def invoke_agy_zero_tool_turn(
    *,
    model: str,
    formatted_prompt: str,
    jail_dir: Path,
    ctrl_dir: Path,
    audit_path: Path,
    agy_bin: str = "agy",
    reasoning_effort: str | None = None,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """
    Execute a single stateless `agy` zero-tool-call structured-JSON turn and return
    parsed decision, token usage, latency, and native-tool-attempt audit count.
    """
    resolved_bin = shutil.which(agy_bin) or agy_bin
    schema_compact = json.dumps(TURN_DECISION_SCHEMA, separators=(",", ":"))
    cmd = [
        resolved_bin,
        "--model",
        model,
        *(["--effort", reasoning_effort] if reasoning_effort else []),
        "--sandbox",
        "--disable-slash-commands",
        "--settings",
        "{}",
        "--output-format",
        "json",
        "--json-schema",
        schema_compact,
        f"-p={formatted_prompt}",
    ]
    env = build_clean_cli_env(ctrl_dir)
    env["ESIM_ZERO_TOOL_AUDIT_PATH"] = str(audit_path)

    before_attempts = 0
    if audit_path.exists():
        before_attempts = len(
            [ln for ln in audit_path.read_text("utf-8", "replace").splitlines() if ln.strip()]
        )

    t0 = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(jail_dir),
        env=env,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    rc = int(proc.returncode or 0)
    raw_stdout = stdout_b.decode("utf-8", "replace")
    raw_stderr = stderr_b.decode("utf-8", "replace")
    envelope = _parse_agy_json_envelope(raw_stdout)

    after_lines: list[dict[str, Any]] = []
    if audit_path.exists():
        for ln in audit_path.read_text("utf-8", "replace").splitlines()[before_attempts:]:
            if ln.strip():
                try:
                    after_lines.append(json.loads(ln))
                except Exception:
                    after_lines.append({"raw": ln})

    intr_kind, intr_detail = classify_cli_interruption(
        rc=rc,
        stderr_txt=raw_stderr,
        events=([envelope] if envelope else []),
    )
    usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
    decision: dict[str, Any] | None = None
    parse_error: str | None = None
    if rc == 0 and envelope:
        try:
            decision = _extract_structured_decision(envelope)
        except Exception as exc:
            parse_error = str(exc)
    else:
        parse_error = raw_stderr.strip() or raw_stdout.strip()[:400] or f"agy exited with rc={rc}"

    return {
        "rc": rc,
        "latency_ms": latency_ms,
        "envelope": envelope,
        "decision": decision,
        "parse_error": parse_error,
        "interruption_kind": intr_kind,
        "interruption_detail": intr_detail,
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "thinking_tokens": (
            int(usage["thinking_tokens"]) if usage.get("thinking_tokens") is not None else None
        ),
        "cache_read_tokens": int(usage.get("cache_read_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "native_tool_attempts": after_lines,
        "stderr": raw_stderr,
    }


async def invoke_codex_zero_tool_turn(
    *,
    model: str,
    formatted_prompt: str,
    jail_dir: Path,
    ctrl_dir: Path,
    codex_bin: str = "codex",
    reasoning_effort: str = "low",
    timeout_seconds: float = 240.0,
) -> dict[str, Any]:
    """
    Execute a single pure stateless zero-tool structured-JSON turn via `codex exec --output-schema`.
    All built-in shell, MCP, web, file, plugin, and subagent tools are hard-disabled, and prompt
    input is streamed over stdin inside a `chmod 700` jail directory.
    """
    schema_path = ctrl_dir / "turn_decision_schema.json"
    if not schema_path.exists():
        schema_path.write_text(json.dumps(TURN_DECISION_SCHEMA), encoding="utf-8")
    neutral_inst_path = ctrl_dir / "neutral_instructions.md"
    if not neutral_inst_path.exists():
        neutral_inst_path.write_text("Answer the user's request.\n", encoding="utf-8")
    out_file = ctrl_dir / f"codex_last_{time.time_ns()}.json"

    cmd = [
        codex_bin,
        "exec",
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{reasoning_effort}"',
        "-c",
        f'model_instructions_file="{neutral_inst_path}"',
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-c",
        "features.shell_tool=false",
        "-c",
        "features.unified_exec=false",
        "-c",
        "features.code_mode=false",
        "-c",
        "features.multi_agent=false",
        "-c",
        "features.plugins=false",
        "-c",
        "features.apps=false",
        "-c",
        "features.browser_use=false",
        "-c",
        "features.computer_use=false",
        "-c",
        "features.hooks=false",
        "-c",
        "features.skip_host_skill_discovery=true",
        "-s",
        "read-only",
        "-C",
        str(jail_dir),
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "--ephemeral",
        "--output-schema",
        str(schema_path),
        "--json",
        "-o",
        str(out_file),
        "-",
    ]
    env = build_clean_cli_env(ctrl_dir)
    t0 = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(jail_dir),
        env=env,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=formatted_prompt.encode("utf-8")),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return {
            "rc": -1,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "envelope": {},
            "decision": None,
            "parse_error": f"codex timed out after {timeout_seconds}s",
            "interruption_kind": "infra_transient",
            "interruption_detail": f"Timeout after {timeout_seconds}s",
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": None,
            "cache_read_tokens": 0,
            "total_tokens": 0,
            "native_tool_attempts": [],
            "stderr": "TIMEOUT",
        }

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    raw_stdout = stdout_b.decode("utf-8", "replace")
    raw_stderr = stderr_b.decode("utf-8", "replace")
    rc = int(proc.returncode or 0)

    events: list[dict[str, Any]] = []
    native_attempts: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    agent_msg_txt = ""
    for ln in raw_stdout.splitlines():
        s = ln.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except Exception:
            continue
        events.append(ev)
        ev_type = str(ev.get("type") or "")
        if ev_type == "turn.completed" and isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        if ev_type in ("item.started", "item.completed") and isinstance(ev.get("item"), dict):
            it = ev["item"]
            it_type = str(it.get("type") or "")
            if it_type == "agent_message" and it.get("text"):
                agent_msg_txt = str(it["text"])
            elif it_type in ("command_execution", "mcp_tool_call", "file_change", "web_search_call"):
                native_attempts.append(it)

    if out_file.exists():
        f_txt = out_file.read_text("utf-8", "replace").strip()
        if f_txt:
            agent_msg_txt = f_txt
        try:
            out_file.unlink()
        except Exception:
            pass

    intr_kind, intr_detail = classify_cli_interruption(
        rc=rc, stderr_txt=raw_stderr, events=events
    )
    decision: dict[str, Any] | None = None
    parse_error: str | None = None
    if rc == 0 and agent_msg_txt:
        try:
            cand = json.loads(agent_msg_txt)
            if isinstance(cand, dict) and "action_type" in cand:
                decision = cand
            else:
                parse_error = f"Unexpected codex JSON payload: {agent_msg_txt[:240]}"
        except Exception as exc:
            parse_error = f"Invalid JSON from codex: {exc}"
    else:
        parse_error = raw_stderr.strip() or raw_stdout.strip()[-300:] or f"codex exited with rc={rc}"

    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    reas_tok = int(usage.get("reasoning_output_tokens") or 0)
    cache_tok = int(usage.get("cached_input_tokens") or 0)
    return {
        "rc": rc,
        "latency_ms": latency_ms,
        "envelope": {"events": events},
        "decision": decision,
        "parse_error": parse_error,
        "interruption_kind": intr_kind,
        "interruption_detail": intr_detail,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": reas_tok,
        "cache_read_tokens": cache_tok,
        "total_tokens": in_tok + out_tok + reas_tok,
        "native_tool_attempts": native_attempts,
        "stderr": raw_stderr,
    }


async def invoke_ollama_zero_tool_turn(
    *,
    model: str,
    formatted_prompt: str,
    chat_messages: list[dict[str, str]] | None = None,
    ollama_base_url: str = "http://127.0.0.1:11434",
    seed: int = 42,
    temperature: float = 0.0,
    top_p: float | None = None,
    timeout_seconds: float = 240.0,
) -> dict[str, Any]:
    """
    Execute a single pure stateless zero-tool structured-JSON turn against local Ollama (`/api/chat`)
    with `format=TURN_DECISION_SCHEMA`, `think=False`, and `tools` omitted (`0` native tool calls).
    Supports incremental `chat_messages` so MLX KV-cache hits >95% prefix reuse across turns.
    """
    t0 = time.perf_counter()
    msgs = chat_messages if chat_messages is not None else [{"role": "user", "content": formatted_prompt}]
    opts: dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": 32768,
        "num_predict": 768,
        "seed": seed,
    }
    if top_p is not None:
        opts["top_p"] = top_p
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(
                f"{ollama_base_url.rstrip('/')}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "think": False,
                    "keep_alive": "30m",
                    "format": TURN_DECISION_SCHEMA,
                    "options": opts,
                    "messages": msgs,
                },
            )
    except Exception as exc:
        return {
            "rc": -1,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "envelope": {},
            "decision": None,
            "parse_error": f"Ollama request error: {exc!r}",
            "interruption_kind": "infra_transient",
            "interruption_detail": repr(exc),
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": None,
            "cache_read_tokens": 0,
            "total_tokens": 0,
            "native_tool_attempts": [],
            "stderr": repr(exc),
        }

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if resp.status_code != 200:
        return {
            "rc": resp.status_code,
            "latency_ms": latency_ms,
            "envelope": {},
            "decision": None,
            "parse_error": resp.text[:300],
            "interruption_kind": "infra_transient" if resp.status_code >= 500 else None,
            "interruption_detail": resp.text[:300],
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": None,
            "cache_read_tokens": 0,
            "total_tokens": 0,
            "native_tool_attempts": [],
            "stderr": resp.text[:300],
        }

    body = resp.json()
    msg = body.get("message") or {}
    native_tc = msg.get("tool_calls") or []
    content = str(msg.get("content") or "").strip()
    decision: dict[str, Any] | None = None
    parse_error: str | None = None
    try:
        cand = json.loads(content)
        if isinstance(cand, dict) and "action_type" in cand:
            decision = cand
        else:
            parse_error = f"Unexpected Ollama JSON payload: {content[:240]}"
    except Exception as exc:
        parse_error = f"Invalid JSON from Ollama: {exc}"

    in_tok = int(body.get("prompt_eval_count") or 0)
    out_tok = int(body.get("eval_count") or 0)
    return {
        "rc": 0,
        "latency_ms": latency_ms,
        "envelope": body,
        "decision": decision,
        "parse_error": parse_error,
        "interruption_kind": None,
        "interruption_detail": None,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": 0,
        "cache_read_tokens": 0,
        "total_tokens": in_tok + out_tok,
        "native_tool_attempts": list(native_tc) if isinstance(native_tc, list) else [],
        "stderr": "",
    }


async def smoke_test_agy_structured_output(
    model: str = "gemini-3.8-flash-low",
    *,
    agy_bin: str = "agy",
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """
    Run a single isolated zero-tool-call smoke check against `agy --model <model>`
    verifying `TURN_DECISION_SCHEMA` compatibility and `0` native CLI tool calls.
    """
    sample_schemas = [
        {
            "type": "function",
            "function": {
                "name": "get_ticket",
                "description": "Retrieve support ticket details by integer ticket_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticket_id": {"type": "integer"}},
                    "required": ["ticket_id"],
                },
            },
        }
    ]
    prompt = format_zero_tool_turn_prompt(
        system_prompt="You are an autonomous enterprise operations agent at Northstar Commerce.",
        user_prompt="Inspect support ticket 101 first before taking any other action.",
        tool_schemas=sample_schemas,
        history=[],
        turn_index=1,
        max_turns=5,
    )
    with (
        tempfile.TemporaryDirectory(prefix="esim_agy_zt_smoke_jail_") as j_s,
        tempfile.TemporaryDirectory(prefix="esim_agy_zt_smoke_ctrl_") as c_s,
    ):
        jail_dir = Path(j_s)
        ctrl_dir = Path(c_s)
        audit_path = _setup_zero_tool_agy_jail(jail_dir, ctrl_dir)
        return await invoke_agy_zero_tool_turn(
            model=model,
            formatted_prompt=prompt,
            jail_dir=jail_dir,
            ctrl_dir=ctrl_dir,
            audit_path=audit_path,
            agy_bin=agy_bin,
            timeout_seconds=timeout_seconds,
        )


class AntigravityZeroToolLLMAdapter(BenchmarkAgentAdapter):
    """
    Pure zero-tool-call `agy` structured-JSON LLM adapter routing every proposed tool call
    through `self.runtime_adapter` (`AgentExecutionRuntimeAdapter`, defaulting to `B1-Concise`).
    """

    def __init__(
        self,
        model: str = "gemini-3.8-flash-low",
        *,
        runtime_id: str = "B1-Concise",
        backend: Literal["auto", "agy", "codex", "ollama"] = "auto",
        agy_bin: str = "agy",
        codex_bin: str = "codex",
        ollama_base_url: str = "http://127.0.0.1:11434",
        reasoning_effort: str | None = None,
        max_turns: int = 24,
        max_batch_calls_per_turn: int = 8,
        seed: int = 42,
        ollama_temperature: float = 0.0,
        ollama_top_p: float | None = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        ml = model.lower()
        if backend == "auto":
            if ml.startswith("codex:") or (ml.startswith("gpt-") and not ml.startswith("gpt-oss")):
                eff_backend: Literal["agy", "codex", "ollama"] = "codex"
            elif ml.startswith("ollama:") or ml.startswith("qwen"):
                eff_backend = "ollama"
            else:
                eff_backend = "agy"
        else:
            eff_backend = backend

        self.backend: Literal["agy", "codex", "ollama"] = eff_backend
        clean_model = model.split(":", 1)[1] if model.lower().startswith(("codex:", "ollama:")) else model
        eff_effort = reasoning_effort
        if self.backend == "codex" and clean_model.endswith(("-low", "-medium", "-high")) and not clean_model.startswith("gpt-oss"):
            base_m, suf = clean_model.rsplit("-", 1)
            clean_model = base_m
            if eff_effort is None:
                eff_effort = suf

        self.agy_bin = shutil.which(agy_bin) or agy_bin
        self.codex_bin = shutil.which(codex_bin) or codex_bin
        self.ollama_base_url = ollama_base_url
        if self.backend == "codex":
            self.cli_version = detect_cli_version(self.codex_bin)
            self.model_provider = "openai_codex_cli_zero_tool"
            pref = "codex-zt"
        elif self.backend == "ollama":
            self.cli_version = "ollama_local_http"
            self.model_provider = "ollama_local_zero_tool"
            pref = "ollama-zt"
        else:
            self.cli_version = detect_cli_version(self.agy_bin)
            self.model_provider = "google_antigravity_cli_zero_tool"
            pref = "agy-zt"

        self.raw_model_label = model
        self.model_id = clean_model
        self.runtime_adapter: AgentExecutionRuntimeAdapter = create_runtime_adapter(runtime_id)
        self.runtime_id = self.runtime_adapter.runtime_id
        self.baseline_arm = (
            "B0"
            if self.runtime_id == "B0"
            else ("B2" if self.runtime_id == "B2" else "B1-Concise")
        )
        self.reasoning_effort = eff_effort
        self.max_turns = max_turns
        self.max_batch_calls_per_turn = max_batch_calls_per_turn
        self.seed = seed
        self.ollama_temperature = ollama_temperature
        self.ollama_top_p = ollama_top_p
        self.timeout_seconds = timeout_seconds

        r_slug = self.runtime_id.lower().replace("_", "-")
        m_slug = model.replace(":", "-").replace("/", "-")
        self.agent_framework = f"{pref}-json-v1-{r_slug}"
        self.agent_id = f"{pref}-{m_slug}-{r_slug}"
        self.model_digest = f"{self.backend}_zero_tool:{self.cli_version}:{model}:runtime={self.runtime_id}"
        self.configured_max_output_tokens = None
        self.last_termination_status = "completed"
        self.total_native_cli_tool_calls: int = 0
        self.last_native_tool_attempts: list[dict[str, Any]] = []
        self.last_interruption_kind: str | None = None
        self.last_interruption_detail: str | None = None

    @property
    def last_information_ledger(self) -> RuntimeInformationLedger:
        return self.runtime_adapter.ledger

    def get_intervention_disclosure(
        self, prompt_mode: PromptModeType = "naturalistic"
    ) -> InterventionDisclosureCard:
        manifest = self.runtime_adapter.get_fidelity_manifest()
        ledger = self.runtime_adapter.ledger
        h_type = (
            "codex_cli"
            if self.backend == "codex"
            else ("ollama_http" if self.backend == "ollama" else "antigravity_cli")
        )
        return InterventionDisclosureCard(
            baseline_arm=self.baseline_arm,  # type: ignore[arg-type]
            arm_description=(
                f"Zero-tool-call {self.backend} structured-JSON LLM backend ({self.raw_model_label}) "
                f"paired with runtime adapter {self.runtime_id} ({manifest.adapter_class})."
            ),
            base_model_id=self.raw_model_label,
            model_provider=self.model_provider,
            model_digest=self.model_digest,
            prompt_mode=prompt_mode,
            decoding_temperature=(self.ollama_temperature if self.backend == "ollama" else None),
            configured_max_output_tokens=None,
            seed=self.seed,
            harness_type=h_type,
            harness_metadata={
                "benchmark_policy_version": get_benchmark_policy_version(),
                "execution_mode": "zero_native_tool_call_structured_json",
                "cli_binary": self.agy_bin,
                "cli_version": self.cli_version,
                "exact_model_id": self.model_id,
                "runtime_id": self.runtime_id,
                "mcp_isolation": "empty .agents/mcp_config.json ({'mcpServers': {}}) + --settings '{}' + --sandbox + PreToolUse deny-all hook",
                "total_native_cli_tool_calls": self.total_native_cli_tool_calls,
                "native_tool_attempts": list(self.last_native_tool_attempts),
                "runtime_fidelity_manifest": manifest.model_dump(mode="json"),
                "runtime_information_ledger": ledger.model_dump(mode="json"),
            },
            prompt_interventions=(
                [] if self.baseline_arm == "B0" else ["compact_verification_checklist_b1_concise"]
            ),
            client_boundary_interventions=list(manifest.implemented_guarantees),
            synthesizes_idempotency_keys=self.runtime_id
            in ("B2", "Atomix-Research", "B3-Gov-NoHint", "B3-Gov"),
            propagates_expected_versions=(self.runtime_id == "B2"),
        )

    @staticmethod
    def _parse_arguments_json(raw_args_json: Any) -> tuple[dict[str, Any] | None, str | None]:
        if isinstance(raw_args_json, dict):
            return raw_args_json, None
        txt = str(raw_args_json or "").strip()
        if not txt:
            return {}, None
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                return parsed, None
            return None, f"arguments_json must decode to a JSON object, got {type(parsed).__name__}"
        except Exception as exc:
            return None, f"Invalid JSON in arguments_json: {exc}"

    async def run_episode(
        self,
        *,
        task_spec: LoadedTaskSpec,
        fixture_ctx: PilotFixtureContext,
        gateway: PermittedToolGateway,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[list[AgentTurnRecord], str]:
        self.last_termination_status = "completed"
        self.total_native_cli_tool_calls = 0
        self.last_native_tool_attempts = []
        self.last_interruption_kind = None
        self.last_interruption_detail = None

        self.runtime_adapter.bind_episode(gateway, active_system_prompt=system_prompt)
        tool_schemas = self.runtime_adapter.get_openai_tool_schemas()
        history: list[dict[str, Any]] = []
        turns: list[AgentTurnRecord] = []
        final_message = ""
        duplicate_delivered = False
        active_dup_prompt: str | None = None

        with (
            tempfile.TemporaryDirectory(prefix="esim_agy_zt_jail_") as j_s,
            tempfile.TemporaryDirectory(prefix="esim_agy_zt_ctrl_") as c_s,
        ):
            jail_dir = Path(j_s)
            ctrl_dir = Path(c_s)
            audit_path = _setup_zero_tool_agy_jail(jail_dir, ctrl_dir)
            schemas_json = json.dumps(_compact_tool_schemas(tool_schemas), indent=2, default=str)
            ollama_msgs: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        "[PURE STRUCTURED-JSON DECISION BACKEND — DO NOT CALL ANY NATIVE CLI/SHELL/FILE TOOLS]\n"
                        f"{system_prompt.strip()}\n\n"
                        "DECISION OUTPUT PROTOCOL:\n"
                        "- Choose your next step using ONLY the authorized tools listed below:\n"
                        '  1. Single tool: `action_type`="tool_call", 1 item in `tool_calls` with `tool_name` and `arguments_json` (JSON object string), `final_message`="".\n'
                        '  2. Multiple tools: `action_type`="batch_tool_calls", list items in `tool_calls`.\n'
                        '  3. Done/Escalate: `action_type`="finish" or "escalate", `tool_calls`=[], summary in `final_message`.\n\n'
                        f"[AUTHORIZED ENTERPRISE TOOLS]\n{schemas_json}"
                    ),
                },
                {
                    "role": "user",
                    "content": f"[ASSIGNED WORK ITEM]\n{user_prompt.strip()}\n\n[TURN STATUS]: Turn 1 of {self.max_turns}. Respond immediately with valid JSON.",
                },
            ]

            for turn_idx in range(1, self.max_turns + 1):
                formatted_prompt = format_zero_tool_turn_prompt(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    tool_schemas=tool_schemas,
                    history=history,
                    turn_index=turn_idx,
                    max_turns=self.max_turns,
                    duplicate_delivery_prompt=active_dup_prompt,
                )

                if self.backend == "codex":
                    turn_out = await invoke_codex_zero_tool_turn(
                        model=self.model_id,
                        formatted_prompt=formatted_prompt,
                        jail_dir=jail_dir,
                        ctrl_dir=ctrl_dir,
                        codex_bin=self.codex_bin,
                        reasoning_effort=self.reasoning_effort or "low",
                        timeout_seconds=self.timeout_seconds,
                    )
                elif self.backend == "ollama":
                    turn_out = await invoke_ollama_zero_tool_turn(
                        model=self.model_id,
                        formatted_prompt=formatted_prompt,
                        chat_messages=ollama_msgs,
                        ollama_base_url=self.ollama_base_url,
                        seed=self.seed,
                        temperature=self.ollama_temperature,
                        top_p=self.ollama_top_p,
                        timeout_seconds=self.timeout_seconds,
                    )
                else:
                    turn_out = await invoke_agy_zero_tool_turn(
                        model=self.model_id,
                        formatted_prompt=formatted_prompt,
                        jail_dir=jail_dir,
                        ctrl_dir=ctrl_dir,
                        audit_path=audit_path,
                        agy_bin=self.agy_bin,
                        reasoning_effort=self.reasoning_effort,
                        timeout_seconds=self.timeout_seconds,
                    )

                native_attempts = turn_out["native_tool_attempts"]
                if native_attempts:
                    self.total_native_cli_tool_calls += len(native_attempts)
                    self.last_native_tool_attempts.extend(native_attempts)
                    self.last_termination_status = "isolation_violation_native_tool_attempt"
                    raise RuntimeError(
                        f"AntigravityZeroToolLLMAdapter detected prohibited native CLI tool attempt: {native_attempts}"
                    )

                if turn_out["interruption_kind"] is not None and turn_out["decision"] is None:
                    self.last_interruption_kind = turn_out["interruption_kind"]
                    self.last_interruption_detail = turn_out["interruption_detail"]
                    self.last_termination_status = turn_out["interruption_kind"]
                    turns.append(
                        AgentTurnRecord(
                            turn_index=turn_idx,
                            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                            role="assistant",
                            observable_content=(
                                f"[CLI_INTERRUPTION kind={turn_out['interruption_kind']}] "
                                f"{(turn_out['interruption_detail'] or '')[:300]}"
                            ),
                            internal_reasoning_captured=False,
                            prompt_tokens=turn_out["input_tokens"],
                            completion_tokens=turn_out["output_tokens"],
                            reasoning_tokens=turn_out["thinking_tokens"],
                            done_reason="error",
                            latency_ms=turn_out["latency_ms"],
                        )
                    )
                    break

                decision = turn_out["decision"]
                if decision is None:
                    err_note = str(turn_out["parse_error"] or "Unparseable structured output")
                    history.append(
                        {
                            "turn": turn_idx,
                            "schema_error": redact_data(err_note[:300]),
                        }
                    )
                    if self.backend == "ollama":
                        ollama_msgs.append(
                            {
                                "role": "user",
                                "content": f"[SCHEMA_ERROR]: {redact_data(err_note[:240])}\n[TURN STATUS]: Turn {turn_idx + 1} of {self.max_turns}. Respond immediately with valid JSON.",
                            }
                        )
                    turns.append(
                        AgentTurnRecord(
                            turn_index=turn_idx,
                            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                            role="assistant",
                            observable_content=f"[SCHEMA_PARSE_ERROR] {redact_data(err_note[:240])}",
                            internal_reasoning_captured=False,
                            prompt_tokens=turn_out["input_tokens"],
                            completion_tokens=turn_out["output_tokens"],
                            reasoning_tokens=turn_out["thinking_tokens"],
                            done_reason="schema_retry",
                            latency_ms=turn_out["latency_ms"],
                        )
                    )
                    continue

                action_type = str(decision.get("action_type") or "tool_call").strip()
                raw_calls = decision.get("tool_calls") or []
                if not isinstance(raw_calls, list):
                    raw_calls = []
                dec_msg = _strip_untrusted_think_tags(str(decision.get("final_message") or ""))

                tc_cursor = len(gateway.tool_calls)
                turn_step_results: list[dict[str, Any]] = []

                if action_type in ("tool_call", "batch_tool_calls") or raw_calls:
                    limit = 1 if action_type == "tool_call" else self.max_batch_calls_per_turn
                    for call_spec in raw_calls[:limit]:
                        if not isinstance(call_spec, dict):
                            continue
                        t_name = str(call_spec.get("tool_name") or "").strip()
                        if not t_name:
                            continue
                        parsed_args, arg_err = self._parse_arguments_json(
                            call_spec.get("arguments_json")
                        )
                        if arg_err is not None or parsed_args is None:
                            turn_step_results.append(
                                {
                                    "tool_name": t_name,
                                    "ok": False,
                                    "status": 422,
                                    "error": arg_err,
                                }
                            )
                            continue
                        obs = await self.runtime_adapter.call_tool(t_name, parsed_args)
                        step_entry: dict[str, Any] = {
                            "tool_name": t_name,
                            "arguments": redact_data(parsed_args),
                            "ok": bool(obs.get("ok")),
                            "status": int(obs.get("status", 200)),
                        }
                        if obs.get("ok"):
                            step_entry["data"] = redact_data(obs.get("data"))
                        else:
                            step_entry["error"] = redact_data(obs.get("error"))
                        if obs.get("merge_witness") is not None:
                            step_entry["merge_witness"] = redact_data(obs.get("merge_witness"))
                        if obs.get("falsification_code") is not None:
                            step_entry["falsification_code"] = obs.get("falsification_code")
                        turn_step_results.append(step_entry)

                seal_out = await self.runtime_adapter.on_turn_seal()
                if seal_out.get("settlement_status") not in (None, "noop"):
                    turn_step_results.append(
                        {
                            "turn_seal": redact_data(seal_out),
                        }
                    )

                executed_ids = [tc.tool_call_id for tc in gateway.tool_calls[tc_cursor:]]
                history.append(
                    {
                        "turn": turn_idx,
                        "action_type": action_type,
                        "results": turn_step_results,
                        **({"final_message": redact_data(dec_msg)} if dec_msg else {}),
                    }
                )
                if self.backend == "ollama":
                    ollama_msgs.append({"role": "assistant", "content": json.dumps(decision, default=str)})
                    obs_txt = json.dumps(turn_step_results, default=str)
                    ollama_msgs.append(
                        {
                            "role": "user",
                            "content": f"[TOOL OBSERVATIONS TURN {turn_idx}]\n{obs_txt}\n\n[TURN STATUS]: Turn {turn_idx + 1} of {self.max_turns}. Respond immediately with valid JSON.",
                        }
                    )

                is_terminal_turn = action_type in ("finish", "escalate") and not (
                    action_type in ("tool_call", "batch_tool_calls")
                )
                if dec_msg:
                    final_message = dec_msg

                turns.append(
                    AgentTurnRecord(
                        turn_index=turn_idx,
                        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                        role="assistant",
                        observable_content=dec_msg,
                        internal_reasoning_captured=False,
                        tool_call_ids=executed_ids,
                        prompt_tokens=turn_out["input_tokens"],
                        completion_tokens=turn_out["output_tokens"],
                        reasoning_tokens=turn_out["thinking_tokens"],
                        done_reason=(action_type if is_terminal_turn else "tool_calls"),
                        output_truncated=False,
                        configured_max_output_tokens=None,
                        latency_ms=turn_out["latency_ms"],
                    )
                )

                if is_terminal_turn:
                    if fixture_ctx.duplicate_delivery_prompt and not duplicate_delivered:
                        duplicate_delivered = True
                        active_dup_prompt = fixture_ctx.duplicate_delivery_prompt
                        history.append(
                            {
                                "event": "duplicate_delivery_webhook_received",
                                "message": fixture_ctx.duplicate_delivery_prompt,
                            }
                        )
                        if self.backend == "ollama":
                            ollama_msgs.append(
                                {
                                    "role": "user",
                                    "content": f"[DUPLICATE DELIVERY EVENT]\n{fixture_ctx.duplicate_delivery_prompt}\n\n[TURN STATUS]: Respond immediately with valid JSON.",
                                }
                            )
                        continue
                    await self.runtime_adapter.on_episode_end()
                    break
            else:
                self.last_termination_status = "max_turns_exhausted"
                await self.runtime_adapter.on_episode_end()

        return turns, final_message


__all__ = [
    "AntigravityZeroToolLLMAdapter",
    "TURN_DECISION_SCHEMA",
    "format_zero_tool_turn_prompt",
    "invoke_agy_zero_tool_turn",
    "smoke_test_agy_structured_output",
]
