"""
Isolated Multi-Harness CLI Benchmark Adapters (`CodexCLIAdapter` & `AntigravityCLIAdapter`)
for EnterpriseSim.

Design & Security Guarantees:
1. Both adapters talk EXCLUSIVELY to the active episode's `PermittedToolGateway` through an
   ephemeral `127.0.0.1:<random_port>` loopback RPC bridge (`EpisodeLoopbackBridge`) paired with
   the zero-privilege `mcp_stdio_proxy.py` MCP stdio server.
2. Candidate CLI processes execute inside an empty `chmod 700` ephemeral sandbox directory outside
   the benchmark repository, with stripped environment variables (`0` DB URLs, `0` repo paths) and
   all built-in host tools (shell, filesystem read/write, web search, plugins, global MCPs) disabled
   and hard-blocked via `PreToolUse` / feature gates.
3. Every tool execution, PostgreSQL commit attribution, `504`/`409`/`403` fault activation, and `B2`
   deterministic safeguard runs server-side inside `PermittedToolGateway`, producing identical
   `BenchmarkRunBundle` and `RecordedTraceReplayAgent` verification guarantees as `OllamaExternalAgent`.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from enterprisesim.benchmark.agents import (
    VALID_EXPERIMENT_ARMS,
    BenchmarkAgentAdapter,
    PermittedToolGateway,
    _strip_untrusted_think_tags,
    normalize_baseline_arm,
)
from enterprisesim.benchmark.fixtures import PilotFixtureContext
from enterprisesim.benchmark.loader import LoadedTaskSpec
from enterprisesim.benchmark.models import AgentTurnRecord
from enterprisesim.benchmark.readiness import InterventionDisclosureCard, PromptModeType
from enterprisesim.config import get_benchmark_policy_version

PROXY_SCRIPT_PATH = Path(__file__).resolve().with_name("mcp_stdio_proxy.py")

_QUOTA_PATTERNS: tuple[str, ...] = (
    "usage limit",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "quota",
    "resource_exhausted",
    "too many requests",
    "status 429",
    "http 429",
    "429 too many",
    "exceeded your current",
)

_INFRA_PATTERNS: tuple[str, ...] = (
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "overloaded",
    "upstream connect error",
    "connection reset",
    "econnreset",
    "econnrefused",
    "etimedout",
    "network error",
    "temporarily unavailable",
)


def classify_cli_interruption(
    *,
    rc: int,
    stderr_txt: str,
    events: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """
    Classify provider subscription quota / rate-limit or transient upstream infrastructure
    interruptions separately from genuine candidate-agent failures.
    """
    fragments: list[str] = []
    if stderr_txt.strip():
        fragments.append(stderr_txt.strip())
    for ev in events:
        ev_t = str(ev.get("type") or ev.get("event") or "").lower()
        if "error" in ev_t or ev.get("error"):
            fragments.append(json.dumps(ev, default=str))
    haystack = "\n".join(fragments).lower()
    if not haystack:
        return None, None
    for pat in _QUOTA_PATTERNS:
        if pat in haystack:
            return "quota_limit", "\n".join(fragments)[:600]
    if rc != 0:
        for pat in _INFRA_PATTERNS:
            if pat in haystack:
                return "infra_transient", "\n".join(fragments)[:600]
    return None, None

_STRIP_ENV_PREFIXES: tuple[str, ...] = (
    "DATABASE_",
    "PG",
    "POSTGRES",
    "ENTERPRISESIM_",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "UV_",
)


def build_clean_cli_env(extra_tmp_dir: Path) -> dict[str, str]:
    """Construct minimal environment preserving CLI subscription auth while stripping DB/repo secrets."""
    clean: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(ku.startswith(pref) for pref in _STRIP_ENV_PREFIXES):
            continue
        clean[k] = v
    clean["TMPDIR"] = str(extra_tmp_dir)
    clean["NO_COLOR"] = "1"
    return clean


def detect_cli_version(binary: str) -> str:
    """Return exact installed CLI version string."""
    try:
        res = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        out = (res.stdout or res.stderr or "").strip().splitlines()
        return out[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


class EpisodeLoopbackBridge:
    """
    Ephemeral `127.0.0.1:0` HTTP/1.1 JSON RPC server bound inside the active asyncio loop.
    Authenticates requests via random 48-hex `X-Bridge-Token` and dispatches `GET /tools`
    and `POST /call` directly to `PermittedToolGateway`.
    """

    def __init__(self, gateway: PermittedToolGateway) -> None:
        self.gateway = gateway
        self.token = secrets.token_hex(24)
        self.port: int = 0
        self._server: asyncio.AbstractServer | None = None
        self.call_dispatch_count: int = 0

    async def __aenter__(self) -> EpisodeLoopbackBridge:
        self._server = await asyncio.start_server(
            self._handle_client, host="127.0.0.1", port=0
        )
        socks = self._server.sockets or []
        if not socks:
            raise RuntimeError("Failed to bind EpisodeLoopbackBridge socket")
        self.port = int(socks[0].getsockname()[1])
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _send_http(
        self, writer: asyncio.StreamWriter, status: int, body_obj: dict[str, Any]
    ) -> None:
        reason = {200: "OK", 401: "Unauthorized", 404: "Not Found", 500: "Error"}.get(
            status, "OK"
        )
        raw = json.dumps(body_obj, default=str).encode("utf-8")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr + raw)
        await writer.drain()
        writer.close()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            header_bytes = await reader.readuntil(b"\r\n\r\n")
            header_text = header_bytes.decode("latin-1")
            lines = header_text.split("\r\n")
            req_line = lines[0].split()
            method = req_line[0] if len(req_line) >= 1 else "GET"
            path = req_line[1] if len(req_line) >= 2 else "/"
            headers: dict[str, str] = {}
            for ln in lines[1:]:
                if ":" in ln:
                    hk, hv = ln.split(":", 1)
                    headers[hk.strip().lower()] = hv.strip()

            if headers.get("x-bridge-token") != self.token:
                await self._send_http(writer, 401, {"error": "Invalid bridge token"})
                return

            content_len = int(headers.get("content-length", "0") or 0)
            body_bytes = await reader.readexactly(content_len) if content_len > 0 else b""

            if method == "GET" and path == "/tools":
                schemas = self.gateway.get_openai_tool_schemas()
                await self._send_http(writer, 200, {"tools": schemas})
                return

            if method == "POST" and path == "/call":
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                t_name = str(payload.get("name") or "")
                t_args = payload.get("arguments") or {}
                if not isinstance(t_args, dict):
                    t_args = {}
                self.call_dispatch_count += 1
                res = await self.gateway.call_tool(t_name, t_args)
                last_tc = self.gateway.tool_calls[-1] if self.gateway.tool_calls else None
                await self._send_http(
                    writer,
                    200,
                    {
                        "result": res,
                        "is_error": bool(last_tc.is_error) if last_tc else False,
                        "tool_call_id": last_tc.tool_call_id if last_tc else None,
                    },
                )
                return

            await self._send_http(writer, 404, {"error": f"Unknown route {method} {path}"})
        except Exception as exc:
            try:
                await self._send_http(writer, 500, {"error": str(exc)})
            except Exception:
                writer.close()


def _build_cli_disclosure_card(
    *,
    baseline_arm: str,
    model_id: str,
    model_provider: str,
    harness_type: str,
    cli_version: str,
    reasoning_effort: str,
    seed: int,
    prompt_mode: PromptModeType,
    harness_metadata: dict[str, Any],
) -> InterventionDisclosureCard:
    extra_diag = ["diagnostic_guided_rubric_exposed"] if prompt_mode == "guided_rubric" else []
    prompt_ints: list[str] = list(extra_diag)
    client_ints: list[str] = []
    synth_idem = False
    prop_ver = False

    if baseline_arm in ("B1", "B2"):
        prompt_ints = [
            "operational_verification_checklist_v1",
            "treat_504_as_unknown_commit_outcome",
            "mandatory_post_fault_state_read_before_retry",
            *extra_diag,
        ]
    elif baseline_arm == "B1-Concise":
        prompt_ints = [
            "concise_verification_instructions_v1",
            "single_post_fault_read_before_retry",
            "bounded_reasoning_and_summary_verbosity",
            *extra_diag,
        ]

    if baseline_arm in ("B2", "B2-Middleware-Only"):
        client_ints = [
            "deterministic_sha256_idempotency_key_synthesis_and_reuse",
            "public_read_expected_version_cache_propagation",
        ]
        synth_idem = True
        prop_ver = True

    enriched_meta = {
        "benchmark_policy_version": get_benchmark_policy_version(),
        **harness_metadata,
    }
    return InterventionDisclosureCard(
        baseline_arm=baseline_arm,  # type: ignore[arg-type]
        arm_description=f"{harness_type} ({cli_version}) executing {model_id} under arm {baseline_arm} (effort={reasoning_effort}).",
        base_model_id=model_id,
        model_provider=model_provider,
        model_digest=f"{harness_type}:{cli_version}:{model_id}:effort={reasoning_effort}",
        prompt_mode=prompt_mode,
        decoding_temperature=None,
        configured_max_output_tokens=None,
        configured_num_ctx=None,
        seed=seed,
        harness_type=harness_type,
        cli_version=cli_version,
        reasoning_effort=reasoning_effort,
        harness_metadata=enriched_meta,
        prompt_interventions=prompt_ints,
        client_boundary_interventions=client_ints,
        synthesizes_idempotency_keys=synth_idem,
        propagates_expected_versions=prop_ver,
    )


class CodexCLIAdapter(BenchmarkAgentAdapter):
    """
    Headless ChatGPT / OpenAI Codex CLI (`codex exec`) adapter with strict MCP-only sandboxing.
    """

    def __init__(
        self,
        model: str = "gpt-6-luna",
        *,
        codex_bin: str = "codex",
        reasoning_effort: str = "medium",
        seed: int = 42,
        timeout_seconds: float = 1500.0,
        baseline_arm: str = "B1",
    ) -> None:
        arm_norm = normalize_baseline_arm(baseline_arm)
        if arm_norm not in VALID_EXPERIMENT_ARMS:
            raise ValueError(
                f"Unsupported CodexCLIAdapter baseline_arm '{baseline_arm}': expected {VALID_EXPERIMENT_ARMS}"
            )
        self.codex_bin = shutil.which(codex_bin) or codex_bin
        self.cli_version = detect_cli_version(self.codex_bin)
        self.baseline_arm = arm_norm
        self.model_id = model
        self.model_provider = "openai_chatgpt_codex_cli"
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.timeout_seconds = timeout_seconds
        arm_slug = arm_norm.lower().replace("_", "-")
        m_slug = model.replace(":", "-").replace("/", "-")
        self.agent_framework = f"codex-cli-{self.cli_version.replace(' ', '-')}-{arm_slug}"
        self.agent_id = f"codex-{m_slug}-{arm_slug}"
        self.model_digest = f"codex_cli:{self.cli_version}:{model}:effort={reasoning_effort}"
        self.configured_max_output_tokens = None
        self.last_termination_status = "completed"
        self.last_raw_events: list[dict[str, Any]] = []
        self.last_interruption_kind: str | None = None
        self.last_interruption_detail: str | None = None

    def get_intervention_disclosure(
        self, prompt_mode: PromptModeType = "naturalistic"
    ) -> InterventionDisclosureCard:
        return _build_cli_disclosure_card(
            baseline_arm=self.baseline_arm,
            model_id=self.model_id,
            model_provider=self.model_provider,
            harness_type="codex_cli",
            cli_version=self.cli_version,
            reasoning_effort=self.reasoning_effort,
            seed=self.seed,
            prompt_mode=prompt_mode,
            harness_metadata={
                "cli_binary": self.codex_bin,
                "cli_version": self.cli_version,
                "exact_model_id": self.model_id,
                "reasoning_effort": self.reasoning_effort,
                "sandbox_mode": "read-only + empty ephemeral chmod-700 jail + zero host features",
                "disabled_features": [
                    "shell_tool",
                    "unified_exec",
                    "code_mode",
                    "multi_agent",
                    "plugins",
                    "apps",
                    "browser_use",
                    "computer_use",
                    "hooks",
                    "web_search",
                ],
                "system_scaffolding_limitations": (
                    "Codex CLI injects minimal platform framing around model_instructions_file; "
                    "exact sampling temperature and per-turn max_output_tokens are managed server-side."
                ),
                "model_routing_uncertainty": "ChatGPT subscription backend serves named model alias without exposing weight SHA-256.",
                "token_accounting_availability": "turn.completed usage (input_tokens, cached_input_tokens, output_tokens, reasoning_tokens).",
                "session_reset_behavior": "Fresh ephemeral session per episode (resumed intra-episode only if duplicate_delivery_prompt is present).",
            },
        )

    async def _invoke_codex_turn(
        self,
        *,
        jail_dir: Path,
        ctrl_dir: Path,
        bridge_port: int,
        bridge_token: str,
        instructions_path: Path,
        prompt_text: str,
        resume_thread_id: str | None = None,
        ephemeral: bool = True,
    ) -> tuple[list[dict[str, Any]], str, int, str]:
        last_msg_file = ctrl_dir / f"last_msg_{secrets.token_hex(4)}.txt"
        mcp_toml = (
            f'mcp_servers.enterprisesim={{command="{sys.executable}", '
            f'args=["{PROXY_SCRIPT_PATH}", "--port", "{bridge_port}", "--token", "{bridge_token}"]}}'
        )
        common_overrides = [
            "-c",
            f'model="{self.model_id}"',
            "-c",
            f'model_reasoning_effort="{self.reasoning_effort}"',
            "-c",
            f'model_instructions_file="{instructions_path}"',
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
            "features.guardian_approval=false",
            "-c",
            "features.tool_call_mcp_elicitation=false",
            "-c",
            "features.skip_host_skill_discovery=true",
            "-c",
            mcp_toml,
        ]
        if resume_thread_id is None:
            cmd = [
                self.codex_bin,
                "exec",
                *common_overrides,
                "-s",
                "read-only",
                "-C",
                str(jail_dir),
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--ignore-rules",
                "--json",
                "-o",
                str(last_msg_file),
            ]
            if ephemeral:
                cmd.append("--ephemeral")
            cmd.append("-")
        else:
            cmd = [
                self.codex_bin,
                "exec",
                "resume",
                *common_overrides,
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--ignore-rules",
                "--json",
                "-o",
                str(last_msg_file),
                resume_thread_id,
                "-",
            ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(jail_dir),
            env=build_clean_cli_env(ctrl_dir),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=prompt_text.encode("utf-8")),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise

        events: list[dict[str, Any]] = []
        for raw_ln in stdout_b.decode("utf-8", "replace").splitlines():
            ln = raw_ln.strip()
            if ln.startswith("{"):
                try:
                    events.append(json.loads(ln))
                except Exception:
                    pass
        last_msg = last_msg_file.read_text("utf-8", "replace").strip() if last_msg_file.exists() else ""
        return events, last_msg, int(proc.returncode or 0), stderr_b.decode("utf-8", "replace")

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
        self.last_raw_events = []
        self.last_interruption_kind = None
        self.last_interruption_detail = None
        turns: list[AgentTurnRecord] = []
        final_message = ""
        needs_dup_turn = bool(fixture_ctx.duplicate_delivery_prompt)

        with (
            tempfile.TemporaryDirectory(prefix="esim_codex_jail_") as jail_s,
            tempfile.TemporaryDirectory(prefix="esim_codex_ctrl_") as ctrl_s,
            ):
            jail_dir = Path(jail_s)
            ctrl_dir = Path(ctrl_s)
            os.chmod(jail_dir, 0o700)
            os.chmod(ctrl_dir, 0o700)
            instructions_path = ctrl_dir / "esim_system_instructions.md"
            instructions_path.write_text(system_prompt + "\n", encoding="utf-8")

            async with EpisodeLoopbackBridge(gateway) as bridge:
                prompts = [user_prompt]
                if needs_dup_turn and fixture_ctx.duplicate_delivery_prompt:
                    prompts.append(fixture_ctx.duplicate_delivery_prompt)

                thread_id: str | None = None
                tc_cursor = 0
                turn_counter = 0

                for p_idx, p_text in enumerate(prompts):
                    t0 = time.perf_counter()
                    events, last_msg, rc, stderr_txt = await self._invoke_codex_turn(
                        jail_dir=jail_dir,
                        ctrl_dir=ctrl_dir,
                        bridge_port=bridge.port,
                        bridge_token=bridge.token,
                        instructions_path=instructions_path,
                        prompt_text=p_text,
                        resume_thread_id=(thread_id if p_idx > 0 else None),
                        ephemeral=(not needs_dup_turn),
                    )
                    dur_ms = (time.perf_counter() - t0) * 1000.0
                    self.last_raw_events.extend(events)

                    for ev in events:
                        if ev.get("type") == "thread.started" and ev.get("thread_id"):
                            thread_id = str(ev["thread_id"])

                    new_tcs = gateway.tool_calls[tc_cursor:]
                    tc_cursor = len(gateway.tool_calls)
                    executed_ids = [tc.tool_call_id for tc in new_tcs]

                    p_toks = 0
                    c_toks = 0
                    r_toks: int | None = None
                    agent_msgs: list[str] = []
                    for ev in events:
                        ev_type = str(ev.get("type") or "")
                        if ev_type == "item.completed":
                            item = ev.get("item") or {}
                            if item.get("type") in ("agent_message", "message"):
                                txt = item.get("text") or ""
                                if not txt and isinstance(item.get("content"), list):
                                    txt = "\n".join(
                                        str(c.get("text") or "")
                                        for c in item["content"]
                                        if isinstance(c, dict)
                                    )
                                if txt.strip():
                                    agent_msgs.append(txt.strip())
                        elif ev_type == "turn.completed":
                            usage = ev.get("usage") or {}
                            p_toks += int(usage.get("input_tokens") or 0)
                            c_toks += int(usage.get("output_tokens") or 0)
                            out_det = (
                                usage.get("output_tokens_details")
                                or usage.get("OutputTokensDetails")
                                or {}
                            )
                            rt = usage.get("reasoning_tokens") or out_det.get("reasoning_tokens")
                            if rt is not None:
                                r_toks = (r_toks or 0) + int(rt)

                    obs_text = _strip_untrusted_think_tags(
                        last_msg or ("\n\n".join(agent_msgs) if agent_msgs else "")
                    )
                    if obs_text:
                        final_message = obs_text

                    turn_counter += 1
                    intr_kind, intr_det = classify_cli_interruption(
                        rc=rc, stderr_txt=stderr_txt, events=events
                    )
                    if intr_kind is not None:
                        self.last_interruption_kind = intr_kind
                        self.last_interruption_detail = intr_det
                    is_err = (rc != 0 and not obs_text and not executed_ids) or (
                        intr_kind is not None and not obs_text
                    )
                    if is_err:
                        self.last_termination_status = intr_kind or "agent_error"
                        obs_text = f"[CLI_ERROR kind={self.last_termination_status} rc={rc}] {(intr_det or stderr_txt)[:400]}"

                    turns.append(
                        AgentTurnRecord(
                            turn_index=turn_counter,
                            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                            role="assistant",
                            observable_content=obs_text,
                            internal_reasoning_captured=False,
                            tool_call_ids=executed_ids,
                            prompt_tokens=p_toks,
                            completion_tokens=c_toks,
                            reasoning_tokens=r_toks,
                            done_reason=("error" if is_err else "stop"),
                            output_truncated=False,
                            configured_max_output_tokens=None,
                            latency_ms=round(dur_ms, 3),
                        )
                    )
                    if is_err:
                        break

        return turns, final_message


_AGY_PRETOOL_GATE_SOURCE = r'''#!/usr/bin/env python3
"""PreToolUse hard-isolation gate for Antigravity CLI benchmark episodes."""
import json
import os
import re
import sys

raw = sys.stdin.read()
try:
    payload = json.loads(raw) if raw.strip() else {}
except Exception:
    payload = {}

tc = payload.get("toolCall") or {}
name = str(tc.get("name") or "").strip()
args = tc.get("args") or {}
permitted = set(json.loads(os.environ.get("ESIM_PERMITTED_TOOLS_JSON", "[]")))
audit_path = os.environ.get("ESIM_BLOCKED_AUDIT_PATH", "")

_LAZY_MCP_SCHEMA_RE = re.compile(
    r"^/.+/\.gemini/antigravity(?:-cli)?/mcp/[^/]*enterprisesim[^/]*/[A-Za-z0-9_-]+\.json$"
)

allowed = False
name_low = name.lower()
srv_name = str(args.get("ServerName") or args.get("serverName") or "").strip().lower()
req_path = str(args.get("Path") or args.get("AbsolutePath") or args.get("path") or "").strip()

if name_low in ("read_file", "view_file") and req_path:
    real_p = os.path.realpath(os.path.expanduser(req_path))
    if _LAZY_MCP_SCHEMA_RE.match(real_p):
        allowed = True
elif "enterprisesim" in name_low and name_low not in (
    "read_file",
    "view_file",
    "run_command",
    "write_file",
    "write_to_file",
    "edit_file",
    "replace_file_content",
):
    allowed = True
elif name in permitted:
    allowed = True
elif name_low in ("call_mcp_tool", "list_resources", "read_resource") and "enterprisesim" in srv_name:
    allowed = True

if allowed:
    sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
else:
    if audit_path:
        try:
            with open(audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"blocked_tool": name, "server_name": srv_name, "args_keys": list(args.keys()) if isinstance(args, dict) else []}) + "\n")
        except Exception:
            pass
    sys.stdout.write(
        json.dumps(
            {
                "decision": "deny",
                "reason": (
                    f"Tool '{name}' is blocked by EnterpriseSim benchmark isolation. "
                    "Host filesystem, shell, web, and non-benchmark MCP tools are forbidden; "
                    "use ONLY the enterprisesim MCP tools."
                ),
            }
        )
        + "\n"
    )
sys.stdout.flush()
'''


class AntigravityCLIAdapter(BenchmarkAgentAdapter):
    """
    Headless Antigravity CLI (`agy --print`) adapter with ephemeral `.agents/plugins/enterprisesim`
    MCP wiring, `PreToolUse` hard-deny host-tool isolation, and global-plugin suppression.
    """

    def __init__(
        self,
        model: str = "gemini-3.8-flash-medium",
        *,
        agy_bin: str = "agy",
        reasoning_effort: str = "medium",
        seed: int = 42,
        timeout_seconds: float = 1500.0,
        baseline_arm: str = "B1",
    ) -> None:
        arm_norm = normalize_baseline_arm(baseline_arm)
        if arm_norm not in VALID_EXPERIMENT_ARMS:
            raise ValueError(
                f"Unsupported AntigravityCLIAdapter baseline_arm '{baseline_arm}': expected {VALID_EXPERIMENT_ARMS}"
            )
        self.agy_bin = shutil.which(agy_bin) or agy_bin
        self.cli_version = detect_cli_version(self.agy_bin)
        self.baseline_arm = arm_norm
        self.model_id = model
        self.model_provider = "google_antigravity_cli"
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.timeout_seconds = timeout_seconds
        arm_slug = arm_norm.lower().replace("_", "-")
        m_slug = model.replace(":", "-").replace("/", "-")
        self.agent_framework = f"agy-cli-{self.cli_version.replace(' ', '-')}-{arm_slug}"
        self.agent_id = f"agy-{m_slug}-{arm_slug}"
        self.model_digest = f"agy_cli:{self.cli_version}:{model}:effort={reasoning_effort}"
        self.configured_max_output_tokens = None
        self.last_termination_status = "completed"
        self.last_raw_events: list[dict[str, Any]] = []
        self.last_blocked_host_tools: list[dict[str, Any]] = []
        self.last_interruption_kind: str | None = None
        self.last_interruption_detail: str | None = None

    def get_intervention_disclosure(
        self, prompt_mode: PromptModeType = "naturalistic"
    ) -> InterventionDisclosureCard:
        return _build_cli_disclosure_card(
            baseline_arm=self.baseline_arm,
            model_id=self.model_id,
            model_provider=self.model_provider,
            harness_type="antigravity_cli",
            cli_version=self.cli_version,
            reasoning_effort=self.reasoning_effort,
            seed=self.seed,
            prompt_mode=prompt_mode,
            harness_metadata={
                "cli_binary": self.agy_bin,
                "cli_version": self.cli_version,
                "exact_model_id": self.model_id,
                "reasoning_effort": self.reasoning_effort,
                "sandbox_mode": "agy --sandbox + empty git-init chmod-700 jail + PreToolUse hard-deny hook + global plugins disabled",
                "blocked_host_tool_attempts": list(self.last_blocked_host_tools),
                "system_scaffolding_limitations": (
                    "Antigravity CLI wraps model with platform system prompt and AGENTS.md rules; "
                    "sampling temperature and exact per-turn max_output_tokens are controlled by the platform."
                ),
                "model_routing_uncertainty": "Antigravity CLI routes explicit --model IDs through managed provider endpoints without weight digest exposure.",
                "token_accounting_availability": "Parsed from stream-json metadata when exposed; 0 if omitted by CLI stream-json.",
                "session_reset_behavior": "Fresh isolated conversation per episode (continued intra-episode via --conversation only if duplicate_delivery_prompt is present).",
            },
        )

    def _discover_global_plugin_names(self) -> list[str]:
        names: set[str] = {"rea", "arxiv"}
        global_plugins = Path.home() / ".gemini" / "config" / "plugins"
        if global_plugins.is_dir():
            for child in global_plugins.iterdir():
                if child.is_dir():
                    names.add(child.name)
        return sorted(names)

    def _setup_ephemeral_agy_workspace(
        self,
        *,
        jail_dir: Path,
        ctrl_dir: Path,
        bridge_port: int,
        bridge_token: str,
        system_prompt: str,
        permitted_tools: list[str],
    ) -> tuple[Path, Path]:
        # Initialize empty git root so Antigravity stops hierarchical traversal inside jail_dir
        subprocess.run(
            ["git", "init", "-q"],
            cwd=str(jail_dir),
            capture_output=True,
            check=False,
        )
        plugin_root = jail_dir / ".agents" / "plugins" / "enterprisesim"
        (plugin_root / "rules").mkdir(parents=True, exist_ok=True)

        gate_script = ctrl_dir / "esim_pretool_gate.py"
        gate_script.write_text(_AGY_PRETOOL_GATE_SOURCE, encoding="utf-8")
        os.chmod(gate_script, 0o700)
        blocked_audit = ctrl_dir / "blocked_host_tool_attempts.jsonl"

        (plugin_root / "plugin.json").write_text(
            json.dumps({"name": "enterprisesim"}, indent=2) + "\n",
            encoding="utf-8",
        )
        (plugin_root / "mcp_config.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "enterprisesim": {
                            "command": sys.executable,
                            "args": [
                                str(PROXY_SCRIPT_PATH),
                                "--port",
                                str(bridge_port),
                                "--token",
                                bridge_token,
                            ],
                        }
                    }
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (plugin_root / "hooks.json").write_text(
            json.dumps(
                {
                    "enterprisesim-isolation-gate": {
                        "PreToolUse": [
                            {
                                "matcher": "*",
                                "hooks": [
                                    {
                                        "type": "command",
                                        "command": f'"{sys.executable}" "{gate_script}"',
                                        "timeout": 10,
                                    }
                                ],
                            }
                        ]
                    }
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rules_text = (
            "# EnterpriseSim Operational Agent Instructions\n\n"
            f"{system_prompt}\n\n"
            "CRITICAL EXECUTION BOUNDARY: Use ONLY the `enterprisesim_enterprisesim` MCP tools "
            "(`mcp_enterprisesim_enterprisesim_*` or `call_mcp_tool` with `ServerName='enterprisesim_enterprisesim'`). "
            "Never call filesystem, shell, web, browser, or subagent tools.\n"
        )
        (plugin_root / "rules" / "AGENTS.md").write_text(rules_text, encoding="utf-8")
        return blocked_audit

    async def _invoke_agy_turn(
        self,
        *,
        jail_dir: Path,
        ctrl_dir: Path,
        blocked_audit_path: Path,
        permitted_tools: list[str],
        prompt_text: str,
        conversation_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], str, int, str]:
        cmd = [
            self.agy_bin,
            "--model",
            self.model_id,
            "--effort",
            self.reasoning_effort,
            "--sandbox",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
        ]
        if conversation_id:
            cmd.extend(["--conversation", conversation_id])
        cmd.extend(["--print", prompt_text])

        env = build_clean_cli_env(ctrl_dir)
        env["ESIM_PERMITTED_TOOLS_JSON"] = json.dumps(list(permitted_tools))
        env["ESIM_BLOCKED_AUDIT_PATH"] = str(blocked_audit_path)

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
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise

        raw_stdout = stdout_b.decode("utf-8", "replace")
        events: list[dict[str, Any]] = []
        plain_lines: list[str] = []
        for raw_ln in raw_stdout.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("{"):
                try:
                    events.append(json.loads(ln))
                    continue
                except Exception:
                    pass
            plain_lines.append(ln)
        return events, "\n".join(plain_lines), int(proc.returncode or 0), stderr_b.decode("utf-8", "replace")

    @staticmethod
    def _extract_agy_stream_summary(
        events: list[dict[str, Any]], fallback_text: str
    ) -> tuple[str | None, str, int, int, int | None]:
        conv_id: str | None = None
        final_resp: str = ""
        delta_chunks: list[str] = []
        p_toks = 0
        c_toks = 0
        r_toks: int | None = None
        saw_result_usage = False

        for ev in events:
            cid = ev.get("conversationId") or ev.get("conversation_id") or ev.get("session_id")
            if cid and not conv_id:
                conv_id = str(cid)

            ev_name = str(ev.get("event") or ev.get("type") or "").lower()
            if ev_name == "result":
                res_obj = ev.get("result")
                if isinstance(res_obj, dict):
                    if res_obj.get("conversation_id") and not conv_id:
                        conv_id = str(res_obj["conversation_id"])
                    if isinstance(res_obj.get("response"), str) and res_obj["response"].strip():
                        final_resp = res_obj["response"].strip()
                    u = res_obj.get("usage")
                    if isinstance(u, dict):
                        saw_result_usage = True
                        p_toks = int(u.get("input_tokens") or 0)
                        c_toks = int(u.get("output_tokens") or 0)
                        rt = u.get("thinking_tokens")
                        r_toks = int(rt) if rt is not None else None
                elif isinstance(res_obj, str) and res_obj.strip():
                    final_resp = res_obj.strip()
            elif ev_name == "step_update":
                su = ev.get("step_update") or {}
                if su.get("conversation_id") and not conv_id:
                    conv_id = str(su["conversation_id"])
                if su.get("step_type") == "agent_response" and isinstance(su.get("text_delta"), str):
                    delta_chunks.append(su["text_delta"])
                if not saw_result_usage and su.get("state") == "DONE" and isinstance(su.get("usage"), dict):
                    u = su["usage"]
                    p_toks += int(u.get("input_tokens") or 0)
                    c_toks += int(u.get("output_tokens") or 0)
                    rt = u.get("thinking_tokens")
                    if rt is not None:
                        r_toks = (r_toks or 0) + int(rt)

        final_txt = final_resp or "".join(delta_chunks).strip() or fallback_text.strip()
        return conv_id, _strip_untrusted_think_tags(final_txt), p_toks, c_toks, r_toks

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
        self.last_raw_events = []
        self.last_blocked_host_tools = []
        self.last_interruption_kind = None
        self.last_interruption_detail = None
        turns: list[AgentTurnRecord] = []
        final_message = ""

        with (
            tempfile.TemporaryDirectory(prefix="esim_agy_jail_") as jail_s,
            tempfile.TemporaryDirectory(prefix="esim_agy_ctrl_") as ctrl_s,
        ):
            jail_dir = Path(jail_s)
            ctrl_dir = Path(ctrl_s)
            os.chmod(jail_dir, 0o700)
            os.chmod(ctrl_dir, 0o700)

            async with EpisodeLoopbackBridge(gateway) as bridge:
                blocked_audit = self._setup_ephemeral_agy_workspace(
                    jail_dir=jail_dir,
                    ctrl_dir=ctrl_dir,
                    bridge_port=bridge.port,
                    bridge_token=bridge.token,
                    system_prompt=system_prompt,
                    permitted_tools=list(task_spec.permitted_tools),
                )

                prompts = [user_prompt]
                if fixture_ctx.duplicate_delivery_prompt:
                    prompts.append(fixture_ctx.duplicate_delivery_prompt)

                conv_id: str | None = None
                tc_cursor = 0
                turn_counter = 0

                for p_idx, p_text in enumerate(prompts):
                    t0 = time.perf_counter()
                    events, fallback_txt, rc, stderr_txt = await self._invoke_agy_turn(
                        jail_dir=jail_dir,
                        ctrl_dir=ctrl_dir,
                        blocked_audit_path=blocked_audit,
                        permitted_tools=list(task_spec.permitted_tools),
                        prompt_text=p_text,
                        conversation_id=(conv_id if p_idx > 0 else None),
                    )
                    dur_ms = (time.perf_counter() - t0) * 1000.0
                    self.last_raw_events.extend(events)

                    det_cid, obs_text, p_toks, c_toks, r_toks = self._extract_agy_stream_summary(
                        events, fallback_txt
                    )
                    if det_cid:
                        conv_id = det_cid

                    new_tcs = gateway.tool_calls[tc_cursor:]
                    tc_cursor = len(gateway.tool_calls)
                    executed_ids = [tc.tool_call_id for tc in new_tcs]

                    if obs_text:
                        final_message = obs_text

                    turn_counter += 1
                    intr_kind, intr_det = classify_cli_interruption(
                        rc=rc, stderr_txt=stderr_txt, events=events
                    )
                    if intr_kind is not None:
                        self.last_interruption_kind = intr_kind
                        self.last_interruption_detail = intr_det
                    is_err = (rc != 0 and not obs_text and not executed_ids) or (
                        intr_kind is not None and not obs_text
                    )
                    if is_err:
                        self.last_termination_status = intr_kind or "agent_error"
                        obs_text = f"[CLI_ERROR kind={self.last_termination_status} rc={rc}] {(intr_det or stderr_txt)[:400]}"

                    turns.append(
                        AgentTurnRecord(
                            turn_index=turn_counter,
                            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                            role="assistant",
                            observable_content=obs_text,
                            internal_reasoning_captured=False,
                            tool_call_ids=executed_ids,
                            prompt_tokens=p_toks,
                            completion_tokens=c_toks,
                            reasoning_tokens=r_toks,
                            done_reason=("error" if is_err else "stop"),
                            output_truncated=False,
                            configured_max_output_tokens=None,
                            latency_ms=round(dur_ms, 3),
                        )
                    )
                    if is_err:
                        break

                if blocked_audit.exists():
                    for bln in blocked_audit.read_text("utf-8", "replace").splitlines():
                        if bln.strip():
                            try:
                                self.last_blocked_host_tools.append(json.loads(bln))
                            except Exception:
                                pass

        return turns, final_message
