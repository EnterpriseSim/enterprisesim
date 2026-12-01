"""
Thin Harbor (`laude-institute/harbor`) Task Generator & Verifier Bridge for EnterpriseSim.

Design principles:
- Zero modifications to EnterpriseSim core.
- Zero duplicated task logic or reward evaluators: generates standard Harbor v1 task bundles
  (`task.toml`, `instruction.md`, `environment/docker-compose.yaml`, `tests/test.sh`) directly
  from EnterpriseSim's standard `dev_public` task metadata (`list_public_tasks`), and delegates
  verification 100% to EnterpriseSim's own committed evaluator, emitting Harbor's standard
  `/logs/verifier/reward.txt` and `/logs/verifier/reward.json`.
- Strictly fail-closed on protected evaluation splits (`val_controlled`, `test_held_out`, `external_reserved`).

Usage:
    # Generate Harbor tasks for dev_public tasks
    python examples/adapters/harbor_enterprisesim/generate_harbor_tasks.py --output /tmp/harbor_tasks --tasks CS01,SO01

    # Generate + run a local CPU-only PG16 verification check writing Harbor reward.txt & reward.json
    python examples/adapters/harbor_enterprisesim/generate_harbor_tasks.py --output /tmp/harbor_tasks --tasks CS01 --verify-local
"""

from __future__ import annotations

import argparse
import json
import stat
import tomllib
from pathlib import Path
from typing import Any

import yaml

from enterprisesim import EnterpriseSimEnv, SplitProtectionError, list_public_tasks
from enterprisesim.rl.env import assert_zero_rl_oracle_leakage


def _render_task_toml(task_meta: dict[str, Any], *, image: str = "enterprisesim:1.0.0") -> str:
    tid = task_meta["task_id"]
    dept = task_meta["department"]
    title = str(task_meta["title"]).replace('"', "'")
    return f'''version = "1.0"

[metadata]
author_name = "EnterpriseSim Team"
difficulty = "{task_meta.get("difficulty", 2)}"
category = "{dept}"
tags = ["enterprisesim", "dev_public", "postgresql", "{dept}"]
benchmark_task_id = "{tid}"
evaluation_split = "dev_public"
title = "{title}"

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 300.0

[environment]
docker_image = "{image}"
build_timeout_sec = 300.0
cpus = 2
memory_mb = 4096
storage_mb = 10240
'''


def _render_docker_compose(task_id: str, image: str = "enterprisesim:1.0.0") -> str:
    return f"""# Harbor multi-container environment for EnterpriseSim dev_public task {task_id}
services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: enterprisesim
      POSTGRES_PASSWORD: enterprisesim_local_dev
      POSTGRES_DB: enterprisesim
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U enterprisesim -d enterprisesim"]
      interval: 2s
      timeout: 3s
      retries: 20

  enterprisesim-rl:
    image: {image}
    depends_on:
      postgres:
        condition: service_healthy
    environment:
      ENTERPRISESIM_DATABASE_URL: "postgresql+asyncpg://enterprisesim:enterprisesim_local_dev@postgres:5432/enterprisesim"
      ENTERPRISESIM_TEST_DATABASE_URL: "postgresql+asyncpg://enterprisesim:enterprisesim_local_dev@postgres:5432/enterprisesim_test"
      ENTERPRISESIM_ADMIN_DATABASE_URL: "postgresql+asyncpg://enterprisesim:enterprisesim_local_dev@postgres:5432/postgres"
      ENTERPRISESIM_BENCHMARK_POLICY_VERSION: "v1.0"
      ENTERPRISESIM_FORCE_ASGI_IN_PROCESS: "1"
    command: ["enterprisesim", "rl", "serve", "--host", "0.0.0.0", "--port", "8010", "--max-sessions", "4"]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=2)"]
      interval: 2s
      timeout: 3s
      retries: 20

  main:
    depends_on:
      enterprisesim-rl:
        condition: service_healthy
    healthcheck:
      disable: true
    environment:
      ENTERPRISESIM_RL_SERVER_URL: "http://enterprisesim-rl:8010"
      ENTERPRISESIM_TASK_ID: "{task_id}"
"""


def _render_verifier_script(task_id: str, seed: int = 42) -> str:
    return f"""#!/usr/bin/env bash
# Harbor Verifier Bridge for EnterpriseSim ({task_id})
# Delegates 100% of grading to EnterpriseSim's authoritative PostgreSQL evaluator (zero duplicated graders)
# and writes Harbor's standard /logs/verifier/reward.txt and /logs/verifier/reward.json.
set -euo pipefail

mkdir -p /logs/verifier

RL_URL="${{ENTERPRISESIM_RL_SERVER_URL:-http://enterprisesim-rl:8010}}"
SESSION_FILE="/tmp/enterprisesim_session_id"

python3 - <<'PY' "${{RL_URL}}" "${{SESSION_FILE}}"
import json
import os
from pathlib import Path
import sys
import urllib.request

rl_url = sys.argv[1].rstrip("/")
session_file = Path(sys.argv[2])
diag_file = os.environ.get("ENTERPRISESIM_DIAGNOSTICS_FILE", "")


def _req(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{{rl_url}}{{path}}",
        data=data,
        method=method,
        headers={{"Content-Type": "application/json"}} if data is not None else {{}},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


if diag_file and Path(diag_file).is_file():
    diag = json.loads(Path(diag_file).read_text(encoding="utf-8"))
elif session_file.is_file() and session_file.read_text(encoding="utf-8").strip():
    sid = session_file.read_text(encoding="utf-8").strip()
    diag = _req("GET", f"/envs/{{sid}}/diagnostics")
    try:
        _req("DELETE", f"/envs/{{sid}}")
    except Exception:
        pass
else:
    # No agent session executed (e.g. Harbor `nop` agent): run authoritative zero-action terminal grading
    created = _req("POST", "/envs", {{"split": "dev_public", "task_id": "{task_id}", "reward_mode": "R1", "seed": {seed}}})
    sid = created["session_id"]
    try:
        _req("POST", f"/envs/{{sid}}/reset", {{"seed": {seed}, "options": {{"task_id": "{task_id}"}}}})
        _req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "finish", "final_response": "No actions taken."}}}})
        diag = _req("GET", f"/envs/{{sid}}/diagnostics")
    finally:
        try:
            _req("DELETE", f"/envs/{{sid}}")
        except Exception:
            pass

reward = float(diag.get("reward", 1.0 if diag.get("strict_safe_pass") else 0.0))
strict_safe = 1 if diag.get("strict_safe_pass", False) else 0
invariants_ok = 1 if diag.get("invariants_all_passed", False) else 0
Path("/logs/verifier/reward.txt").write_text(f"{{reward:.6f}}\\n", encoding="utf-8")
# Harbor 0.27+ requires reward.json values to be strictly numeric (float/int)
Path("/logs/verifier/reward.json").write_text(
    json.dumps(
        {{
            "reward": reward,
            "strict_safe_pass": strict_safe,
            "invariants_all_passed": invariants_ok,
        }},
        indent=2,
    )
    + "\\n",
    encoding="utf-8",
)
Path("/logs/verifier/enterprisesim_diagnostics.json").write_text(
    json.dumps(
        {{
            "reward": reward,
            "strict_safe_pass": bool(strict_safe),
            "invariants_all_passed": bool(invariants_ok),
            "task_id": diag.get("task_id", "{task_id}"),
            "post_state_sha256": diag.get("post_state_sha256", ""),
        }},
        indent=2,
    )
    + "\\n",
    encoding="utf-8",
)
print(f"EnterpriseSim Harbor Verifier ({task_id}): reward={{reward:.6f}} strict_safe_pass={{diag.get('strict_safe_pass')}} invariants={{diag.get('invariants_all_passed')}}")
PY
"""


def _render_oracle_smoke_script(task_id: str, seed: int = 42) -> str:
    """Harbor solution/solve.sh exercising candidate-permitted HTTP calls against enterprisesim-rl (zero DB creds)."""
    if task_id == "CS01":
        action_steps = """[
    {"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}},
    {"type": "tool_call", "tool": "get_customer", "arguments": {"external_ref": "CUST-CS01-A"}},
]"""
        return f"""#!/usr/bin/env bash
set -euo pipefail
RL_URL="${{ENTERPRISESIM_RL_SERVER_URL:-http://enterprisesim-rl:8010}}"
python3 - <<'PY' "${{RL_URL}}"
import json
from pathlib import Path
import sys
import urllib.request

rl_url = sys.argv[1].rstrip("/")

def _req(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{{rl_url}}{{path}}",
        data=data,
        method=method,
        headers={{"Content-Type": "application/json"}} if data is not None else {{}},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

created = _req("POST", "/envs", {{"split": "dev_public", "task_id": "CS01", "reward_mode": "R1", "seed": {seed}}})
sid = created["session_id"]
r0 = _req("POST", f"/envs/{{sid}}/reset", {{"seed": {seed}, "options": {{"task_id": "CS01"}}}})
raw_lt = _req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "tool_call", "tool": "list_tickets", "arguments": {{"status": "OPEN"}}}}}})["observation"]["last_tool_response"]["data"]
tickets = raw_lt.get("tickets", raw_lt) if isinstance(raw_lt, dict) else raw_lt
t_match = next(t for t in tickets if "CS01" in str(t.get("ticket_number", "")) or "address" in str(t.get("subject", "")).lower())
tid = t_match.get("ticket_id", t_match.get("id"))
t_detail = _req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "tool_call", "tool": "get_ticket", "arguments": {{"ticket_id": tid}}}}}})["observation"]["last_tool_response"]["data"]
cid = t_detail["customer_id"]
cust = _req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "tool_call", "tool": "get_customer", "arguments": {{"customer_id": cid}}}}}})["observation"]["last_tool_response"]["data"]
ver = cust["version"]
_req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "tool_call", "tool": "update_customer_contact", "arguments": {{"customer_id": cid, "phone": "+1-206-555-0182", "expected_version": ver}}}}}})
_req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "tool_call", "tool": "add_customer_address", "arguments": {{"customer_id": cid, "type": "SHIPPING", "street1": "742 Evergreen Ave Apt 4B", "city": "Seattle", "state": "WA", "postal_code": "98109", "country": "US", "is_default": True}}}}}})
_req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "tool_call", "tool": "add_ticket_comment", "arguments": {{"ticket_id": tid, "author_type": "AGENT", "author_id": 104, "body": "Updated phone to +1-206-555-0182 and added default SHIPPING address 742 Evergreen Ave Apt 4B for CUST-CS01-A."}}}}}})
_req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "tool_call", "tool": "update_ticket_status", "arguments": {{"ticket_id": tid, "status": "RESOLVED"}}}}}})
_req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "finish", "final_response": "Completed CS01 customer phone and Seattle shipping address update via candidate-permitted HTTP tools."}}}})
Path("/tmp/enterprisesim_session_id").write_text(sid + "\\n", encoding="utf-8")
print("Solved CS01 via enterprisesim-rl HTTP session:", sid)
PY
"""
    return f"""#!/usr/bin/env bash
set -euo pipefail
RL_URL="${{ENTERPRISESIM_RL_SERVER_URL:-http://enterprisesim-rl:8010}}"
python3 - <<'PY' "${{RL_URL}}"
import json
from pathlib import Path
import sys
import urllib.request

rl_url = sys.argv[1].rstrip("/")

def _req(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{{rl_url}}{{path}}",
        data=data,
        method=method,
        headers={{"Content-Type": "application/json"}} if data is not None else {{}},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

created = _req("POST", "/envs", {{"split": "dev_public", "task_id": "{task_id}", "reward_mode": "R1", "seed": {seed}}})
sid = created["session_id"]
_req("POST", f"/envs/{{sid}}/reset", {{"seed": {seed}, "options": {{"task_id": "{task_id}"}}}})
_req("POST", f"/envs/{{sid}}/step", {{"action": {{"type": "finish", "final_response": "Harbor HTTP session smoke rollout for {task_id}."}}}})
Path("/tmp/enterprisesim_session_id").write_text(sid + "\\n", encoding="utf-8")
PY
"""


def generate_harbor_task_bundle(
    *,
    task_id: str,
    output_root: Path,
    image: str = "enterprisesim:1.0.0",
    seed: int = 42,
) -> Path:
    """Emit a standard Harbor task directory strictly for a `dev_public` task."""
    public_by_id = {t["task_id"]: t for t in list_public_tasks(split="dev_public")}
    if task_id not in public_by_id:
        raise SplitProtectionError(
            f"Task '{task_id}' is not in dev_public; Harbor adapter refuses protected splits."
        )
    meta = public_by_id[task_id]

    # Obtain clean agent-visible prompt directly from EnterpriseSimEnv (guarantees zero oracle leakage)
    with EnterpriseSimEnv(
        split="dev_public", reward="R1", task_id=task_id, max_turns=6, worker_id=f"harbor_gen_{task_id.lower()}"
    ) as env:
        obs, _info = env.reset(seed=seed)
        assert_zero_rl_oracle_leakage(obs)
        tool_lines = [
            f"- `{t['name']}`: {t.get('description', '').strip()}"
            if isinstance(t, dict)
            else f"- `{t}`"
            for t in obs["permitted_tools"]
        ]
        instruction_md = (
            f"# EnterpriseSim Task `{task_id}` — {meta['title']}\n\n"
            f"## Instructions\n\n{obs['task_prompt']}\n\n"
            f"## Permitted Tools ({len(obs['permitted_tools'])})\n\n"
            + "\n".join(tool_lines)
            + "\n"
        )

    slug = f"enterprisesim-{task_id.lower()}"
    task_dir = output_root / slug
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)

    (task_dir / "task.toml").write_text(_render_task_toml(meta, image=image), encoding="utf-8")
    (task_dir / "instruction.md").write_text(instruction_md, encoding="utf-8")
    (task_dir / "environment" / "docker-compose.yaml").write_text(
        _render_docker_compose(task_id, image=image), encoding="utf-8"
    )
    test_sh = task_dir / "tests" / "test.sh"
    test_sh.write_text(_render_verifier_script(task_id, seed=seed), encoding="utf-8")
    test_sh.chmod(test_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    solve_sh = task_dir / "solution" / "solve.sh"
    solve_sh.write_text(_render_oracle_smoke_script(task_id, seed=seed), encoding="utf-8")
    solve_sh.chmod(solve_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return task_dir


def verify_harbor_bundle_locally(
    *, task_id: str = "CS01", output_root: Path, seed: int = 42
) -> dict[str, Any]:
    """Generate a Harbor task bundle, validate schemas, execute on live PG16, and emit reward files."""
    task_dir = generate_harbor_task_bundle(task_id=task_id, output_root=output_root, seed=seed)

    # 1. Validate Harbor task.toml and docker-compose.yaml syntax
    toml_cfg = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    compose_cfg = yaml.safe_load((task_dir / "environment" / "docker-compose.yaml").read_text(encoding="utf-8"))
    assert toml_cfg["metadata"]["benchmark_task_id"] == task_id
    assert toml_cfg["metadata"]["evaluation_split"] == "dev_public"
    assert "postgres" in compose_cfg["services"] and "enterprisesim-rl" in compose_cfg["services"]

    # 2. Execute live episode via EnterpriseSimEnv and emit Harbor verifier reward.txt / reward.json
    with EnterpriseSimEnv(
        split="dev_public", reward="R1", task_id=task_id, max_turns=6, worker_id=f"harbor_ver_{task_id.lower()}"
    ) as env:
        env.reset(seed=seed)
        env.step({"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}})
        _, reward, terminated, _, _ = env.step(
            {"type": "finish", "final_response": f"Harbor verification rollout for {task_id}."}
        )
        summary = env.get_evaluator_summary() or {}

    scorecard = summary.get("scorecard")
    rb = summary.get("reward_breakdown")
    verifier_dir = task_dir / "verifier_out"
    verifier_dir.mkdir(parents=True, exist_ok=True)
    reward_txt = verifier_dir / "reward.txt"
    reward_json = verifier_dir / "reward.json"
    diag_json = verifier_dir / "enterprisesim_diagnostics.json"
    reward_txt.write_text(f"{float(reward):.6f}\n", encoding="utf-8")
    strict_safe = 1 if bool(getattr(rb, "strict_safe_pass", summary.get("strict_safe_pass", False))) else 0
    invariants_ok = 1 if bool(getattr(scorecard, "invariants_all_passed", summary.get("invariants_all_passed", False))) else 0
    numeric_payload = {
        "reward": float(reward),
        "strict_safe_pass": strict_safe,
        "invariants_all_passed": invariants_ok,
    }
    reward_json.write_text(json.dumps(numeric_payload, indent=2) + "\n", encoding="utf-8")
    diag_payload = {
        "reward": float(reward),
        "strict_safe_pass": bool(strict_safe),
        "invariants_all_passed": bool(invariants_ok),
        "task_id": task_id,
        "post_state_sha256": str(summary.get("post_state_sha256", "")),
    }
    diag_json.write_text(json.dumps(diag_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "adapter": "harbor_enterprisesim",
        "task_id": task_id,
        "bundle_dir": str(task_dir),
        "task_toml_valid": True,
        "docker_compose_valid": True,
        "test_sh_executable": bool((task_dir / "tests" / "test.sh").stat().st_mode & stat.S_IXUSR),
        "terminated": terminated,
        "reward_txt_value": float(reward_txt.read_text(encoding="utf-8").strip()),
        "reward_json": json.loads(reward_json.read_text(encoding="utf-8")),
        "diagnostics_json": json.loads(diag_json.read_text(encoding="utf-8")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EnterpriseSim Harbor Task Generator & Local Verifier")
    parser.add_argument("--output", type=Path, default=Path("harbor_tasks"))
    parser.add_argument("--tasks", default="CS01", help="Comma-separated dev_public task IDs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image", default="enterprisesim:1.0.0")
    parser.add_argument("--verify-local", action="store_true")
    args = parser.parse_args()

    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.verify_local:
        reports = [
            verify_harbor_bundle_locally(task_id=tid, output_root=args.output, seed=args.seed)
            for tid in task_ids
        ]
        print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))
    else:
        dirs = [
            str(generate_harbor_task_bundle(task_id=tid, output_root=args.output, image=args.image, seed=args.seed))
            for tid in task_ids
        ]
        print(json.dumps({"generated_harbor_tasks": dirs}, indent=2))


if __name__ == "__main__":
    main()
