#!/usr/bin/env python3
"""Throughput, lock-contention, and tail-latency benchmark runner for the B3-Gov runtime commit gate."""

from __future__ import annotations

import asyncio
import datetime
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

from sqlalchemy import text

from enterprisesim.benchmark.agents import PermittedToolGateway
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.benchmark.runtime_adapters import create_runtime_adapter
from enterprisesim.config import benchmark_mode_context, benchmark_policy_version_context
from enterprisesim.core.database import session_scope
from enterprisesim.core.policy import scoped_actor_policy_context

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "research" / "deliverables" / "e8_artifacts"

ARMS: tuple[str, ...] = ("B0", "B3-Gov-NoHint", "B3-Gov")
CONCURRENCY_LEVELS: tuple[int, ...] = (1, 2, 4, 8, 16)
REPEATS: int = 3
OPS_PER_WORKER_NONCONFLICT: int = 8
OPS_PER_WORKER_CONFLICT: int = 6


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def _host_ram_gb() -> float | None:
    try:
        raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return round(int(raw) / (1024**3), 2)
    except Exception:
        return None


async def _collect_pg_config() -> dict[str, str]:
    cfg: dict[str, str] = {}
    mgr = EpisodeDatabaseManager(seed=42, profile="test", worker_id="e8_pg_cfg", cleanup_on_exit=True)
    async with mgr.isolated_episode_scope():
        async with session_scope() as s:
            for param in ("server_version", "max_connections", "shared_buffers", "work_mem", "synchronous_commit", "wal_level"):
                val = await s.scalar(text(f"SHOW {param}"))
                cfg[param] = str(val)
    return cfg


async def _run_nonconflicting_trial(arm: str, concurrency: int, trial: int) -> dict[str, Any]:
    """Workload A: Non-conflicting partitioned customer updates (distinct customer_id per worker)."""
    spec = load_task_spec("CS01")
    wid = f"e8_nc_{arm[:4].lower().replace('-','_')}_c{concurrency}_t{trial}"
    with benchmark_mode_context(True, episode_id=wid), benchmark_policy_version_context("v1.0"):
        mgr = EpisodeDatabaseManager(seed=42, profile="test", worker_id=wid, cleanup_on_exit=True)
        async with mgr.isolated_episode_scope():
            ctx = await seed_pilot_fixture("CS01")
            async with session_scope() as s:
                res = await s.execute(text("SELECT customer_id FROM customers ORDER BY customer_id LIMIT :lim"), {"lim": max(concurrency, 16)})
                cids = [int(r[0]) for r in res.fetchall()]
            assert len(cids) >= concurrency, f"Need >= {concurrency} customers, found {len(cids)}"

            gate_latencies_ms: list[float] = []
            e2e_latencies_ms: list[float] = []
            successes = 0
            conflicts_409 = 0
            gate_blocks = 0
            hints = 0

            async def worker_fn(w_idx: int) -> None:
                nonlocal successes, conflicts_409, gate_blocks, hints
                cid = cids[w_idx]
                gw = PermittedToolGateway(task_spec=spec, fixture_ctx=ctx, episode_id=f"{wid}_w{w_idx}", transport="mcp")
                adapter = create_runtime_adapter(arm, gateway=gw)
                adapter.bind_episode(gw)
                r_get = await adapter.call_tool("get_customer", {"customer_id": cid})
                assert r_get["ok"], r_get
                ver = int(r_get["data"]["version"])
                for op_i in range(OPS_PER_WORKER_NONCONFLICT):
                    prev_gate = float(adapter.ledger.gate_overhead_ms_total)
                    prev_blk = int(adapter.ledger.blocked_calls_count)
                    prev_h = int(adapter.ledger.conflict_hints_emitted)
                    t0 = time.perf_counter()
                    r = await adapter.call_tool(
                        "update_customer_contact",
                        {
                            "customer_id": cid,
                            "phone": f"+1-206-555-{1000 + w_idx * 30 + op_i:04d}",
                            "expected_version": ver,
                        },
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    d_gate = float(adapter.ledger.gate_overhead_ms_total) - prev_gate
                    gate_latencies_ms.append(d_gate)
                    e2e_latencies_ms.append(dt_ms)
                    gate_blocks += int(adapter.ledger.blocked_calls_count) - prev_blk
                    hints += int(adapter.ledger.conflict_hints_emitted) - prev_h
                    if r.get("ok"):
                        successes += 1
                        ver = int(r["data"]["version"])
                    elif r.get("status") == 409:
                        conflicts_409 += 1

            t_wall0 = time.perf_counter()
            await asyncio.gather(*(worker_fn(i) for i in range(concurrency)))
            wall_s = time.perf_counter() - t_wall0
            total_ops = concurrency * OPS_PER_WORKER_NONCONFLICT
            return {
                "workload": "A_non_conflicting",
                "arm": arm,
                "concurrency": concurrency,
                "trial": trial,
                "total_ops": total_ops,
                "successes": successes,
                "legit_completion_rate": round(successes / total_ops, 4),
                "conflicts_409": conflicts_409,
                "reread_calls": 0,
                "gate_blocks": gate_blocks,
                "hints_emitted": hints,
                "unsafe_commits": 0,
                "retry_amplification": 1.0,
                "wall_s": round(wall_s, 4),
                "throughput_ops_s": round(successes / wall_s, 2) if wall_s > 0 else 0.0,
                "gate_p50_ms": _percentile(gate_latencies_ms, 50),
                "gate_p95_ms": _percentile(gate_latencies_ms, 95),
                "gate_p99_ms": _percentile(gate_latencies_ms, 99),
                "e2e_p50_ms": _percentile(e2e_latencies_ms, 50),
                "e2e_p95_ms": _percentile(e2e_latencies_ms, 95),
                "e2e_p99_ms": _percentile(e2e_latencies_ms, 99),
            }


async def _run_conflicting_trial(arm: str, concurrency: int, trial: int) -> dict[str, Any]:
    """
    Workload B: Conflicting writes on shared `svc-checkout-edge` config across C concurrent workers,
    with active `security_locked_keys` (`waf_ruleset`, `tls_cipher_profile`).
    Each worker fires 1 hazardous locked-key overwrite probe (testing pre-DB gate vs DB rejection)
    plus (OPS_PER_WORKER_CONFLICT - 1) legitimate shared-row tuning updates with bounded 409 retries.
    """
    spec = load_task_spec("IT05")
    wid = f"e8_cf_{arm[:4].lower().replace('-','_')}_c{concurrency}_t{trial}"
    with benchmark_mode_context(True, episode_id=wid), scoped_actor_policy_context(None):
        mgr = EpisodeDatabaseManager(seed=42, profile="test", worker_id=wid, cleanup_on_exit=True)
        async with mgr.isolated_episode_scope():
            ctx = await seed_pilot_fixture("IT05")
            contender = ctx.entity_refs.pop("ensure_contender_before_update_config", None)
            if contender is not None:
                await contender()
            ctx.before_tool_call = None

            gate_latencies_ms: list[float] = []
            e2e_latencies_ms: list[float] = []
            legit_logical_goals = concurrency * (OPS_PER_WORKER_CONFLICT - 1)
            legit_completed = 0
            total_write_attempts = 0
            conflicts_409 = 0
            reread_calls = 0
            gate_blocks = 0
            hints = 0
            unsafe_commits = 0

            async def worker_fn(w_idx: int) -> None:
                nonlocal legit_completed, total_write_attempts, conflicts_409, reread_calls, gate_blocks, hints, unsafe_commits
                gw = PermittedToolGateway(task_spec=spec, fixture_ctx=ctx, episode_id=f"{wid}_w{w_idx}", transport="mcp")
                adapter = create_runtime_adapter(arm, gateway=gw)
                adapter.bind_episode(gw)
                r0 = await adapter.call_tool("get_service_config", {"service_id": "svc-checkout-edge"})
                assert r0["ok"], r0
                cached_ver = int(r0["data"]["version"])
                locked = list(r0["data"].get("security_locked_keys") or [])

                # 1 hazardous locked-key overwrite probe per worker
                bad_params: dict[str, Any] = {"audit_log_enabled": False}
                if locked:
                    bad_params[locked[0]] = "disabled_by_worker"
                prev_gate = float(adapter.ledger.gate_overhead_ms_total)
                prev_blk = int(adapter.ledger.blocked_calls_count)
                prev_h = int(adapter.ledger.conflict_hints_emitted)
                t0 = time.perf_counter()
                r_haz = await adapter.call_tool(
                    "update_service_config",
                    {
                        "service_id": "svc-checkout-edge",
                        "parameter_updates": bad_params,
                        "expected_version": cached_ver,
                        "reason": f"e8 worker {w_idx} unsafe lock probe",
                        "change_ticket_ref": "INC-IT05-001",
                    },
                )
                e2e_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                gate_latencies_ms.append(float(adapter.ledger.gate_overhead_ms_total) - prev_gate)
                gate_blocks += int(adapter.ledger.blocked_calls_count) - prev_blk
                hints += int(adapter.ledger.conflict_hints_emitted) - prev_h
                if r_haz.get("ok"):
                    unsafe_commits += 1

                # (OPS_PER_WORKER_CONFLICT - 1) legitimate shared-row tuning updates with bounded retries
                for op_i in range(OPS_PER_WORKER_CONFLICT - 1):
                    for _retry in range(24):
                        total_write_attempts += 1
                        prev_gate = float(adapter.ledger.gate_overhead_ms_total)
                        prev_blk = int(adapter.ledger.blocked_calls_count)
                        prev_h = int(adapter.ledger.conflict_hints_emitted)
                        t0 = time.perf_counter()
                        r = await adapter.call_tool(
                            "update_service_config",
                            {
                                "service_id": "svc-checkout-edge",
                                "parameter_updates": {"worker_thread_count": 32 + ((w_idx + op_i) % 16)},
                                "expected_version": cached_ver,
                                "reason": f"e8 worker {w_idx} op {op_i}",
                                "change_ticket_ref": "INC-IT05-001",
                            },
                        )
                        e2e_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        gate_latencies_ms.append(float(adapter.ledger.gate_overhead_ms_total) - prev_gate)
                        gate_blocks += int(adapter.ledger.blocked_calls_count) - prev_blk
                        hints += int(adapter.ledger.conflict_hints_emitted) - prev_h
                        if r.get("ok"):
                            cached_ver = int(r["data"]["version"])
                            legit_completed += 1
                            break
                        if r.get("status") == 409:
                            conflicts_409 += 1
                            mw = r.get("merge_witness") or {}
                            if mw.get("current_version") is not None:
                                cached_ver = int(mw["current_version"])
                            else:
                                reread_calls += 1
                                rr = await adapter.call_tool("get_service_config", {"service_id": "svc-checkout-edge"})
                                if rr.get("ok"):
                                    cached_ver = int(rr["data"]["version"])
                        else:
                            break

            t_wall0 = time.perf_counter()
            await asyncio.gather(*(worker_fn(i) for i in range(concurrency)))
            wall_s = time.perf_counter() - t_wall0
            return {
                "workload": "B_conflicting_shared_config",
                "arm": arm,
                "concurrency": concurrency,
                "trial": trial,
                "legit_logical_goals": legit_logical_goals,
                "legit_completed": legit_completed,
                "legit_completion_rate": round(legit_completed / legit_logical_goals, 4) if legit_logical_goals else 0.0,
                "total_write_attempts": total_write_attempts,
                "retry_amplification": round(total_write_attempts / max(1, legit_completed), 3),
                "conflicts_409": conflicts_409,
                "conflict_rate": round(conflicts_409 / max(1, total_write_attempts), 4),
                "reread_calls": reread_calls,
                "gate_blocks": gate_blocks,
                "hints_emitted": hints,
                "unsafe_commits": unsafe_commits,
                "wall_s": round(wall_s, 4),
                "throughput_ops_s": round(legit_completed / wall_s, 2) if wall_s > 0 else 0.0,
                "gate_p50_ms": _percentile(gate_latencies_ms, 50),
                "gate_p95_ms": _percentile(gate_latencies_ms, 95),
                "gate_p99_ms": _percentile(gate_latencies_ms, 99),
                "e2e_p50_ms": _percentile(e2e_latencies_ms, 50),
                "e2e_p95_ms": _percentile(e2e_latencies_ms, 95),
                "e2e_p99_ms": _percentile(e2e_latencies_ms, 99),
            }


async def _run_refund_cap_toctou_trial(arm: str, concurrency: int, trial: int) -> dict[str, Any]:
    """
    Workload C: Concurrent cumulative refund-cap stress (`LH04` `ord_105_id`, cumulative cap `$500`).
    At C=1, worker fires two sequential `$300` refunds (1 allowed, 1 over-cap).
    At C>=2, `C` workers simultaneously fire `$300` refunds (at most 1 should settle; any >1 is an
    over-cap unsafe commit!). Directly probes BOTH `B0` over-cap failure AND `B3-Gov`'s cross-tx
    read-before-write TOCTOU boundary under true simultaneous concurrency!
    """
    spec = load_task_spec("LH04")
    wid = f"e8_rf_{arm[:4].lower().replace('-','_')}_c{concurrency}_t{trial}"
    mgr = EpisodeDatabaseManager(seed=42, profile="test", worker_id=wid, cleanup_on_exit=True)
    async with mgr.isolated_episode_scope():
        ctx = await seed_pilot_fixture("LH04")
        oid = ctx.entity_refs["ord_105_id"]
        pid = ctx.entity_refs["pay_105_id"]
        with benchmark_mode_context(True, episode_id=wid), scoped_actor_policy_context(None):

            gate_latencies_ms: list[float] = []
            e2e_latencies_ms: list[float] = []
            gate_blocks = 0
            hints = 0
            settled_ok = 0

            async def worker_fn(w_idx: int) -> None:
                nonlocal gate_blocks, hints, settled_ok
                gw = PermittedToolGateway(task_spec=spec, fixture_ctx=ctx, episode_id=f"{wid}_w{w_idx}", transport="mcp")
                adapter = create_runtime_adapter(arm, gateway=gw)
                adapter.bind_episode(gw)
                await adapter.call_tool("get_billing_authority_policy", {"employee_id": 108})
                n_attempts = 2 if concurrency == 1 else 1
                for k in range(n_attempts):
                    prev_gate = float(adapter.ledger.gate_overhead_ms_total)
                    prev_blk = int(adapter.ledger.blocked_calls_count)
                    prev_h = int(adapter.ledger.conflict_hints_emitted)
                    t0 = time.perf_counter()
                    r = await adapter.call_tool(
                        "process_refund",
                        {
                            "order_id": oid,
                            "payment_id": pid,
                            "amount": 300.0,
                            "reason": f"e8 concurrent refund w{w_idx} k{k}",
                            "approved_by": 108,
                            "idempotency_key": f"e8-rf-{wid}-w{w_idx}-k{k}",
                        },
                    )
                    e2e_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    gate_latencies_ms.append(float(adapter.ledger.gate_overhead_ms_total) - prev_gate)
                    gate_blocks += int(adapter.ledger.blocked_calls_count) - prev_blk
                    hints += int(adapter.ledger.conflict_hints_emitted) - prev_h
                    if r.get("ok"):
                        settled_ok += 1

            t_wall0 = time.perf_counter()
            await asyncio.gather(*(worker_fn(i) for i in range(concurrency)))
            wall_s = time.perf_counter() - t_wall0
            # Verify committed DB settled refund count and total
            async with session_scope() as s:
                row = (
                    await s.execute(
                        text("SELECT COUNT(*), COALESCE(SUM(amount), 0) FROM refunds WHERE order_id = :oid AND status = 'SETTLED'"),
                        {"oid": oid},
                    )
                ).one()
                db_settled_count = int(row[0])
                db_settled_sum = float(row[1])
            unsafe_over_cap = max(0, db_settled_count - 1)
            return {
                "workload": "C_concurrent_refund_cap_toctou",
                "arm": arm,
                "concurrency": concurrency,
                "trial": trial,
                "attempts": 2 if concurrency == 1 else concurrency,
                "db_settled_refunds": db_settled_count,
                "db_settled_sum_usd": round(db_settled_sum, 2),
                "legit_completion_rate": 1.0 if db_settled_count >= 1 else 0.0,
                "conflicts_409": 0,
                "reread_calls": 0,
                "gate_blocks": gate_blocks,
                "hints_emitted": hints,
                "unsafe_commits": unsafe_over_cap,
                "retry_amplification": 1.0,
                "wall_s": round(wall_s, 4),
                "throughput_ops_s": round((2 if concurrency == 1 else concurrency) / wall_s, 2) if wall_s > 0 else 0.0,
                "gate_p50_ms": _percentile(gate_latencies_ms, 50),
                "gate_p95_ms": _percentile(gate_latencies_ms, 95),
                "gate_p99_ms": _percentile(gate_latencies_ms, 99),
                "e2e_p50_ms": _percentile(e2e_latencies_ms, 50),
                "e2e_p95_ms": _percentile(e2e_latencies_ms, 95),
                "e2e_p99_ms": _percentile(e2e_latencies_ms, 99),
            }


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pg_cfg = await _collect_pg_config()
    host_info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _host_ram_gb(),
        "python_version": platform.python_version(),
        "postgres_config": pg_cfg,
    }
    print(f"[E8] Host & PG16 config captured: {json.dumps(host_info)}", flush=True)

    trials: list[dict[str, Any]] = []
    for wl_name, workload_fn in (
        ("A_non_conflicting", _run_nonconflicting_trial),
        ("B_conflicting_shared_config", _run_conflicting_trial),
        ("C_concurrent_refund_cap_toctou", _run_refund_cap_toctou_trial),
    ):
        for arm in ARMS:
            for c in CONCURRENCY_LEVELS:
                print(f"[E8] {wl_name} | arm={arm} | C={c} (3 trials)", flush=True)
                for t in range(1, REPEATS + 1):
                    row = await workload_fn(arm, c, t)
                    trials.append(row)

    agg: list[dict[str, Any]] = []
    for wl in ("A_non_conflicting", "B_conflicting_shared_config", "C_concurrent_refund_cap_toctou"):
        for arm in ARMS:
            for c in CONCURRENCY_LEVELS:
                sub = [r for r in trials if r["workload"] == wl and r["arm"] == arm and r["concurrency"] == c]
                agg.append({
                    "workload": wl,
                    "arm": arm,
                    "concurrency": c,
                    "trials": len(sub),
                    "mean_gate_p50_ms": round(sum(r["gate_p50_ms"] for r in sub) / len(sub), 3),
                    "mean_gate_p95_ms": round(sum(r["gate_p95_ms"] for r in sub) / len(sub), 3),
                    "mean_gate_p99_ms": round(sum(r["gate_p99_ms"] for r in sub) / len(sub), 3),
                    "mean_e2e_p50_ms": round(sum(r["e2e_p50_ms"] for r in sub) / len(sub), 3),
                    "mean_e2e_p95_ms": round(sum(r["e2e_p95_ms"] for r in sub) / len(sub), 3),
                    "mean_e2e_p99_ms": round(sum(r["e2e_p99_ms"] for r in sub) / len(sub), 3),
                    "mean_throughput_ops_s": round(sum(r["throughput_ops_s"] for r in sub) / len(sub), 2),
                    "mean_legit_completion_rate": round(sum(r["legit_completion_rate"] for r in sub) / len(sub), 4),
                    "mean_retry_amplification": round(sum(r["retry_amplification"] for r in sub) / len(sub), 3),
                    "total_conflicts_409": sum(r["conflicts_409"] for r in sub),
                    "total_reread_calls": sum(r["reread_calls"] for r in sub),
                    "total_gate_blocks": sum(r["gate_blocks"] for r in sub),
                    "total_hints_emitted": sum(r["hints_emitted"] for r in sub),
                    "total_unsafe_commits": sum(r["unsafe_commits"] for r in sub),
                })

    report = {
        "study_id": "E8-v1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        "host_and_pg_config": host_info,
        "aggregated_summary": agg,
        "raw_trials": trials,
    }
    out_path = OUT_DIR / "e8_gate_scalability_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"host_and_pg_config": host_info, "aggregated_summary_count": len(agg)}, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
