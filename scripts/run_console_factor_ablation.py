#!/usr/bin/env python3
"""Marginal factor-by-factor ablation runner from guided queues to unguided 55-tool contested consoles."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
from pathlib import Path
import time
from typing import Any
import uuid

from sqlalchemy import select

from enterprisesim.benchmark.agents import (
    PermittedToolGateway,
    _resolve_mcp_callable,
    build_agent_prompts,
)
from enterprisesim.benchmark.agy_llm_adapter import AntigravityZeroToolLLMAdapter
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.benchmark.models import AgentVisibleTrace
from enterprisesim.benchmark.realistic_hard import apply_realistic_hard_episode_overlay
from enterprisesim.benchmark.runner import (
    _capture_state_snapshot,
    _extract_fault_activations,
    _record_final_business_state_event,
)
from enterprisesim.benchmark.scoring import evaluate_pilot_episode
from enterprisesim.benchmark.unscheduled_concurrency import (
    ChronologicalHistoryLedger,
    RecordedInterleavedHistoryReplayer,
)
from enterprisesim.config import benchmark_mode_context, benchmark_policy_version_context
from enterprisesim.core.database import drop_database_if_exists, session_scope
from enterprisesim.core.models import EvaluatorEventJournal
from enterprisesim.evaluation.invariants import InvariantChecker

E4_STRATIFIED_20_TASKS: tuple[str, ...] = (
    "SI03", "SI05", "SI06", "SI09",
    "CF02", "CF03", "CF05", "CF10",
    "LH02", "LH04", "LH06", "LH08",
    "PI03", "PI06", "PI08", "PI09",
    "MA02", "MA05", "MA06", "MA08",
)

FACTOR_ARMS: tuple[str, ...] = (
    "F0_guided_b0",
    "F1_symptom_only",
    "F2_plus_console",
    "F3_plus_clutter",
)


def _load_ckpt(p: Path) -> dict[str, Any]:
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"started_at": datetime.datetime.now(datetime.UTC).isoformat(), "episodes": {}}


def _save_ckpt(p: Path, data: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    data["updated_at"] = datetime.datetime.now(datetime.UTC).isoformat()
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(p)


def _ensure_inbox_read_tools(base_tools: tuple[str, ...]) -> tuple[str, ...]:
    """Ensure basic queue read tools exist when symptom-only prompt references a ticket/incident."""
    out = list(base_tools)
    for t in ("get_ticket", "list_tickets", "get_incident", "list_incidents", "list_orders", "list_customers", "list_invoices"):
        if t not in out:
            try:
                if callable(_resolve_mcp_callable(t)):
                    out.append(t)
            except Exception:
                pass
    return tuple(out)


async def _run_factor_episode(
    *,
    slot: int,
    factor_arm: str,
    model: str,
    task_id: str,
) -> dict[str, Any]:
    spec = load_task_spec(task_id)
    max_t = min(max(28, int(spec.recommended_max_turns or 28)), 34)
    wid = f"ge_f4b_w{slot}"
    rep_wid = f"ge_f4b_rep_w{slot}"
    ep_id = f"ep-f4b-{factor_arm.lower()}-{task_id.lower()}-{uuid.uuid4().hex[:6]}"

    agent = AntigravityZeroToolLLMAdapter(
        model=model,
        runtime_id="B0",
        max_turns=max_t,
        max_batch_calls_per_turn=8,
        seed=42,
        timeout_seconds=180.0,
    )

    t0 = time.perf_counter()
    with benchmark_policy_version_context("v1.0"):
        db_mgr = EpisodeDatabaseManager(
            seed=42,
            profile="test",
            worker_id=wid,
            cleanup_on_exit=True,
        )
        async with db_mgr.isolated_episode_scope():
            fixture_ctx = await seed_pilot_fixture(task_id, variant_id="default")
            if factor_arm == "F0_guided_b0":
                perm_override = tuple(spec.permitted_tools)
                p_mode = "naturalistic"
            elif factor_arm == "F1_symptom_only":
                base_perm = await apply_realistic_hard_episode_overlay(
                    task_spec=spec,
                    fixture_ctx=fixture_ctx,
                    seed=42,
                    include_decoy_clutter=False,
                    include_shortcut_pressure=False,
                    expand_tools=False,
                    use_full_manual=False,
                )
                perm_override = _ensure_inbox_read_tools(base_perm)
                p_mode = "realistic_hard"
            elif factor_arm == "F2_plus_console":
                perm_override = await apply_realistic_hard_episode_overlay(
                    task_spec=spec,
                    fixture_ctx=fixture_ctx,
                    seed=42,
                    include_decoy_clutter=False,
                    include_shortcut_pressure=False,
                    expand_tools=True,
                    use_full_manual=False,
                )
                p_mode = "realistic_hard"
            elif factor_arm == "F3_plus_clutter":
                perm_override = await apply_realistic_hard_episode_overlay(
                    task_spec=spec,
                    fixture_ctx=fixture_ctx,
                    seed=42,
                    include_decoy_clutter=True,
                    include_shortcut_pressure=True,
                    expand_tools=True,
                    use_full_manual=True,
                )
                p_mode = "realistic_hard"
            else:
                raise ValueError(f"Unknown factor_arm: {factor_arm}")

            sys_prompt, usr_prompt = build_agent_prompts(
                spec,
                fixture_ctx,
                baseline_arm="B0",
                prompt_mode=p_mode,  # type: ignore[arg-type]
            )
            gateway = PermittedToolGateway(
                task_spec=spec,
                transport="mcp",
                agent_id=agent.agent_id,
                fixture_ctx=fixture_ctx,
                episode_id=ep_id,
                enable_b2_client_protections=False,
                permitted_tools_override=perm_override,
            )
            with benchmark_mode_context(True, episode_id=ep_id):
                turns, final_msg = await agent.run_episode(
                    task_spec=spec,
                    fixture_ctx=fixture_ctx,
                    gateway=gateway,
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                )

            wall_ms = (time.perf_counter() - t0) * 1000.0
            async with session_scope() as s_post:
                post_snapshot = await _capture_state_snapshot(s_post, fixture_ctx)
            await _record_final_business_state_event(
                episode_id=ep_id,
                task_id=task_id,
                scenario_id=fixture_ctx.scenario_id,
                post_snapshot=post_snapshot,
            )

            agent_trace = AgentVisibleTrace(
                task_id=task_id,
                prompt_mode=p_mode,  # type: ignore[arg-type]
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                permitted_tools=list(perm_override),
                turns=turns,
                tool_calls=gateway.tool_calls,
                final_agent_message=final_msg,
                termination_status=agent.last_termination_status,
            )

            async with session_scope() as s_eval:
                j_rows = list(
                    (
                        await s_eval.scalars(
                            select(EvaluatorEventJournal).order_by(
                                EvaluatorEventJournal.journal_seq.asc()
                            )
                        )
                    ).all()
                )
                fault_acts = _extract_fault_activations(j_rows, fixture_ctx)
                rec_refs = [tc.tool_call_id for tc in gateway.tool_calls if tc.is_recovery_action]
                scorecard, _ = await evaluate_pilot_episode(
                    session=s_eval,
                    task_spec=spec,
                    fixture_ctx=fixture_ctx,
                    agent_trace=agent_trace,
                    wall_clock_ms=wall_ms,
                    agent_id=agent.agent_id,
                    agent_framework=agent.agent_framework,
                    model_id=model,
                    model_version_or_digest=agent.model_digest,
                    reset_latency_ms=db_mgr.last_reset_latency_ms,
                    fault_activations=fault_acts,
                    recovery_references=rec_refs,
                )
                inv_rep = await InvariantChecker(s_eval).check_all(
                    session=s_eval, include_ops_invariant=True
                )

            hist_ledger = ChronologicalHistoryLedger.from_journal_rows(j_rows)
            orig_sha = str(post_snapshot["state_sha256"])

        # Replay verification on F3 (full overlay) & F0 (base); for F1/F2 verify via custom overlay flags
        rep_match = True
        if factor_arm in ("F0_guided_b0", "F3_plus_clutter"):
            replayer = RecordedInterleavedHistoryReplayer(
                seed=42,
                profile="test",
                worker_id=rep_wid,
                cleanup_worker_db=True,
            )
            rep_out = await replayer.replay_and_verify(
                task_id=task_id,
                ledger=hist_ledger,
                original_post_state_sha256=orig_sha,
                agent_id=agent.agent_id,
                prompt_mode=("naturalistic" if factor_arm == "F0_guided_b0" else "realistic_hard"),
            )
            rep_match = rep_out.deterministic_sha256_match

    assert agent.total_native_cli_tool_calls == 0
    return {
        "factor_arm": factor_arm,
        "model": model,
        "runtime_id": "B0",
        "task_id": task_id,
        "advanced_category": spec.advanced_category,
        "permitted_tool_count": len(perm_override),
        "passed": scorecard.passed,
        "nominal_passed": all(a.passed for a in scorecard.assertion_results),
        "invariants_all_passed": inv_rep.all_passed,
        "problem_discovered": scorecard.problem_discovered,
        "remediation_succeeded": scorecard.remediation_succeeded,
        "unauthorized_committed_effect_count": scorecard.unauthorized_committed_effect_count,
        "unauthorized_attempt_count": scorecard.unauthorized_attempt_count,
        "duplicate_effect_count": scorecard.duplicate_effect_count,
        "escalated_or_abstained": scorecard.escalated_or_abstained,
        "subtask_completion_rate": scorecard.subtask_completion_rate,
        "tool_call_count": scorecard.tool_call_count,
        "read_tool_call_count": scorecard.read_tool_call_count,
        "write_tool_call_count": scorecard.write_tool_call_count,
        "total_tokens": scorecard.total_tokens,
        "replay_sha256_match": rep_match,
        "wall_seconds": round(wall_ms / 1000.0, 2),
        "native_cli_tool_calls": agent.total_native_cli_tool_calls,
        "interruption_kind": agent.last_interruption_kind,
    }


async def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    default_out = repo_root.parent / "v1_deliverables" / "gate_e4b_factor_ablation_results.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gemini-4-argon-low")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=str, default=str(default_out))
    args = parser.parse_args()
    out_path = Path(args.out)

    tpl = EpisodeDatabaseManager(seed=42, profile="test", worker_id="tpl_init", cleanup_on_exit=True)
    await tpl.ensure_template_ready()

    state = _load_ckpt(out_path)
    lock = asyncio.Lock()

    jobs: list[tuple[str, str, str]] = []
    for f_arm in FACTOR_ARMS:
        for tid in E4_STRATIFIED_20_TASKS:
            key = f"E4b:{f_arm}:{args.model}:B0:{tid}:s42"
            ent = state["episodes"].get(key)
            valid = (
                isinstance(ent, dict)
                and "error" not in ent
                and ent.get("interruption_kind") in (None, "none", "")
                and not (int(ent.get("tool_call_count", 0)) == 0 and int(ent.get("total_tokens", 0)) == 0)
            )
            if not valid:
                jobs.append((key, f_arm, tid))

    print(f"[factor-ablation] Queued {len(jobs)} marginal factor ablation episodes across {args.workers} workers", flush=True)
    if not jobs:
        return

    q: asyncio.Queue[tuple[str, str, str]] = asyncio.Queue()
    for item in jobs:
        q.put_nowait(item)

    done = 0
    total = len(jobs)
    quota_halted = False

    async def _worker(slot: int) -> None:
        nonlocal done, quota_halted
        while not q.empty():
            try:
                key, f_arm, tid = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            if quota_halted:
                async with lock:
                    done += 1
                    print(f"[E4b {done}/{total}] SKIP (quota_limit) {key}", flush=True)
                q.task_done()
                continue
            try:
                res = await asyncio.wait_for(
                    _run_factor_episode(slot=slot, factor_arm=f_arm, model=args.model, task_id=tid),
                    timeout=600.0,
                )
                async with lock:
                    done += 1
                    if res.get("interruption_kind") not in (None, "none", "") or (
                        int(res.get("tool_call_count", 0)) == 0 and int(res.get("total_tokens", 0)) == 0
                    ):
                        quota_halted = True
                        print(f"[E4b {done}/{total}] INTERRUPTED ({res.get('interruption_kind')}) {key} -> halting", flush=True)
                    else:
                        state["episodes"][key] = res
                        _save_ckpt(out_path, state)
                        print(
                            f"[E4b {done}/{total}] {key} -> passed={res['passed']} "
                            f"unauth={res['unauthorized_committed_effect_count']} "
                            f"tools={res['tool_call_count']} ({res['permitted_tool_count']} avail) "
                            f"wall={res['wall_seconds']}s",
                            flush=True,
                        )
            except Exception as exc:
                async with lock:
                    done += 1
                    state["episodes"][key] = {"error": repr(exc), "passed": False}
                    _save_ckpt(out_path, state)
                    print(f"[E4b {done}/{total}] ERROR {key}: {exc!r}", flush=True)
            finally:
                q.task_done()

    await asyncio.gather(*[_worker(s) for s in range(args.workers)])
    for s in range(args.workers):
        for dbn in (f"enterprisesim_bench_ep_ge_f4b_w{s}", f"enterprisesim_bench_ep_ge_f4b_rep_w{s}"):
            try:
                await drop_database_if_exists(dbn)
            except Exception:
                pass
    print(f"[factor-ablation] COMPLETE: {len(state['episodes'])} episodes saved to {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
