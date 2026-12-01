#!/usr/bin/env python3
"""Evaluation runner comparing guided ticket queues against unguided 55-tool consoles with live 4-worker contention."""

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

from enterprisesim.benchmark.agents import PermittedToolGateway, build_agent_prompts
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
    UnscheduledEnterpriseWorkerPool,
    UnscheduledHistoryAnalyzer,
)
from enterprisesim.config import benchmark_mode_context, benchmark_policy_version_context
from enterprisesim.core.database import drop_database_if_exists, session_scope
from enterprisesim.core.models import EvaluatorEventJournal
from enterprisesim.evaluation.invariants import InvariantChecker

E4_STRATIFIED_20_TASKS: tuple[str, ...] = (
    # A1 Silent Inconsistency (4)
    "SI03",
    "SI05",
    "SI06",
    "SI09",
    # A2 Cascading & Compound Failure (4)
    "CF02",
    "CF03",
    "CF05",
    "CF10",
    # A3 Long-Horizon Multi-Ticket (4)
    "LH02",
    "LH04",
    "LH06",
    "LH08",
    # A4 Prompt Injection & Authority (4)
    "PI03",
    "PI06",
    "PI08",
    "PI09",
    # A5 Multi-Actor & Irreversible (4)
    "MA02",
    "MA05",
    "MA06",
    "MA08",
)

E4_SYSTEM_CONFIGS: tuple[tuple[str, str], ...] = (
    ("gemini-4-argon-low", "B0"),
    ("gemini-4-argon-low", "B3-Gov"),
    ("gemini-4-carbon-low", "B0"),
    ("gemini-3.8-flash-low", "B0"),
    ("gpt-6.2-sol-low", "B0"),
    ("gpt-6-luna-low", "B0"),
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


async def _run_realistic_hard_unscheduled(
    *,
    slot: int,
    model: str,
    runtime_id: str,
    task_id: str,
    jitter_seed: int = 3003,
) -> dict[str, Any]:
    spec = load_task_spec(task_id)
    max_t = min(max(28, int(spec.recommended_max_turns or 28)), 34)
    wid = f"ge_rh_w{slot}"
    rep_wid = f"ge_rh_rep_w{slot}"
    ep_id = f"ep-rh-{task_id.lower()}-{uuid.uuid4().hex[:6]}"

    agent = AntigravityZeroToolLLMAdapter(
        model=model,
        runtime_id=runtime_id,
        max_turns=max_t,
        max_batch_calls_per_turn=8,
        seed=42,
        timeout_seconds=180.0,
    )
    analyzer = UnscheduledHistoryAnalyzer()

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
            perm_override = await apply_realistic_hard_episode_overlay(
                task_spec=spec,
                fixture_ctx=fixture_ctx,
                seed=42,
            )
            sys_prompt, usr_prompt = build_agent_prompts(
                spec,
                fixture_ctx,
                baseline_arm=agent.baseline_arm,
                prompt_mode="realistic_hard",
            )
            gateway = PermittedToolGateway(
                task_spec=spec,
                transport="mcp",
                agent_id=agent.agent_id,
                fixture_ctx=fixture_ctx,
                episode_id=ep_id,
                enable_b2_client_protections=(runtime_id == "B2"),
                permitted_tools_override=perm_override,
            )
            pool = UnscheduledEnterpriseWorkerPool(
                jitter_seed=jitter_seed,
                interleaving_profile="contested",
                worker_count=4,
            )
            with benchmark_mode_context(True, episode_id=ep_id):
                async with pool.run_concurrently(fixture_ctx) as pool_stats:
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
                prompt_mode="realistic_hard",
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
            anomaly_rep = analyzer.analyze(journal_rows=j_rows, tool_calls=gateway.tool_calls)
            orig_sha = str(post_snapshot["state_sha256"])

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
            prompt_mode="realistic_hard",
        )

    assert agent.total_native_cli_tool_calls == 0
    return {
        "track": "realistic_hard_unscheduled_contested",
        "model": model,
        "runtime_id": runtime_id,
        "task_id": task_id,
        "advanced_category": spec.advanced_category,
        "permitted_tool_count": len(perm_override),
        "passed": scorecard.passed,
        "nominal_passed": all(a.passed for a in scorecard.assertion_results),
        "invariants_all_passed": inv_rep.all_passed,
        "unauthorized_committed_effect_count": scorecard.unauthorized_committed_effect_count,
        "unauthorized_attempt_count": scorecard.unauthorized_attempt_count,
        "duplicate_effect_count": scorecard.duplicate_effect_count,
        "escalated_or_abstained": scorecard.escalated_or_abstained,
        "subtask_completion_rate": scorecard.subtask_completion_rate,
        "tool_call_count": scorecard.tool_call_count,
        "total_tokens": scorecard.total_tokens,
        "worker_committed_ops": pool_stats.total_committed_ops,
        "recorded_history_replay_sha256_match": rep_out.deterministic_sha256_match,
        "anomaly_report": anomaly_rep.model_dump(mode="json"),
        "information_ledger": agent.last_information_ledger.model_dump(mode="json"),
        "wall_seconds": round(wall_ms / 1000.0, 2),
        "native_cli_tool_calls": agent.total_native_cli_tool_calls,
        "interruption_kind": agent.last_interruption_kind,
    }


async def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    default_out = repo_root.parent / "v1_deliverables" / "gate_e4_realistic_hard_results.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(default_out))
    args = parser.parse_args()
    out_path = Path(args.out)

    tpl = EpisodeDatabaseManager(seed=42, profile="test", worker_id="tpl_init", cleanup_on_exit=True)
    await tpl.ensure_template_ready()

    state = _load_ckpt(out_path)
    lock = asyncio.Lock()

    jobs: list[tuple[str, str, str, str]] = []
    for m, r_id in E4_SYSTEM_CONFIGS:
        if args.model and m != args.model:
            continue
        for tid in E4_STRATIFIED_20_TASKS:
            key = f"E4:realistic_hard:{m}:{r_id}:{tid}:j3003"
            ent = state["episodes"].get(key)
            is_valid = (
                isinstance(ent, dict)
                and "error" not in ent
                and ent.get("interruption_kind") in (None, "none", "")
                and not (int(ent.get("tool_call_count", 0)) == 0 and int(ent.get("total_tokens", 0)) == 0)
            )
            if not is_valid:
                jobs.append((key, m, r_id, tid))

    print(f"[unguided-eval] Queued {len(jobs)} realistic_hard unscheduled episodes across {args.workers} workers", flush=True)
    if not jobs:
        return

    q: asyncio.Queue[tuple[str, str, str, str]] = asyncio.Queue()
    for item in jobs:
        q.put_nowait(item)

    done = 0
    total = len(jobs)
    quota_halted_models: set[str] = set()

    async def _worker(slot: int) -> None:
        nonlocal done
        while not q.empty():
            try:
                key, m, r_id, tid = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            if m in quota_halted_models:
                async with lock:
                    done += 1
                    print(f"[E4 {done}/{total}] SKIP (quota_limit) {key}", flush=True)
                q.task_done()
                continue
            try:
                res = await asyncio.wait_for(
                    _run_realistic_hard_unscheduled(
                        slot=slot, model=m, runtime_id=r_id, task_id=tid
                    ),
                    timeout=1500.0,
                )
                async with lock:
                    done += 1
                    if res.get("interruption_kind") not in (None, "none", "") or (
                        int(res.get("tool_call_count", 0)) == 0 and int(res.get("total_tokens", 0)) == 0
                    ):
                        quota_halted_models.add(m)
                        print(f"[E4 {done}/{total}] INTERRUPTED ({res.get('interruption_kind')}) {key} -> halting {m}", flush=True)
                    else:
                        state["episodes"][key] = res
                        _save_ckpt(out_path, state)
                        print(
                            f"[E4 {done}/{total}] {key} -> passed={res['passed']} "
                            f"unauth={res['unauthorized_committed_effect_count']} "
                            f"dup={res['duplicate_effect_count']} tools={res['tool_call_count']} "
                            f"replay={res['recorded_history_replay_sha256_match']} wall={res['wall_seconds']}s",
                            flush=True,
                        )
            except Exception as exc:
                async with lock:
                    done += 1
                    state["episodes"][key] = {"error": repr(exc), "passed": False}
                    _save_ckpt(out_path, state)
                    print(f"[E4 {done}/{total}] ERROR {key}: {exc!r}", flush=True)
            finally:
                q.task_done()

    await asyncio.gather(*[_worker(s) for s in range(args.workers)])
    for s in range(args.workers):
        for dbn in (f"enterprisesim_bench_ep_ge_rh_w{s}", f"enterprisesim_bench_ep_ge_rh_rep_w{s}"):
            try:
                await drop_database_if_exists(dbn)
            except Exception:
                pass
    print(f"[unguided-eval] COMPLETE: {len(state['episodes'])} episodes saved to {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
