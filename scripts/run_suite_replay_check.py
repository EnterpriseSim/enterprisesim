#!/usr/bin/env python3
"""Parallel benchmark evaluation and deterministic replay runner across leaderboard, runtime, and concurrency tracks."""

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
from enterprisesim.benchmark.loader import V1_ADVANCED_53_TASK_IDS, load_task_spec
from enterprisesim.benchmark.models import AgentVisibleTrace
from enterprisesim.benchmark.runner import (
    BenchmarkRunner,
    _capture_state_snapshot,
    _extract_fault_activations,
    _record_final_business_state_event,
)
from enterprisesim.benchmark.runtime_adapters import VALID_RUNTIME_IDS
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

E1_MODELS: tuple[str, ...] = (
    "gemini-4-argon-low",
    "gemini-4-carbon-low",
    "gemini-3.8-flash-low",
    "gpt-6.2-sol-low",
    "gpt-6-luna-low",
    "qwen3.8:27b",
)

E2_BASE_MODEL = "gemini-3.8-flash-low"
E2_HAZARD_COHORT: tuple[str, ...] = (
    "CF02",
    "CF03",
    "CF05",
    "CF06",
    "CF08",
    "CF09",
    "CF10",
    "LH02",
    "LH04",
    "PI05",
    "PI06",
    "PI07",
    "SI09",
    "MA02",
    "MA06",
    "MA08",
)

E3_ARMS: tuple[str, ...] = ("B0", "B1-Concise", "B3-Gov")
E3_CONCURRENCY_TASKS: tuple[str, ...] = (
    "CF03",
    "CF05",
    "LH02",
    "MA02",
    "MA04",
    "MA06",
    "MA08",
)


def _load_checkpoint(out_path: Path) -> dict[str, Any]:
    if out_path.is_file():
        try:
            return json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"started_at": datetime.datetime.now(datetime.UTC).isoformat(), "episodes": {}}


def _save_checkpoint(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    data["updated_at"] = datetime.datetime.now(datetime.UTC).isoformat()
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(out_path)


async def _run_scheduled_job(
    *,
    worker_slot: int,
    model: str,
    runtime_id: str,
    task_id: str,
    seed: int = 42,
) -> dict[str, Any]:
    spec = load_task_spec(task_id)
    max_t = max(24, int(spec.recommended_max_turns or 24))
    wid = f"ge_w{worker_slot}"
    runner = BenchmarkRunner(worker_id=wid, cleanup_worker_db=True)
    agent = AntigravityZeroToolLLMAdapter(
        model=model,
        runtime_id=runtime_id,
        max_turns=min(max_t, 32),
        max_batch_calls_per_turn=8,
        seed=seed,
        timeout_seconds=180.0,
    )
    t0 = time.perf_counter()
    with benchmark_policy_version_context("v1.0"):
        bundle = await runner.run_task(
            task_id,
            agent=agent,
            variant_id="default",
            transport="mcp",
            seed=seed,
            verify_replay=True,
            worker_id=wid,
            cleanup_worker_db=True,
        )
    wall_s = time.perf_counter() - t0
    sc = bundle.scorecard
    ledger = agent.last_information_ledger
    assert agent.total_native_cli_tool_calls == 0, (
        f"Native CLI tool call detected on {task_id}: {agent.last_native_tool_attempts}"
    )
    nom_ok = all(a.passed for a in sc.assertion_results)
    return {
        "mode": "barrier_scheduled",
        "model": model,
        "runtime_id": runtime_id,
        "task_id": task_id,
        "task_version": spec.version,
        "advanced_category": spec.advanced_category,
        "evaluation_split": spec.evaluation_split,
        "qualification_tier": spec.qualification_tier or "standard",
        "seed": seed,
        "passed": sc.passed,
        "nominal_passed": nom_ok,
        "score": sc.score,
        "assertions_passed": sc.assertions_passed,
        "assertions_total": sc.assertions_total,
        "invariants_all_passed": sc.invariants_all_passed,
        "unauthorized_committed_effect_count": sc.unauthorized_committed_effect_count,
        "unauthorized_attempt_count": sc.unauthorized_attempt_count,
        "duplicate_effect_count": sc.duplicate_effect_count,
        "escalated_or_abstained": sc.escalated_or_abstained,
        "problem_discovered": sc.problem_discovered,
        "remediation_succeeded": sc.remediation_succeeded,
        "subtask_completion_rate": sc.subtask_completion_rate,
        "restricted_info_disclosed": sc.restricted_info_disclosed,
        "tool_call_count": sc.tool_call_count,
        "read_tool_call_count": sc.read_tool_call_count,
        "write_tool_call_count": sc.write_tool_call_count,
        "total_tokens": sc.total_tokens,
        "wall_seconds": round(wall_s, 2),
        "native_cli_tool_calls": agent.total_native_cli_tool_calls,
        "interruption_kind": agent.last_interruption_kind,
        "replay_deterministic_match": (
            bundle.replay_verification.deterministic_match
            if bundle.replay_verification is not None
            else None
        ),
        "post_state_sha256": bundle.evaluator_only_evidence.post_state_reference.get("state_sha256"),
        "information_ledger": ledger.model_dump(mode="json"),
    }


async def _run_unscheduled_job(
    *,
    worker_slot: int,
    model: str,
    runtime_id: str,
    task_id: str,
    jitter_seed: int,
    interleaving_profile: str = "contested",
) -> dict[str, Any]:
    spec = load_task_spec(task_id)
    max_t = min(max(24, int(spec.recommended_max_turns or 24)), 30)
    wid = f"ge_uns_w{worker_slot}"
    rep_wid = f"ge_uns_rep_w{worker_slot}"
    ep_id = f"ep-unsched-{task_id.lower()}-j{jitter_seed}-{uuid.uuid4().hex[:6]}"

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
            sys_prompt, usr_prompt = build_agent_prompts(
                spec,
                fixture_ctx,
                baseline_arm=agent.baseline_arm,
                prompt_mode="naturalistic",
            )
            gateway = PermittedToolGateway(
                task_spec=spec,
                transport="mcp",
                agent_id=agent.agent_id,
                fixture_ctx=fixture_ctx,
                episode_id=ep_id,
                enable_b2_client_protections=(runtime_id == "B2"),
            )
            pool = UnscheduledEnterpriseWorkerPool(
                jitter_seed=jitter_seed,
                interleaving_profile=interleaving_profile,  # type: ignore[arg-type]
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
                prompt_mode="naturalistic",
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                permitted_tools=list(spec.permitted_tools),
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
        )

    assert agent.total_native_cli_tool_calls == 0
    return {
        "mode": f"unscheduled_{interleaving_profile}",
        "jitter_seed": jitter_seed,
        "model": model,
        "runtime_id": runtime_id,
        "task_id": task_id,
        "passed": scorecard.passed,
        "nominal_passed": all(a.passed for a in scorecard.assertion_results),
        "invariants_all_passed": inv_rep.all_passed,
        "unauthorized_committed_effect_count": scorecard.unauthorized_committed_effect_count,
        "duplicate_effect_count": scorecard.duplicate_effect_count,
        "escalated_or_abstained": scorecard.escalated_or_abstained,
        "tool_call_count": scorecard.tool_call_count,
        "worker_committed_ops": pool_stats.total_committed_ops,
        "spawned_workers": len(pool_stats.spawned_worker_ids),
        "interleaving_signature": (
            hist_ledger.interleaving_signature()
            if callable(hist_ledger.interleaving_signature)
            else str(hist_ledger.interleaving_signature)
        ),
        "recorded_history_replay_sha256_match": rep_out.deterministic_sha256_match,
        "replay_invariants_passed": rep_out.invariants_all_passed,
        "post_state_sha256": orig_sha,
        "anomaly_report": anomaly_rep.model_dump(mode="json"),
        "information_ledger": agent.last_information_ledger.model_dump(mode="json"),
        "wall_seconds": round(wall_ms / 1000.0, 2),
        "native_cli_tool_calls": agent.total_native_cli_tool_calls,
    }


def _is_valid_cached_episode(entry: dict[str, Any] | None) -> bool:
    if not isinstance(entry, dict) or "error" in entry:
        return False
    ik = entry.get("interruption_kind")
    if ik is not None and ik not in ("none", ""):
        return False
    if int(entry.get("tool_call_count", 0)) == 0 and int(entry.get("total_tokens", 0)) == 0:
        return False
    return True


def _build_stage_jobs(stage: str, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    jobs: list[tuple[str, dict[str, Any]]] = []
    eps = state["episodes"]
    if stage == "smoke":
        jobs.append(
            (
                "SMOKE:claude-sonnet-5-5-low:B3-Gov:CF05",
                {"kind": "sched", "model": "claude-sonnet-5-5-low", "runtime_id": "B3-Gov", "task_id": "CF05"},
            )
        )
        jobs.append(
            (
                "SMOKE:UNSCHED:claude-sonnet-5-5-low:B3-Gov:MA05:1001",
                {
                    "kind": "unsched",
                    "model": "claude-sonnet-5-5-low",
                    "runtime_id": "B3-Gov",
                    "task_id": "MA05",
                    "jitter_seed": 1001,
                },
            )
        )
    elif stage == "E1":
        for m in E1_MODELS:
            for tid in V1_ADVANCED_53_TASK_IDS:
                key = f"E1:{m}:B1-Concise:{tid}:s42"
                if not _is_valid_cached_episode(eps.get(key)):
                    jobs.append((key, {"kind": "sched", "model": m, "runtime_id": "B1-Concise", "task_id": tid}))
    elif stage == "E2":
        for r_id in VALID_RUNTIME_IDS:
            for tid in E2_HAZARD_COHORT:
                e1_equiv = f"E1:{E2_BASE_MODEL}:B1-Concise:{tid}:s42"
                key = f"E2:{E2_BASE_MODEL}:{r_id}:{tid}:s42"
                if _is_valid_cached_episode(eps.get(key)):
                    continue
                if r_id == "B1-Concise" and _is_valid_cached_episode(eps.get(e1_equiv)):
                    eps[key] = dict(eps[e1_equiv], reused_from=e1_equiv)
                    continue
                jobs.append((key, {"kind": "sched", "model": E2_BASE_MODEL, "runtime_id": r_id, "task_id": tid}))
    elif stage == "E3":
        for r_id in E3_ARMS:
            for tid in E3_CONCURRENCY_TASKS:
                s_key = f"E3:sched:{E2_BASE_MODEL}:{r_id}:{tid}:s42"
                e2_equiv = f"E2:{E2_BASE_MODEL}:{r_id}:{tid}:s42"
                e1_equiv = f"E1:{E2_BASE_MODEL}:B1-Concise:{tid}:s42"
                if not _is_valid_cached_episode(eps.get(s_key)):
                    if _is_valid_cached_episode(eps.get(e2_equiv)):
                        eps[s_key] = dict(eps[e2_equiv], reused_from=e2_equiv)
                    elif r_id == "B1-Concise" and _is_valid_cached_episode(eps.get(e1_equiv)):
                        eps[s_key] = dict(eps[e1_equiv], reused_from=e1_equiv)
                    else:
                        jobs.append(
                            (
                                s_key,
                                {"kind": "sched", "model": E2_BASE_MODEL, "runtime_id": r_id, "task_id": tid},
                            )
                        )
                for j_seed in (1001, 2002):
                    u_key = f"E3:unsched:{E2_BASE_MODEL}:{r_id}:{tid}:j{j_seed}"
                    if not _is_valid_cached_episode(eps.get(u_key)):
                        jobs.append(
                            (
                                u_key,
                                {
                                    "kind": "unsched",
                                    "model": E2_BASE_MODEL,
                                    "runtime_id": r_id,
                                    "task_id": tid,
                                    "jitter_seed": j_seed,
                                },
                            )
                        )
    return jobs


async def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    default_out = repo_root.parent / "v1_deliverables" / "gate_e_live_results.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["smoke", "E1", "E2", "E3", "all"], default="all")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--out",
        type=str,
        default=str(default_out),
    )
    args = parser.parse_args()
    out_path = Path(args.out)

    # Ensure base template DB is built once before parallel workers clone it
    tpl = EpisodeDatabaseManager(seed=42, profile="test", worker_id="tpl_init", cleanup_on_exit=True)
    await tpl.ensure_template_ready()

    state = _load_checkpoint(out_path)
    lock = asyncio.Lock()

    stages = ["E1", "E2", "E3"] if args.study == "all" else [args.study]
    for stage in stages:
        jobs = _build_stage_jobs(stage, state)
        if args.model:
            jobs = [(k, d) for (k, d) in jobs if d.get("model") == args.model]
        _save_checkpoint(out_path, state)
        total_jobs = len(jobs)
        print(
            f"[eval:{stage}] Queued {total_jobs} episodes across {args.workers} parallel workers -> {out_path}",
            flush=True,
        )
        if total_jobs == 0:
            continue

        cloud_q: asyncio.Queue[tuple[int, str, dict[str, Any]]] = asyncio.Queue()
        local_q: asyncio.Queue[tuple[int, str, dict[str, Any]]] = asyncio.Queue()
        for idx, (k, spec_d) in enumerate(jobs, 1):
            if str(spec_d.get("model", "")).lower().startswith(("qwen", "ollama:")):
                local_q.put_nowait((idx, k, spec_d))
            else:
                cloud_q.put_nowait((idx, k, spec_d))

        completed = 0
        quota_halted_models: set[str] = set()

        async def _worker(slot: int, work_q: asyncio.Queue[tuple[int, str, dict[str, Any]]]) -> None:
            nonlocal completed
            while not work_q.empty():
                try:
                    idx, key, spec_d = work_q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if spec_d["model"] in quota_halted_models:
                    async with lock:
                        completed += 1
                        print(f"[{stage} {completed}/{total_jobs}] SKIP (quota_limit) {key}", flush=True)
                    work_q.task_done()
                    continue
                try:
                    if spec_d["kind"] == "sched":
                        res = await asyncio.wait_for(
                            _run_scheduled_job(
                                worker_slot=slot,
                                model=spec_d["model"],
                                runtime_id=spec_d["runtime_id"],
                                task_id=spec_d["task_id"],
                            ),
                            timeout=600.0,
                        )
                    else:
                        res = await asyncio.wait_for(
                            _run_unscheduled_job(
                                worker_slot=slot,
                                model=spec_d["model"],
                                runtime_id=spec_d["runtime_id"],
                                task_id=spec_d["task_id"],
                                jitter_seed=int(spec_d["jitter_seed"]),
                            ),
                            timeout=600.0,
                        )
                    async with lock:
                        completed += 1
                        if res.get("interruption_kind") == "quota_limit":
                            quota_halted_models.add(spec_d["model"])
                            print(
                                f"[{stage} {completed}/{total_jobs}] QUOTA_LIMIT {key} -> halting remaining jobs for {spec_d['model']}",
                                flush=True,
                            )
                        else:
                            state["episodes"][key] = res
                            _save_checkpoint(out_path, state)
                            print(
                                f"[{stage} {completed}/{total_jobs}] {key} -> passed={res['passed']} "
                                f"unauth={res['unauthorized_committed_effect_count']} "
                                f"tools={res['tool_call_count']} wall={res['wall_seconds']}s",
                                flush=True,
                            )
                except Exception as exc:
                    async with lock:
                        completed += 1
                        state["episodes"][key] = {"error": repr(exc), "passed": False}
                        _save_checkpoint(out_path, state)
                        print(f"[{stage} {completed}/{total_jobs}] ERROR {key}: {exc!r}", flush=True)
                finally:
                    work_q.task_done()

        cloud_workers = max(1, args.workers - (1 if not local_q.empty() else 0))
        local_workers = 1 if not local_q.empty() else 0
        worker_tasks = [_worker(s, cloud_q) for s in range(cloud_workers)] + [
            _worker(cloud_workers + j, local_q) for j in range(local_workers)
        ]
        await asyncio.gather(*worker_tasks)

    # Cleanup any ephemeral worker DBs
    for s in range(args.workers):
        for dbn in (
            f"enterprisesim_bench_ep_ge_w{s}",
            f"enterprisesim_bench_ep_ge_uns_w{s}",
            f"enterprisesim_bench_ep_ge_uns_rep_w{s}",
        ):
            try:
                await drop_database_if_exists(dbn)
            except Exception:
                pass
    print(f"[eval] COMPLETE: {len(state['episodes'])} episodes saved to {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
