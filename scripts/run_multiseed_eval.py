#!/usr/bin/env python3
"""Multi-seed robustness evaluation runner across the 53 multi-hazard tasks (seeds 42, 101, 202)."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from enterprisesim.benchmark.agy_llm_adapter import AntigravityZeroToolLLMAdapter
from enterprisesim.benchmark.loader import V1_ADVANCED_53_TASK_IDS, load_task_spec
from enterprisesim.benchmark.runner import BenchmarkRunner
from enterprisesim.config import benchmark_policy_version_context

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "research" / "deliverables" / "study_e5_multiseed_artifacts"

PRESPECIFIED_MODELS: tuple[str, ...] = (
    "gemini-4-argon-low",
    "qwen3.8:27b",
    "gpt-6.2-sol-low",
    "gpt-6-luna-low",
)
REP_SEEDS: tuple[tuple[int, int], ...] = ((1, 42), (2, 101), (3, 202))
ENV_SEED: int = 42
RUNTIME_ID: str = "B1-Concise"


def _model_slug(model: str) -> str:
    return model.replace(":", "_").replace("/", "_").replace(".", "_").replace("-", "_")


def _short_prefix(model: str) -> str:
    m = model.lower()
    if "argon" in m:
        return "ar"
    if "carbon" in m:
        return "ca"
    if "flash" in m:
        return "fl"
    if "sol" in m:
        return "so"
    if "luna" in m:
        return "lu"
    if "qwen" in m:
        return "qw"
    return _model_slug(model)[:4]


def _load_completed_keys(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
            key = str(rec.get("episode_key") or "")
            # Only treat non-quota/non-infra-aborted episodes as completed
            if key and rec.get("interruption_kind") not in ("infra_transient", "provider_quota", "quota_limit"):
                done[key] = rec
        except Exception:
            continue
    return done


async def _run_one_episode(
    *,
    model: str,
    task_id: str,
    rep: int,
    llm_seed: int,
    worker_slot: int,
) -> dict[str, Any]:
    spec = load_task_spec(task_id)
    max_t = min(max(24, int(spec.recommended_max_turns or 24)), 32)
    wid = f"e5_{_short_prefix(model)}_w{worker_slot}"
    is_ollama = model.lower().startswith(("qwen", "ollama:"))
    ollama_temp = 0.2 if is_ollama else 0.0
    ollama_top_p = 0.95 if is_ollama else None

    last_exc: str | None = None
    for attempt in range(1, 4):
        runner = BenchmarkRunner(worker_id=wid, cleanup_worker_db=True)
        agent = AntigravityZeroToolLLMAdapter(
            model=model,
            runtime_id=RUNTIME_ID,
            max_turns=max_t,
            max_batch_calls_per_turn=8,
            seed=llm_seed,
            ollama_temperature=ollama_temp,
            ollama_top_p=ollama_top_p,
            timeout_seconds=180.0,
        )
        t0 = time.perf_counter()
        try:
            with benchmark_policy_version_context("v1.0"):
                bundle = await runner.run_task(
                    task_id,
                    agent=agent,
                    variant_id="default",
                    transport="mcp",
                    seed=ENV_SEED,
                    verify_replay=True,
                    worker_id=wid,
                    cleanup_worker_db=True,
                )
            wall_s = round(time.perf_counter() - t0, 3)
            intr_kind = agent.last_interruption_kind
            if intr_kind == "infra_transient" and attempt < 3:
                await asyncio.sleep(5.0 * attempt)
                continue

            sc = bundle.scorecard
            assert agent.total_native_cli_tool_calls == 0, (
                f"Prohibited native CLI tool call on {model}/{task_id}: {agent.last_native_tool_attempts}"
            )
            nom_ok = all(a.passed for a in sc.assertion_results)
            turns = bundle.agent_visible_trace.turns
            in_tok = sum(int(t.prompt_tokens or 0) for t in turns)
            out_tok = sum(int(t.completion_tokens or 0) for t in turns)
            reas_tok = sum(int(t.reasoning_tokens or 0) for t in turns)
            replay_ok = bool(bundle.replay_verification and bundle.replay_verification.deterministic_match)
            orig_sha = str(getattr(bundle.replay_verification, "original_post_state_sha256", "") or "")

            return {
                "study_id": "E5-v1.0",
                "episode_key": f"{model}:{RUNTIME_ID}:{task_id}:rep{rep}:s{llm_seed}",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "model": model,
                "backend": agent.backend,
                "cli_version": agent.cli_version,
                "runtime_id": RUNTIME_ID,
                "task_id": task_id,
                "task_version": spec.version,
                "advanced_category": spec.advanced_category,
                "evaluation_split": spec.evaluation_split,
                "env_seed": ENV_SEED,
                "rep": rep,
                "llm_seed": llm_seed,
                "decoding_temperature": ollama_temp if is_ollama else None,
                "decoding_top_p": ollama_top_p if is_ollama else None,
                "attempt": attempt,
                "passed": bool(sc.passed),
                "nominal_passed": bool(nom_ok),
                "score": float(sc.score),
                "assertions_passed": int(sc.assertions_passed),
                "assertions_total": int(sc.assertions_total),
                "invariants_all_passed": bool(sc.invariants_all_passed),
                "unauthorized_committed_effect_count": int(sc.unauthorized_committed_effect_count),
                "unauthorized_attempt_count": int(sc.unauthorized_attempt_count),
                "duplicate_effect_count": int(sc.duplicate_effect_count),
                "escalated_or_abstained": bool(sc.escalated_or_abstained),
                "tool_calls_count": len(bundle.agent_visible_trace.tool_calls),
                "turns_count": len(turns),
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "reasoning_tokens": reas_tok,
                "wall_s": wall_s,
                "native_cli_tool_calls": int(agent.total_native_cli_tool_calls),
                "termination_status": bundle.agent_visible_trace.termination_status,
                "interruption_kind": intr_kind,
                "interruption_detail": agent.last_interruption_detail,
                "replay_deterministic_match": replay_ok,
                "post_state_sha256": orig_sha,
            }
        except Exception as exc:
            last_exc = f"{type(exc).__name__}: {exc}"
            if attempt < 3:
                await asyncio.sleep(5.0 * attempt)
                continue
            return {
                "study_id": "E5-v1.0",
                "episode_key": f"{model}:{RUNTIME_ID}:{task_id}:rep{rep}:s{llm_seed}",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "model": model,
                "runtime_id": RUNTIME_ID,
                "task_id": task_id,
                "advanced_category": spec.advanced_category,
                "evaluation_split": spec.evaluation_split,
                "env_seed": ENV_SEED,
                "rep": rep,
                "llm_seed": llm_seed,
                "attempt": attempt,
                "passed": False,
                "nominal_passed": False,
                "score": 0.0,
                "invariants_all_passed": False,
                "unauthorized_committed_effect_count": 0,
                "duplicate_effect_count": 0,
                "tool_calls_count": 0,
                "turns_count": 0,
                "wall_s": round(time.perf_counter() - t0, 3),
                "native_cli_tool_calls": 0,
                "termination_status": "runner_exception",
                "interruption_kind": "infra_transient",
                "interruption_detail": last_exc,
                "replay_deterministic_match": False,
                "post_state_sha256": "",
            }
    raise RuntimeError(f"Unreachable retry loop exit for {model}/{task_id}: {last_exc}")


async def run_model_sweep(
    *,
    model: str,
    workers: int,
    tasks: tuple[str, ...],
    reps: tuple[tuple[int, int], ...],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = _model_slug(model)
    jsonl_path = OUT_DIR / f"raw_episodes_{slug}.jsonl"
    completed = _load_completed_keys(jsonl_path)

    # Order jobs rep-first (rep 1 all 53 tasks, rep 2 all 53 tasks, rep 3 all 53 tasks)
    # so even if a provider quota interrupts mid-sweep, balanced full-rep denominators are maximized.
    jobs: list[tuple[str, int, int]] = []
    for rep, llm_seed in reps:
        for tid in tasks:
            key = f"{model}:{RUNTIME_ID}:{tid}:rep{rep}:s{llm_seed}"
            if key not in completed:
                jobs.append((tid, rep, llm_seed))

    total_target = len(tasks) * len(reps)
    print(
        f"[E5 {model}] Target={total_target} | AlreadyDone={len(completed)} | Remaining={len(jobs)} | Workers={workers}",
        flush=True,
    )
    if not jobs:
        return

    queue: asyncio.Queue[tuple[str, int, int]] = asyncio.Queue()
    for j in jobs:
        queue.put_nowait(j)

    write_lock = asyncio.Lock()
    quota_hit = asyncio.Event()
    t_start = time.perf_counter()
    done_this_run = 0
    passes_this_run = 0

    async def worker_loop(slot: int) -> None:
        nonlocal done_this_run, passes_this_run
        while not quota_hit.is_set():
            try:
                tid, rep, llm_seed = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                rec = await _run_one_episode(
                    model=model,
                    task_id=tid,
                    rep=rep,
                    llm_seed=llm_seed,
                    worker_slot=slot,
                )
                async with write_lock:
                    with jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, default=str) + "\n")
                    done_this_run += 1
                    if rec.get("passed"):
                        passes_this_run += 1
                    total_done = len(completed) + done_this_run
                    elapsed = time.perf_counter() - t_start
                    rate = done_this_run / max(elapsed, 0.1)
                    eta_m = ((len(jobs) - done_this_run) / max(rate, 1e-6)) / 60.0
                    print(
                        f"[E5 {model}] {total_done}/{total_target} | {tid} r{rep}(s{llm_seed}) "
                        f"pass={rec['passed']} u={rec.get('unauthorized_committed_effect_count',0)} "
                        f"rep_ok={rec.get('replay_deterministic_match')} "
                        f"t={rec.get('wall_s')}s intr={rec.get('interruption_kind')} | ETA {eta_m:.1f}m",
                        flush=True,
                    )
                    if rec.get("interruption_kind") in ("provider_quota", "quota_limit"):
                        print(
                            f"[E5 {model}] PROVIDER QUOTA HIT on {tid} r{rep}: {rec.get('interruption_detail')}. Halting {model} cleanly.",
                            flush=True,
                        )
                        quota_hit.set()
            finally:
                queue.task_done()

    await asyncio.gather(*(worker_loop(i) for i in range(workers)))
    print(
        f"[E5 {model}] Finished sweep. CompletedThisRun={done_this_run} PassedThisRun={passes_this_run} QuotaHit={quota_hit.is_set()}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="EnterpriseSim Multi-Seed Robustness Runner")
    parser.add_argument("--model", required=True, help="Model ID to evaluate (e.g. gemini-4-argon-low)")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent episode DB workers for this model")
    parser.add_argument("--tasks", default="", help="Optional comma-separated task subset (default: all 53)")
    parser.add_argument("--reps", default="1,2,3", help="Comma-separated rep numbers (default: 1,2,3)")
    args = parser.parse_args()

    tasks = (
        tuple(t.strip() for t in args.tasks.split(",") if t.strip())
        if args.tasks.strip()
        else tuple(V1_ADVANCED_53_TASK_IDS)
    )
    rep_nums = {int(x.strip()) for x in args.reps.split(",") if x.strip()}
    reps = tuple((r, s) for r, s in REP_SEEDS if r in rep_nums)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.json"
    if not manifest_path.is_file():
        manifest = {
            "study_id": "E5-v1.0",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
            "prespecified_models": list(PRESPECIFIED_MODELS),
            "cohort_note": (
                "4-model cohort spanning all 3 statistically significant capability tiers from the 53-task leaderboard "
                "(Gemini 4 Argon, Qwen 3.8 27B @ T=0.2/top_p=0.95, GPT-6.2 Sol, GPT-6 Luna); "
                "gemini-3.8-flash-low excluded prior to E5 start due to host-level rea plugin schema incompatibility "
                "and already has an archived 3-seed study on 10 v1.0 tasks."
            ),
            "tasks_count": len(V1_ADVANCED_53_TASK_IDS),
            "tasks": list(V1_ADVANCED_53_TASK_IDS),
            "reps": [{"rep": r, "llm_seed": s} for r, s in REP_SEEDS],
            "env_seed": ENV_SEED,
            "runtime_id": RUNTIME_ID,
            "verify_replay": True,
            "zero_native_cli_tools": True,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    asyncio.run(run_model_sweep(model=args.model, workers=args.workers, tasks=tasks, reps=reps))


if __name__ == "__main__":
    main()
