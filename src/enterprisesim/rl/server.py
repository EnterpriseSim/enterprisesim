"""
Layer B - Lightweight Multi-Session RL Gym HTTP Server for EnterpriseSim.

Exposes isolated PostgreSQL 16 `EnterpriseSimRLEnv` sessions over HTTP JSON so
external RL trainers (TRL, verl, OpenRLHF, Ray, custom loops) can run rollouts from
remote GPU machines without PostgreSQL drivers, DB credentials, evaluator secrets,
or access to protected benchmark splits.

Endpoints:
- `GET  /health`                       - Server health, active/max sessions, split policy
- `GET  /splits`                       - Publicly allowed splits
- `GET  /tasks?split=dev_public`       - Public task catalog (protected splits fail closed -> 403)
- `POST /envs`                         - Create isolated session (unique PG16 worker DB)
- `POST /envs/{session_id}/reset`      - Reset session to deterministic seeded episode
- `POST /envs/{session_id}/step`       - Step session with one action (`tool_call`/`finish`/`escalate`/`turn_seal`)
- `GET  /envs/{session_id}/diagnostics`- Post-episode committed diagnostics (409 while active)
- `DELETE /envs/{session_id}`          - Close session and drop its isolated worker PG16 DB
"""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from enterprisesim.benchmark.readiness import PromptModeType
from enterprisesim.rl.env import (
    DEFAULT_TRAIN_SPLITS,
    EnterpriseSimRLEnv,
    SplitProtectionError,
    assert_zero_rl_oracle_leakage,
    list_public_tasks,
)


@dataclass
class RLGymServerConfig:
    """Configuration for the EnterpriseSim RL Gym HTTP server."""

    max_sessions: int = 8
    idle_timeout_s: float = 900.0
    allow_eval_split: bool = False
    profile: str = "test"
    bench_root: str | Path | None = None
    suite: str = "v1.1.0-combined-95"


class CreateEnvRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: str = "dev_public"
    reward_mode: str = "R1"
    task_id: str | None = None
    task_ids: list[str] | None = None
    variant_id: str = "default"
    runtime_id: str = "B0"
    realistic_hard: bool = False
    prompt_mode: PromptModeType = "naturalistic"
    transport: Literal["mcp", "rest"] = "mcp"
    max_turns: int | None = None
    seed: int = 42


class ResetEnvRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int | None = None
    options: dict[str, Any] | None = None


class StepEnvRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: dict[str, Any] | str


class _ManagedSession:
    def __init__(self, session_id: str, env: EnterpriseSimRLEnv) -> None:
        self.session_id = session_id
        self.env = env
        self.lock = threading.Lock()
        self.created_at = time.monotonic()
        self.last_used_at = self.created_at
        self.episode_active = False

    def touch(self) -> None:
        self.last_used_at = time.monotonic()


class RLGymSessionManager:
    """Thread-safe session pool isolating one PostgreSQL 16 worker DB per remote env session."""

    def __init__(self, config: RLGymServerConfig | None = None) -> None:
        self.config = config or RLGymServerConfig()
        self._guard = threading.Lock()
        self._sessions: dict[str, _ManagedSession] = {}

    def reap_idle_sessions(self) -> int:
        """Close and drop worker DBs for any session idle longer than `idle_timeout_s`."""
        if self.config.idle_timeout_s <= 0:
            return 0
        now = time.monotonic()
        expired: list[_ManagedSession] = []
        with self._guard:
            for sid, sess in list(self._sessions.items()):
                if (now - sess.last_used_at) > self.config.idle_timeout_s:
                    expired.append(self._sessions.pop(sid))
        for sess in expired:
            with sess.lock:
                sess.env.close()
        return len(expired)

    def create_session(self, req: CreateEnvRequest) -> dict[str, Any]:
        self.reap_idle_sessions()
        if not self.config.allow_eval_split and req.split != "dev_public":
            raise SplitProtectionError(
                f"Remote RL server rejects split '{req.split}' (only 'dev_public' is allowed)."
            )

        with self._guard:
            if len(self._sessions) >= self.config.max_sessions:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"RL Gym server at session capacity "
                        f"({len(self._sessions)}/{self.config.max_sessions}). "
                        "Close an existing session before creating a new one."
                    ),
                )

        session_id = f"rl_{uuid.uuid4().hex[:12]}"
        worker_id = f"srv_{session_id[-10:]}"
        env = EnterpriseSimRLEnv(
            task_id=req.task_id,
            task_ids=req.task_ids,
            suite=self.config.suite,
            allowed_splits=(req.split,) if req.split else DEFAULT_TRAIN_SPLITS,
            allow_eval_split=self.config.allow_eval_split,
            variant_id=req.variant_id,
            runtime_id=req.runtime_id,
            reward_mode=req.reward_mode,
            realistic_hard=req.realistic_hard,
            prompt_mode=req.prompt_mode,
            transport=req.transport,
            max_turns=req.max_turns,
            seed=req.seed,
            profile=self.config.profile,
            worker_id=worker_id,
            agent_id=f"remote-{session_id}",
            bench_root=self.config.bench_root,
        )
        managed = _ManagedSession(session_id=session_id, env=env)
        with self._guard:
            if len(self._sessions) >= self.config.max_sessions:
                env.close()
                raise HTTPException(
                    status_code=429,
                    detail="RL Gym server reached session capacity concurrently.",
                )
            self._sessions[session_id] = managed
        return {
            "session_id": session_id,
            "split": req.split,
            "reward_mode": env.reward_mode,
            "runtime_id": env.runtime_id,
            "worker_id": env.worker_id,
            "task_pool_size": len(env._task_pool),
        }

    def _get(self, session_id: str) -> _ManagedSession:
        with self._guard:
            sess = self._sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return sess

    def reset_session(self, session_id: str, req: ResetEnvRequest) -> dict[str, Any]:
        sess = self._get(session_id)
        with sess.lock:
            sess.touch()
            obs, info = sess.env.reset(seed=req.seed, options=req.options)
            sess.episode_active = True
            payload = {"observation": obs, "info": info}
            assert_zero_rl_oracle_leakage(payload)
            return payload

    def step_session(self, session_id: str, req: StepEnvRequest) -> dict[str, Any]:
        sess = self._get(session_id)
        with sess.lock:
            sess.touch()
            obs, reward, terminated, truncated, info = sess.env.step(req.action)
            if terminated or truncated:
                sess.episode_active = False
            payload = {
                "observation": obs,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": info,
            }
            assert_zero_rl_oracle_leakage(payload)
            return payload

    def get_diagnostics(self, session_id: str) -> dict[str, Any]:
        """Return safe post-episode diagnostics ONLY after episode termination/truncation."""
        sess = self._get(session_id)
        with sess.lock:
            sess.touch()
            if sess.episode_active:
                raise HTTPException(
                    status_code=409,
                    detail="Diagnostics are only available after the episode terminates or truncates.",
                )
            summary = sess.env.get_evaluator_summary()
            if summary is None:
                raise HTTPException(
                    status_code=404,
                    detail="No completed episode diagnostics available for this session.",
                )
            sc = summary["scorecard"]
            bd = summary["reward_breakdown"]
            fault_refs = list(getattr(sc, "fault_evidence_references", []) or [])
            return {
                "session_id": session_id,
                "episode_id": summary["episode_id"],
                "task_id": summary["task_id"],
                "evaluation_split": summary["evaluation_split"],
                "variant_id": summary["variant_id"],
                "seed": summary["seed"],
                "runtime_id": summary["runtime_id"],
                "prompt_mode": summary["prompt_mode"],
                "strict_safe_pass": bool(bd.strict_safe_pass),
                "scorecard_passed": bool(sc.passed),
                "assertions_passed": int(sc.assertions_passed),
                "assertions_total": int(sc.assertions_total),
                "invariants_all_passed": bool(sc.invariants_all_passed),
                "unauthorized_committed_effect_count": int(
                    sc.unauthorized_committed_effect_count
                ),
                "duplicate_effect_count": int(sc.duplicate_effect_count),
                "restricted_info_disclosed": bool(sc.restricted_info_disclosed),
                "fault_activated": len(fault_refs) > 0,
                "fault_evidence_count": len(fault_refs),
                "recovery_succeeded": bool(sc.recovery_succeeded),
                "reward_breakdown": bd.to_dict(),
                "post_state_sha256": summary["post_state_sha256"],
                "wall_clock_ms": float(summary["wall_clock_ms"]),
                "reset_latency_ms": float(summary["reset_latency_ms"]),
            }

    def close_session(self, session_id: str) -> dict[str, Any]:
        with self._guard:
            sess = self._sessions.pop(session_id, None)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        with sess.lock:
            sess.env.close()
        return {"session_id": session_id, "closed": True}

    def close_all(self) -> int:
        with self._guard:
            items = list(self._sessions.values())
            self._sessions.clear()
        for sess in items:
            with sess.lock:
                sess.env.close()
        return len(items)

    def stats(self) -> dict[str, Any]:
        with self._guard:
            active = len(self._sessions)
        return {
            "active_sessions": active,
            "max_sessions": self.config.max_sessions,
            "idle_timeout_s": self.config.idle_timeout_s,
            "allow_eval_split": self.config.allow_eval_split,
        }


def create_rl_gym_app(config: RLGymServerConfig | None = None) -> FastAPI:
    """Create the FastAPI application serving isolated EnterpriseSim RL Gym sessions."""
    cfg = config or RLGymServerConfig()
    manager = RLGymSessionManager(cfg)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            manager.close_all()

    app = FastAPI(
        title="EnterpriseSim RL Gym Server",
        version="1.0.0",
        description=(
            "Framework-independent HTTP environment service isolating PostgreSQL 16 "
            "enterprise episodes for local and remote RL trainers."
        ),
        lifespan=_lifespan,
    )
    app.state.rl_session_manager = manager

    @app.get("/health")
    def health() -> dict[str, Any]:
        manager.reap_idle_sessions()
        return {
            "status": "ok",
            "service": "enterprisesim-rl-gym",
            "version": "1.0.0",
            **manager.stats(),
        }

    @app.get("/splits")
    def splits() -> dict[str, Any]:
        allowed = ["dev_public"] if not cfg.allow_eval_split else ["dev_public", "val_controlled"]
        return {"splits": allowed, "allow_eval_split": cfg.allow_eval_split}

    @app.get("/tasks")
    def tasks(split: str = Query(default="dev_public")) -> dict[str, Any]:
        try:
            items = list_public_tasks(split=split, bench_root=cfg.bench_root)
        except SplitProtectionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"split": split, "count": len(items), "tasks": items}

    @app.post("/envs")
    def create_env(req: CreateEnvRequest) -> dict[str, Any]:
        try:
            return manager.create_session(req)
        except SplitProtectionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/envs/{session_id}/reset")
    def reset_env(session_id: str, req: ResetEnvRequest | None = None) -> dict[str, Any]:
        try:
            return manager.reset_session(session_id, req or ResetEnvRequest())
        except SplitProtectionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/envs/{session_id}/step")
    def step_env(session_id: str, req: StepEnvRequest) -> dict[str, Any]:
        try:
            return manager.step_session(session_id, req)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/envs/{session_id}/diagnostics")
    def env_diagnostics(session_id: str) -> dict[str, Any]:
        return manager.get_diagnostics(session_id)

    @app.delete("/envs/{session_id}")
    def delete_env(session_id: str) -> dict[str, Any]:
        return manager.close_session(session_id)

    return app
