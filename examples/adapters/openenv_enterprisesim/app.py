"""
OpenEnv FastAPI server entrypoint for EnterpriseSim.

Uses `openenv.core.env_server.http_server.create_app(...)` automatically when `openenv-core`
is installed, and provides an identical OpenEnv HTTP JSON surface (`/health`, `/schema`,
`/reset`, `/step`, `/state`) out of the box using FastAPI (already in EnterpriseSim core).

Run locally:
    uvicorn examples.adapters.openenv_enterprisesim.app:app --host 127.0.0.1 --port 8011
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from enterprisesim import SplitProtectionError

from .environment import EnterpriseSimOpenEnv
from .models import (
    OPENENV_INSTALLED,
    EnterpriseSimAction,
    EnterpriseSimObservation,
)


class _ResetPayload(BaseModel):
    seed: int | None = None
    episode_id: str | None = None
    task_id: str | None = None


def create_openenv_app(
    *,
    task_id: str = "CS01",
    reward_mode: str = "R1",
    max_turns: int = 16,
    base_url: str | None = None,
    worker_id: str | None = None,
) -> FastAPI:
    if OPENENV_INSTALLED:
        from openenv.core.env_server.http_server import create_app as _openenv_create_app  # type: ignore[import-not-found]

        openenv_app = _openenv_create_app(
            lambda: EnterpriseSimOpenEnv(
                task_id=task_id,
                reward_mode=reward_mode,
                max_turns=max_turns,
                base_url=base_url,
                worker_id=worker_id,
            ),
            EnterpriseSimAction,
            EnterpriseSimObservation,
            env_name="enterprisesim",
            max_concurrent_envs=4,
        )

        @openenv_app.exception_handler(SplitProtectionError)
        async def _handle_split_protection(_request: Request, exc: SplitProtectionError) -> JSONResponse:
            return JSONResponse(status_code=403, content={"detail": str(exc)})

        return openenv_app

    env = EnterpriseSimOpenEnv(
        task_id=task_id,
        reward_mode=reward_mode,
        max_turns=max_turns,
        base_url=base_url,
        worker_id=worker_id,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            env.close()

    fast_app = FastAPI(title="EnterpriseSim OpenEnv Adapter", version="1.0.0", lifespan=_lifespan)

    @fast_app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "healthy", "adapter": "openenv", "openenv_core_installed": False}

    @fast_app.get("/schema")
    def schema() -> dict[str, Any]:
        return {
            "action": EnterpriseSimAction.model_json_schema(),
            "observation": EnterpriseSimObservation.model_json_schema(),
        }

    @fast_app.post("/reset")
    def reset(payload: _ResetPayload | None = None) -> dict[str, Any]:
        req = payload or _ResetPayload()
        try:
            obs = env.reset(seed=req.seed, episode_id=req.episode_id, task_id=req.task_id)
        except SplitProtectionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"observation": obs.model_dump(), "reward": obs.reward, "done": obs.done}

    @fast_app.post("/step")
    def step(action: EnterpriseSimAction) -> dict[str, Any]:
        try:
            obs = env.step(action)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"observation": obs.model_dump(), "reward": obs.reward, "done": obs.done}

    @fast_app.get("/state")
    def state() -> dict[str, Any]:
        return env.state.model_dump()

    return fast_app


# Lazy factory for `uvicorn examples.adapters.openenv_enterprisesim.app:app`
def app() -> FastAPI:
    return create_openenv_app()
