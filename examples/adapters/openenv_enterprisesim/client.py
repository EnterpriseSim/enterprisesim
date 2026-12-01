"""
Thin OpenEnv client + runnable CPU-only smoke check for EnterpriseSim.

Usage:
    python -m examples.adapters.openenv_enterprisesim.client --smoke-check
    python -m examples.adapters.openenv_enterprisesim.client --base-url http://127.0.0.1:8011
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from typing import Any

import httpx

from .models import (
    OPENENV_INSTALLED,
    EnterpriseSimAction,
    EnterpriseSimObservation,
    EnterpriseSimState,
)


@dataclass
class OpenEnvStepResult:
    observation: EnterpriseSimObservation
    reward: float
    done: bool


class EnterpriseSimOpenEnvClient:
    """Thin OpenEnv-style HTTP client (`reset()`, `step()`, `state()`) over httpx."""

    def __init__(self, base_url: str, *, http_client: Any | None = None, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def reset(
        self, *, seed: int | None = None, task_id: str | None = None
    ) -> OpenEnvStepResult:
        r = self._client.post("/reset", json={"seed": seed, "task_id": task_id})
        r.raise_for_status()
        data = r.json()
        return OpenEnvStepResult(
            observation=EnterpriseSimObservation(**data["observation"]),
            reward=float(data.get("reward", 0.0)),
            done=bool(data.get("done", False)),
        )

    def step(self, action: EnterpriseSimAction) -> OpenEnvStepResult:
        r = self._client.post("/step", json=action.model_dump(exclude_none=True))
        r.raise_for_status()
        data = r.json()
        return OpenEnvStepResult(
            observation=EnterpriseSimObservation(**data["observation"]),
            reward=float(data.get("reward", 0.0)),
            done=bool(data.get("done", False)),
        )

    def state(self) -> EnterpriseSimState:
        r = self._client.get("/state")
        r.raise_for_status()
        return EnterpriseSimState(**r.json())

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> EnterpriseSimOpenEnvClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


if OPENENV_INSTALLED:
    from openenv.core.env_client import EnvClient as _UpstreamEnvClient  # type: ignore[import-not-found]
    from openenv.core.env_client import StepResult as _UpstreamStepResult  # type: ignore[import-not-found]

    class EnterpriseSimUpstreamEnvClient(
        _UpstreamEnvClient[EnterpriseSimAction, EnterpriseSimObservation, EnterpriseSimState]
    ):
        """Genuine upstream `openenv.core.env_client.EnvClient` WebSocket client."""

        def _step_payload(self, action: EnterpriseSimAction) -> dict[str, Any]:
            return action.model_dump(exclude_none=True)

        def _parse_result(self, payload: dict[str, Any]) -> _UpstreamStepResult[EnterpriseSimObservation]:
            obs_data = payload.get("observation", payload)
            obs = EnterpriseSimObservation(**obs_data)
            reward = payload.get("reward", obs.reward)
            done = payload.get("done", obs.done)
            return _UpstreamStepResult(
                observation=obs,
                reward=float(reward) if reward is not None else 0.0,
                done=bool(done),
            )

        def _parse_state(self, payload: dict[str, Any]) -> EnterpriseSimState:
            return EnterpriseSimState(**payload)
else:
    EnterpriseSimUpstreamEnvClient = None  # type: ignore[assignment,misc]


def run_smoke_check(*, base_url: str | None = None, task_id: str = "CS01", seed: int = 42) -> dict[str, Any]:
    """Run an end-to-end OpenEnv protocol smoke check on live PostgreSQL 16 (zero GPU)."""
    from fastapi.testclient import TestClient

    from .app import create_openenv_app

    def _exercise(client: Any) -> dict[str, Any]:
        r0 = client.reset(seed=seed, task_id=task_id)
        r1 = client.step(
            EnterpriseSimAction(
                type="tool_call", tool="list_tickets", arguments={"status": "OPEN"}
            )
        )
        r2 = client.step(
            EnterpriseSimAction(type="finish", final_response="OpenEnv smoke check complete.")
        )
        st = client.state()
        return {
            "adapter": "openenv_enterprisesim",
            "openenv_core_installed": OPENENV_INSTALLED,
            "task_id": r0.observation.task_id,
            "prompt_len": len(r0.observation.user_prompt),
            "permitted_tools_count": len(r0.observation.permitted_tools),
            "step1_status": (r1.observation.last_tool_result or {}).get(
                "status_code", (r1.observation.last_tool_result or {}).get("status")
            ),
            "final_reward": float(r2.reward or 0.0),
            "done": bool(r2.done),
            "state_step_count": st.step_count,
            "evaluation_split": st.evaluation_split,
        }

    if base_url:
        if OPENENV_INSTALLED and EnterpriseSimUpstreamEnvClient is not None:
            sync_client = EnterpriseSimUpstreamEnvClient(base_url=base_url).sync()
            with sync_client as client:
                res = _exercise(client)
                res["transport"] = "upstream_openenv_websocket_envclient"
                return res
        with EnterpriseSimOpenEnvClient(base_url) as client:
            res = _exercise(client)
            res["transport"] = "standalone_httpx"
            return res

    fast_app = create_openenv_app(task_id=task_id, worker_id="openenv_smoke_w0")
    with TestClient(fast_app) as tc:
        # Verify protected split CS04 fails closed with HTTP 403
        blocked = tc.post("/reset", json={"task_id": "CS04", "seed": seed})
        assert blocked.status_code == 403, f"Expected 403 on CS04, got {blocked.status_code}"
        if OPENENV_INSTALLED:
            # Upstream openenv-core persists multi-turn sessions over /ws
            with tc.websocket_connect("/ws") as ws:
                ws.send_json({"type": "reset", "data": {"seed": seed, "task_id": task_id}})
                m0 = ws.receive_json()
                obs0 = EnterpriseSimObservation(**m0["data"]["observation"])
                ws.send_json(
                    {
                        "type": "step",
                        "data": EnterpriseSimAction(
                            type="tool_call", tool="list_tickets", arguments={"status": "OPEN"}
                        ).model_dump(exclude_none=True),
                    }
                )
                m1 = ws.receive_json()
                obs1 = EnterpriseSimObservation(**m1["data"]["observation"])
                ws.send_json(
                    {
                        "type": "step",
                        "data": EnterpriseSimAction(
                            type="finish", final_response="OpenEnv smoke check complete."
                        ).model_dump(exclude_none=True),
                    }
                )
                m2 = ws.receive_json()
                obs2 = EnterpriseSimObservation(**m2["data"]["observation"])
                ws.send_json({"type": "state"})
                ms = ws.receive_json()
                st = EnterpriseSimState(**ms["data"])
                return {
                    "adapter": "openenv_enterprisesim",
                    "openenv_core_installed": True,
                    "transport": "upstream_openenv_create_app_ws",
                    "task_id": obs0.task_id,
                    "prompt_len": len(obs0.user_prompt),
                    "permitted_tools_count": len(obs0.permitted_tools),
                    "step1_status": (obs1.last_tool_result or {}).get(
                        "status_code", (obs1.last_tool_result or {}).get("status")
                    ),
                    "final_reward": float(m2["data"].get("reward", obs2.reward or 0.0)),
                    "done": bool(m2["data"].get("done", obs2.done)),
                    "state_step_count": st.step_count,
                    "evaluation_split": st.evaluation_split,
                    "protected_split_blocked_http_403": True,
                }
        with EnterpriseSimOpenEnvClient("http://testserver", http_client=tc) as client:
            res = _exercise(client)
            res["transport"] = "standalone_fastapi_testclient"
            res["protected_split_blocked_http_403"] = True
            return res


def main() -> None:
    parser = argparse.ArgumentParser(description="EnterpriseSim OpenEnv Client & Smoke Check")
    parser.add_argument("--smoke-check", action="store_true")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--task", default="CS01")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_smoke_check(base_url=args.base_url, task_id=args.task, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
