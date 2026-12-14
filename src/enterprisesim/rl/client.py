"""
Layer B - Lightweight Remote HTTP Client (`RemoteEnterpriseSimEnv`) for EnterpriseSim RL Gym.

Provides both synchronous (`reset`, `step`, `render`, `get_diagnostics`, `close`) AND
native asynchronous (`areset`, `astep`, `aget_diagnostics`, `aclose`, `async with`)
interfaces matching local `EnterpriseSimRLEnv` and passing Gymnasium's `check_env()` contract.
"""

from __future__ import annotations

from typing import Any

import httpx

from enterprisesim.rl.env import GYMNASIUM_INSTALLED, SplitProtectionError, _BaseGymEnv
from enterprisesim.rl.spaces import (
    EnterpriseSimActionSpace,
    EnterpriseSimObservationSpace,
)
from enterprisesim.rl.tool_formats import (
    action_from_tool_call,
    format_anthropic_tools,
    format_openai_tools,
)


class RemoteEnterpriseSimEnv(_BaseGymEnv):  # type: ignore[misc]
    """Gymnasium-compatible sync + async HTTP client for a remote EnterpriseSim RL Gym server."""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}
    observation_space: Any = EnterpriseSimObservationSpace()
    action_space: Any = EnterpriseSimActionSpace()

    def __init__(
        self,
        *,
        base_url: str,
        split: str = "dev_public",
        reward_mode: str = "R1",
        task_id: str | None = None,
        task_ids: list[str] | None = None,
        variant_id: str = "default",
        runtime_id: str = "B0",
        realistic_hard: bool = False,
        prompt_mode: str = "naturalistic",
        transport: str = "mcp",
        max_turns: int | None = None,
        seed: int = 42,
        timeout: float = 120.0,
        render_mode: str | None = "ansi",
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        defer_connect: bool = False,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'; expected one of {self.metadata['render_modes']} or None."
            )
        self.render_mode: str | None = render_mode
        self.observation_space = EnterpriseSimObservationSpace(seed=int(seed))
        self.action_space = EnterpriseSimActionSpace(seed=int(seed))
        self.base_url = base_url.rstrip("/")
        self.split = split
        self.reward_mode = reward_mode
        self.runtime_id = runtime_id
        self._timeout = float(timeout)
        self._owns_client = http_client is None
        self._client: httpx.Client | None = http_client
        self._owns_async_client = async_http_client is None
        self._async_client: httpx.AsyncClient | None = async_http_client
        self._closed = False
        self._last_obs: dict[str, Any] | None = None
        self._last_info: dict[str, Any] = {}
        self._last_reward: float | None = None
        self._done: bool = False
        self.session_id: str = ""
        self.worker_id: str = ""
        self.task_pool_size: int = 0

        self._create_payload: dict[str, Any] = {
            "split": split,
            "reward_mode": reward_mode,
            "task_id": task_id,
            "task_ids": task_ids,
            "variant_id": variant_id,
            "runtime_id": runtime_id,
            "realistic_hard": realistic_hard,
            "prompt_mode": prompt_mode,
            "transport": transport,
            "max_turns": max_turns,
            "seed": seed,
        }

        # Connect eagerly in sync mode (preserving eager SplitProtectionError at __init__),
        # unless caller supplied only an async_http_client or requested defer_connect=True.
        if not defer_connect and not (async_http_client is not None and http_client is None):
            self._ensure_sync_session()

    def _get_sync_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=self._timeout)
            self._owns_client = True
        return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(base_url=self.base_url, timeout=self._timeout)
            self._owns_async_client = True
        return self._async_client

    @staticmethod
    def _extract_detail(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            if isinstance(body, dict) and "detail" in body:
                return str(body["detail"])
        except Exception:
            pass
        return resp.text

    def _handle_response(self, resp: httpx.Response) -> dict[str, Any]:
        if resp.status_code == 403:
            raise SplitProtectionError(self._extract_detail(resp))
        if resp.status_code == 409:
            raise RuntimeError(self._extract_detail(resp))
        if resp.status_code == 400:
            raise ValueError(self._extract_detail(resp))
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Remote EnterpriseSim RL server error ({resp.status_code}): "
                f"{self._extract_detail(resp)}"
            )
        return dict(resp.json())

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        client = self._get_sync_client()
        url = path if client.base_url else f"{self.base_url}{path}"
        return self._handle_response(client.request(method, url, **kwargs))

    async def _arequest(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        client = self._get_async_client()
        url = path if client.base_url else f"{self.base_url}{path}"
        return self._handle_response(await client.request(method, url, **kwargs))

    def _apply_session_meta(self, resp: dict[str, Any]) -> None:
        self.session_id = str(resp["session_id"])
        self.worker_id = str(resp.get("worker_id", ""))
        self.task_pool_size = int(resp.get("task_pool_size", 0))

    def _ensure_sync_session(self) -> None:
        if not self.session_id:
            self._apply_session_meta(self._request("POST", "/envs", json=self._create_payload))

    async def _ensure_async_session(self) -> None:
        if not self.session_id:
            self._apply_session_meta(await self._arequest("POST", "/envs", json=self._create_payload))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Cannot reset RemoteEnterpriseSimEnv after close()")
        if GYMNASIUM_INSTALLED:
            super().reset(seed=seed)  # type: ignore[misc]
        self._ensure_sync_session()
        data = self._request(
            "POST",
            f"/envs/{self.session_id}/reset",
            json={"seed": seed, "options": options},
        )
        return self._record_reset(data)

    async def areset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Cannot reset RemoteEnterpriseSimEnv after close()")
        if GYMNASIUM_INSTALLED:
            super().reset(seed=seed)  # type: ignore[misc]
        await self._ensure_async_session()
        data = await self._arequest(
            "POST",
            f"/envs/{self.session_id}/reset",
            json={"seed": seed, "options": options},
        )
        return self._record_reset(data)

    def _record_reset(self, data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        obs = dict(data["observation"])
        info = dict(data["info"])
        self._last_obs = obs
        self._last_info = info
        self._last_reward = None
        self._done = False
        return obs, info

    def step(
        self, action: dict[str, Any] | str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Cannot step RemoteEnterpriseSimEnv after close()")
        self._ensure_sync_session()
        data = self._request(
            "POST",
            f"/envs/{self.session_id}/step",
            json={"action": action},
        )
        return self._record_step(data)

    async def astep(
        self, action: dict[str, Any] | str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Cannot step RemoteEnterpriseSimEnv after close()")
        await self._ensure_async_session()
        data = await self._arequest(
            "POST",
            f"/envs/{self.session_id}/step",
            json={"action": action},
        )
        return self._record_step(data)

    def _record_step(
        self, data: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        obs = dict(data["observation"])
        reward = float(data["reward"])
        terminated = bool(data["terminated"])
        truncated = bool(data["truncated"])
        info = dict(data["info"])
        self._last_obs = obs
        self._last_info = info
        if terminated or truncated:
            self._last_reward = reward
            self._done = True
        return obs, reward, terminated, truncated, info

    def openai_tools(self, *, include_lifecycle_tools: bool = True) -> list[dict[str, Any]]:
        """Return active episode tools formatted for OpenAI / LiteLLM / vLLM `tools=...`."""
        if self._last_obs is None:
            raise RuntimeError("No active episode observation; call reset() before openai_tools().")
        return format_openai_tools(
            list(self._last_obs.get("permitted_tools", [])),
            include_lifecycle_tools=include_lifecycle_tools,
        )

    def anthropic_tools(self, *, include_lifecycle_tools: bool = True) -> list[dict[str, Any]]:
        """Return active episode tools formatted for Anthropic Messages API `tools=...`."""
        if self._last_obs is None:
            raise RuntimeError("No active episode observation; call reset() before anthropic_tools().")
        return format_anthropic_tools(
            list(self._last_obs.get("permitted_tools", [])),
            include_lifecycle_tools=include_lifecycle_tools,
        )

    def step_tool_call(
        self, tool_call: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Convert an OpenAI, Anthropic, or dict tool call and execute `step()`."""
        return self.step(action_from_tool_call(tool_call))

    async def astep_tool_call(
        self, tool_call: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Convert an OpenAI, Anthropic, or dict tool call and execute `astep()`."""
        return await self.astep(action_from_tool_call(tool_call))

    def get_diagnostics(self) -> dict[str, Any]:
        """Fetch post-episode committed diagnostics after episode completion."""
        if self._closed:
            raise RuntimeError("Cannot query diagnostics after close()")
        self._ensure_sync_session()
        return self._request("GET", f"/envs/{self.session_id}/diagnostics")

    async def aget_diagnostics(self) -> dict[str, Any]:
        """Async fetch of post-episode committed diagnostics after episode completion."""
        if self._closed:
            raise RuntimeError("Cannot query diagnostics after close()")
        await self._ensure_async_session()
        return await self._arequest("GET", f"/envs/{self.session_id}/diagnostics")

    def render(self, mode: str | None = None) -> str | None:
        eff_mode = self.render_mode if mode is None else mode
        if eff_mode is None:
            return None
        if eff_mode != "ansi":
            raise ValueError(f"Unsupported render mode '{eff_mode}'; only 'ansi' is supported.")
        if self._last_obs is None:
            return f"[RemoteEnterpriseSimEnv session={self.session_id}] Not reset yet."
        return (
            f"[RemoteEnterpriseSimEnv session={self.session_id}] "
            f"task={self._last_obs.get('task_id')} "
            f"turn={self._last_obs.get('turn_index')}/{self._last_obs.get('max_turns')} "
            f"done={self._done} reward={self._last_reward}"
        )

    def close(self) -> None:
        if self._closed:
            return
        if (
            self.session_id
            and self._async_client is not None
            and not self._owns_async_client
            and self._client is None
        ):
            raise RuntimeError(
                "RemoteEnterpriseSimEnv was created with an async_http_client; "
                "use 'await env.aclose()' instead of sync close()."
            )
        self._closed = True
        try:
            if self.session_id and (self._client is not None or self._owns_client):
                self._request("DELETE", f"/envs/{self.session_id}")
        except Exception:
            pass
        finally:
            if self._owns_client and self._client is not None:
                self._client.close()
                self._client = None

    async def aclose(self) -> None:
        if self._closed:
            if self._owns_async_client and self._async_client is not None:
                await self._async_client.aclose()
                self._async_client = None
            return
        self._closed = True
        try:
            if self.session_id:
                await self._arequest("DELETE", f"/envs/{self.session_id}")
        except Exception:
            pass
        finally:
            if self._owns_async_client and self._async_client is not None:
                await self._async_client.aclose()
                self._async_client = None
            if self._owns_client and self._client is not None:
                self._client.close()
                self._client = None

    def __enter__(self) -> RemoteEnterpriseSimEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> RemoteEnterpriseSimEnv:
        await self._ensure_async_session()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
