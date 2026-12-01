"""
Parallel Vectorized RL Environment (`EnterpriseSimVecEnv`) across isolated PostgreSQL worker DBs.

Each worker owns a dedicated `EnterpriseSimRLEnv` instance with a unique `worker_id`
(`enterprisesim_bench_ep_<worker_id>`) and dedicated `asyncio` event loop thread, enabling
lock-free parallel episode resets, tool execution, and scoring across `n_workers`.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal
import uuid

from enterprisesim.benchmark.fixtures import sanitize_worker_id
from enterprisesim.benchmark.readiness import PromptModeType
from enterprisesim.rl.env import DEFAULT_TRAIN_SPLITS, EnterpriseSimRLEnv


class EnterpriseSimVecEnv:
    """Synchronous vectorized wrapper running `n_workers` isolated `EnterpriseSimRLEnv` instances."""

    def __init__(
        self,
        *,
        n_workers: int = 2,
        task_id: str | None = None,
        task_ids: list[str] | tuple[str, ...] | None = None,
        suite: str = "v1.1.0-combined-95",
        allowed_splits: tuple[str, ...] = DEFAULT_TRAIN_SPLITS,
        allow_eval_split: bool = False,
        variant_id: str = "default",
        runtime_id: str = "B0",
        reward_mode: str = "R1",
        realistic_hard: bool = False,
        prompt_mode: PromptModeType = "naturalistic",
        transport: Literal["mcp", "rest"] = "mcp",
        max_turns: int | None = None,
        seed: int = 42,
        profile: str = "test",
        worker_prefix: str | None = None,
        agent_id: str = "rl-policy-agent",
        bench_root: str | Path | None = None,
        auto_reset: bool = False,
    ) -> None:
        if n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}")
        self.n_workers = int(n_workers)
        self.auto_reset = bool(auto_reset)
        raw_prefix = worker_prefix or f"rlv_{uuid.uuid4().hex[:8]}"
        clean_prefix = sanitize_worker_id(raw_prefix)[:24].rstrip("_")
        self.worker_prefix = clean_prefix

        self.envs: list[EnterpriseSimRLEnv] = [
            EnterpriseSimRLEnv(
                task_id=task_id,
                task_ids=task_ids,
                suite=suite,
                allowed_splits=allowed_splits,
                allow_eval_split=allow_eval_split,
                variant_id=variant_id,
                runtime_id=runtime_id,
                reward_mode=reward_mode,
                realistic_hard=realistic_hard,
                prompt_mode=prompt_mode,
                transport=transport,
                max_turns=max_turns,
                seed=int(seed) + idx,
                profile=profile,
                worker_id=f"{clean_prefix}_w{idx}",
                agent_id=f"{agent_id}-w{idx}",
                bench_root=bench_root,
            )
            for idx in range(self.n_workers)
        ]
        self._executor = ThreadPoolExecutor(
            max_workers=self.n_workers,
            thread_name_prefix=f"esim-vec-{clean_prefix}",
        )
        self._closed = False
        self._done_flags: list[bool] = [False] * self.n_workers
        self._last_obs: list[dict[str, Any] | None] = [None] * self.n_workers
        self._last_term: list[bool] = [False] * self.n_workers
        self._last_trunc: list[bool] = [False] * self.n_workers

    @property
    def num_envs(self) -> int:
        return self.n_workers

    @property
    def observation_space(self) -> dict[str, Any]:
        return EnterpriseSimRLEnv.observation_space

    @property
    def action_space(self) -> dict[str, Any]:
        return EnterpriseSimRLEnv.action_space

    def reset(
        self,
        *,
        seeds: Sequence[int | None] | int | None = None,
        options: Sequence[dict[str, Any] | None] | dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Reset all `n_workers` environments in parallel."""
        if self._closed:
            raise RuntimeError("Cannot reset EnterpriseSimVecEnv after close()")

        if seeds is None:
            seed_list: list[int | None] = [None] * self.n_workers
        elif isinstance(seeds, int):
            seed_list = [seeds + i for i in range(self.n_workers)]
        else:
            seed_list = list(seeds)
            if len(seed_list) != self.n_workers:
                raise ValueError(
                    f"Expected {self.n_workers} seeds, got {len(seed_list)}"
                )

        if options is None:
            opt_list: list[dict[str, Any] | None] = [None] * self.n_workers
        elif isinstance(options, dict):
            opt_list = [dict(options) for _ in range(self.n_workers)]
        else:
            opt_list = list(options)
            if len(opt_list) != self.n_workers:
                raise ValueError(
                    f"Expected {self.n_workers} options dicts, got {len(opt_list)}"
                )

        futures = [
            self._executor.submit(env.reset, seed=s, options=o)
            for env, s, o in zip(self.envs, seed_list, opt_list, strict=True)
        ]
        results = [f.result() for f in futures]
        obs_list = [r[0] for r in results]
        info_list = [r[1] for r in results]
        self._done_flags = [False] * self.n_workers
        self._last_obs = list(obs_list)
        self._last_term = [False] * self.n_workers
        self._last_trunc = [False] * self.n_workers
        return obs_list, info_list

    def step(
        self, actions: Sequence[dict[str, Any] | str]
    ) -> tuple[list[dict[str, Any]], list[float], list[bool], list[bool], list[dict[str, Any]]]:
        """
        Step all active workers in parallel with safe heterogeneous-termination masking.

        If worker `i` already terminated/truncated on an earlier turn:
        - When `auto_reset=False` (default): returns its cached terminal observation,
          `reward=0.0`, preserved `terminated`/`truncated` flags, and `info={"already_done": True}`
          without raising `RuntimeError`.
        - When `auto_reset=True`: resets worker `i` cleanly before stepping its new episode.
        """
        if self._closed:
            raise RuntimeError("Cannot step EnterpriseSimVecEnv after close()")
        if len(actions) != self.n_workers:
            raise ValueError(
                f"Expected {self.n_workers} actions, got {len(actions)}"
            )

        def _step_worker(
            idx: int, env: EnterpriseSimRLEnv, act: dict[str, Any] | str
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            if self._done_flags[idx]:
                if not self.auto_reset:
                    cached = self._last_obs[idx] or {}
                    return (
                        cached,
                        0.0,
                        self._last_term[idx],
                        self._last_trunc[idx],
                        {"already_done": True, "worker_index": idx},
                    )
                reset_obs, reset_info = env.reset()
                self._done_flags[idx] = False
                self._last_obs[idx] = reset_obs
                self._last_term[idx] = False
                self._last_trunc[idx] = False
                obs_n, rew_n, term_n, trunc_n, info_n = env.step(act)
                info_n = dict(info_n)
                info_n["auto_reset_info"] = reset_info
                return obs_n, rew_n, term_n, trunc_n, info_n
            return env.step(act)

        futures = [
            self._executor.submit(_step_worker, idx, env, act)
            for idx, (env, act) in enumerate(zip(self.envs, actions, strict=True))
        ]
        results = [f.result() for f in futures]
        obs_list: list[dict[str, Any]] = []
        rewards: list[float] = []
        terminateds: list[bool] = []
        truncateds: list[bool] = []
        infos: list[dict[str, Any]] = []
        for idx, (obs, rew, term, trunc, info) in enumerate(results):
            obs_list.append(obs)
            rewards.append(float(rew))
            terminateds.append(bool(term))
            truncateds.append(bool(trunc))
            infos.append(info)
            self._last_obs[idx] = obs
            self._last_term[idx] = bool(term)
            self._last_trunc[idx] = bool(trunc)
            if term or trunc:
                self._done_flags[idx] = True
        return obs_list, rewards, terminateds, truncateds, infos

    def get_evaluator_summaries(self) -> list[dict[str, Any] | None]:
        """Return evaluator-only terminal summaries for each worker."""
        return [env.get_evaluator_summary() for env in self.envs]

    def close(self) -> None:
        """Close all worker environments (dropping isolated worker DBs) and executor."""
        if self._closed:
            return
        self._closed = True
        try:
            futures = [self._executor.submit(env.close) for env in self.envs]
            for f in futures:
                f.result()
        finally:
            self._executor.shutdown(wait=True)

    def __enter__(self) -> EnterpriseSimVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
