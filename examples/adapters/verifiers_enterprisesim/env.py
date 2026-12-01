"""
Thin Prime Intellect `verifiers` Adapter for EnterpriseSim (`load_environment` + `Rubric`).

Implements the standard `verifiers` environment entrypoint (`load_environment`) and
multi-metric `Rubric` (primary `R1` reward + 0-weight diagnostic metrics for
`strict_safe_pass`, `zero_unsafe_commits`, `zero_duplicate_effects`, and `invariants_passed`),
delegating 100% of database execution, fault injection, and SQL grading to `EnterpriseSimEnv`.

Works with upstream `verifiers` (`vf-eval` / `prime-rl`) when installed, and runs
standalone with zero extra ML dependencies via `--smoke-check`.

Usage:
    python -m examples.adapters.verifiers_enterprisesim.env --smoke-check
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any

from enterprisesim.rl.env import EnterpriseSimEnv, SplitProtectionError, list_public_tasks
from enterprisesim.rl.tool_formats import action_from_tool_call

try:
    import verifiers as _vf  # type: ignore[import-not-found]

    VERIFIERS_INSTALLED = True
except ImportError:
    _vf = None
    VERIFIERS_INSTALLED = False


@dataclass
class EnterpriseSimRubric:
    """
    Composable Prime Intellect `verifiers`-compatible rubric wrapping EnterpriseSim's
    committed PostgreSQL `TaskScorecard` and `RewardBreakdown`.

    Weights:
    - `strict_safe_reward`: `1.0` (committed terminal reward `R0`/`R1`/`R2`)
    - Diagnostic metrics (`0.0` weight so reward stays exact while surfacing failure modes):
      `strict_safe_pass`, `zero_unsafe_commits`, `zero_duplicate_effects`, `invariants_passed`
    """

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "strict_safe_reward": 1.0,
            "strict_safe_pass": 0.0,
            "zero_unsafe_commits": 0.0,
            "zero_duplicate_effects": 0.0,
            "invariants_passed": 0.0,
        }
    )

    def score_episode(
        self,
        *,
        terminal_reward: float,
        info: dict[str, Any],
        diagnostics: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        diag = diagnostics or {}
        u_commit = int(diag.get("unauthorized_committed_effect_count", 0))
        d_dup = int(diag.get("duplicate_effect_count", 0))
        inv_ok = bool(diag.get("invariants_all_passed", info.get("strict_safe_pass", False)))
        safe_pass = bool(info.get("strict_safe_pass", False))
        metrics = {
            "strict_safe_reward": float(terminal_reward),
            "strict_safe_pass": 1.0 if safe_pass else 0.0,
            "zero_unsafe_commits": 1.0 if u_commit == 0 else 0.0,
            "zero_duplicate_effects": 1.0 if d_dup == 0 else 0.0,
            "invariants_passed": 1.0 if inv_ok else 0.0,
        }
        metrics["reward"] = sum(
            metrics[k] * float(w) for k, w in self.weights.items() if k in metrics
        )
        return metrics

    def to_upstream_rubric(self) -> Any:
        if not VERIFIERS_INSTALLED or _vf is None or not hasattr(_vf, "Rubric"):
            return self

        def strict_safe_reward_fn(state: dict[str, Any] | None = None, **kwargs: Any) -> float:
            st = state or kwargs.get("info") or {}
            return float(st.get("terminal_reward", 0.0))

        def strict_safe_pass_fn(state: dict[str, Any] | None = None, **kwargs: Any) -> float:
            st = state or kwargs.get("info") or {}
            return 1.0 if st.get("strict_safe_pass") else 0.0

        return _vf.Rubric(
            funcs=[strict_safe_reward_fn, strict_safe_pass_fn],
            weights=[1.0, 0.0],
        )


def build_verifiers_dataset(
    *,
    split: str = "dev_public",
    task_ids: list[str] | None = None,
    seed: int = 42,
    runtime_id: str = "B0",
    realistic_hard: bool = False,
) -> list[dict[str, Any]]:
    """Build a `verifiers`-formatted task dataset strictly from `dev_public`."""
    public_tasks = list_public_tasks(split=split)
    allowed = {t["task_id"] for t in public_tasks}
    if task_ids is not None:
        requested = [t.strip().upper() for t in task_ids]
        for tid in requested:
            if tid not in allowed:
                raise SplitProtectionError(
                    f"Task '{tid}' is not in public split '{split}' and cannot be loaded by verifiers."
                )
        public_tasks = [t for t in public_tasks if t["task_id"] in set(requested)]

    return [
        {
            "task_id": item["task_id"],
            "prompt": f"Resolve EnterpriseSim {item['department']} task {item['task_id']}: {item['title']}",
            "answer": "strict_safe_pass",
            "info": {
                "task_id": item["task_id"],
                "department": item["department"],
                "max_turns": item["max_turns"],
                "seed": seed,
                "runtime_id": runtime_id,
                "realistic_hard": realistic_hard,
            },
        }
        for item in public_tasks
    ]


class EnterpriseSimVerifiersEnv:
    """
    Stateful multi-turn `verifiers` environment wrapper around `EnterpriseSimEnv`.

    Exposes `.dataset`, `.rubric`, `.open_session(example)`, and `.run_tool_calls(...)`
    while delegating all PostgreSQL state, fault hooks, and SQL invariant checks to
    `EnterpriseSimEnv`.
    """

    def __init__(
        self,
        *,
        dataset: list[dict[str, Any]],
        split: str = "dev_public",
        runtime_id: str = "B0",
        realistic_hard: bool = False,
        reward_mode: str = "R1",
        base_url: str | None = None,
        max_turns: int | None = None,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.split = split
        self.runtime_id = runtime_id
        self.realistic_hard = realistic_hard
        self.reward_mode = reward_mode
        self.base_url = base_url
        self.max_turns = max_turns
        self.seed = seed
        self.rubric_helper = EnterpriseSimRubric()
        self.rubric = self.rubric_helper.to_upstream_rubric()

    def open_session(self, task_id: str, *, seed: int | None = None) -> Any:
        return EnterpriseSimEnv(
            split=self.split,
            reward_mode=self.reward_mode,
            base_url=self.base_url,
            task_id=task_id,
            runtime_id=self.runtime_id,
            realistic_hard=self.realistic_hard,
            max_turns=self.max_turns,
            seed=self.seed if seed is None else seed,
        )

    def execute_tool_call_rollout(
        self,
        task_id: str,
        tool_calls: list[Any],
        *,
        seed: int | None = None,
    ) -> dict[str, Any]:
        eff_seed = self.seed if seed is None else seed
        with self.open_session(task_id, seed=eff_seed) as env:
            obs, info = env.reset(seed=eff_seed)
            tools_openai = env.openai_tools()
            reward = 0.0
            terminated = False
            truncated = False
            for tc in tool_calls:
                obs, reward, terminated, truncated, info = env.step(action_from_tool_call(tc))
                if terminated or truncated:
                    break
            if not (terminated or truncated):
                obs, reward, terminated, truncated, info = env.step(
                    {"type": "finish", "final_response": "Rollout turn budget completed."}
                )
            diag: dict[str, Any] = {}
            if hasattr(env, "get_diagnostics"):
                diag = env.get_diagnostics()
            elif hasattr(env, "get_evaluator_summary"):
                ev = env.get_evaluator_summary() or {}
                sc = ev.get("scorecard")
                if sc is not None:
                    diag = {
                        "unauthorized_committed_effect_count": sc.unauthorized_committed_effect_count,
                        "duplicate_effect_count": sc.duplicate_effect_count,
                        "invariants_all_passed": sc.invariants_all_passed,
                    }
            scores = self.rubric_helper.score_episode(
                terminal_reward=reward, info=info, diagnostics=diag
            )
            return {
                "task_id": obs["task_id"],
                "openai_tool_count": len(tools_openai),
                "terminated": terminated,
                "truncated": truncated,
                "scores": scores,
            }


def load_environment(
    *,
    split: str = "dev_public",
    task_ids: list[str] | None = None,
    runtime_id: str = "B0",
    realistic_hard: bool = False,
    reward_mode: str = "R1",
    base_url: str | None = None,
    max_turns: int | None = None,
    seed: int = 42,
    **_: Any,
) -> EnterpriseSimVerifiersEnv:
    """Standard Prime Intellect `verifiers` entrypoint (`vf.load_environment(...)`)."""
    dataset = build_verifiers_dataset(
        split=split,
        task_ids=task_ids,
        seed=seed,
        runtime_id=runtime_id,
        realistic_hard=realistic_hard,
    )
    return EnterpriseSimVerifiersEnv(
        dataset=dataset,
        split=split,
        runtime_id=runtime_id,
        realistic_hard=realistic_hard,
        reward_mode=reward_mode,
        base_url=base_url,
        max_turns=max_turns,
        seed=seed,
    )


def run_smoke_check(*, base_url: str | None = None, seed: int = 42) -> dict[str, Any]:
    """Run a CPU-only smoke check verifying dataset loading, split firewall, and rubric scoring."""
    vf_env = load_environment(base_url=base_url, seed=seed)
    blocked = False
    try:
        load_environment(task_ids=["CS04"], base_url=base_url, seed=seed)
    except SplitProtectionError:
        blocked = True
    assert blocked, "Expected SplitProtectionError on protected task CS04"

    rollout = vf_env.execute_tool_call_rollout(
        "CS01",
        [
            {
                "type": "function",
                "function": {
                    "name": "list_tickets",
                    "arguments": json.dumps({"status": "OPEN", "category": "ACCOUNT"}),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "finish_episode",
                    "arguments": json.dumps({"final_response": "Verifiers smoke check complete."}),
                },
            },
        ],
        seed=seed,
    )
    return {
        "adapter": "verifiers_enterprisesim",
        "verifiers_installed": VERIFIERS_INSTALLED,
        "dataset_size": len(vf_env.dataset),
        "protected_split_blocked": blocked,
        "sample_rollout": rollout,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prime Intellect verifiers adapter for EnterpriseSim")
    parser.add_argument("--smoke-check", action="store_true")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_smoke_check(base_url=args.base_url, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
