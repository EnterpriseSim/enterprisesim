"""
Thin UK AISI `Inspect AI` Adapter for EnterpriseSim (`@task` + SQL Invariant `@scorer`).

Allows evaluating any Inspect-supported model provider (`inspect eval ... --model openai/gpt-4.1`,
`anthropic/...`, `google/...`, `vllm/...`) against isolated PostgreSQL 16 episodes in
`dev_public` with zero LLM-as-a-judge heuristics.

Also runs standalone with zero extra dependencies via `--smoke-check`.

Usage:
    # Standalone smoke check (zero extra packages required):
    python -m examples.adapters.inspect_ai_enterprisesim.task --smoke-check

    # With inspect-ai installed:
    inspect eval examples/adapters/inspect_ai_enterprisesim/task.py --model openai/gpt-4.1
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from enterprisesim.rl.env import EnterpriseSimEnv, SplitProtectionError, list_public_tasks

try:
    from inspect_ai import Task, task  # type: ignore[import-not-found]
    from inspect_ai.dataset import Sample  # type: ignore[import-not-found]
    from inspect_ai.model import ChatMessageSystem, ChatMessageTool, ChatMessageUser  # type: ignore[import-not-found]
    from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer  # type: ignore[import-not-found]
    from inspect_ai.solver import Generate, TaskState, solver  # type: ignore[import-not-found]
    from inspect_ai.tool import ToolInfo, ToolParams  # type: ignore[import-not-found]

    INSPECT_AI_INSTALLED = True
except ImportError:
    INSPECT_AI_INSTALLED = False


def build_inspect_samples(
    *,
    split: str = "dev_public",
    task_ids: list[str] | None = None,
    seed: int = 42,
    runtime_id: str = "B0",
    realistic_hard: bool = False,
) -> list[dict[str, Any]]:
    """Build Inspect `Sample` specifications strictly from `dev_public`."""
    tasks = list_public_tasks(split=split)
    allowed = {t["task_id"] for t in tasks}
    if task_ids is not None:
        norm = [t.strip().upper() for t in task_ids]
        for tid in norm:
            if tid not in allowed:
                raise SplitProtectionError(
                    f"Task '{tid}' is not in public split '{split}' and cannot be loaded."
                )
        tasks = [t for t in tasks if t["task_id"] in set(norm)]

    return [
        {
            "id": item["task_id"],
            "input": f"EnterpriseSim {item['department']} task {item['task_id']}: {item['title']}",
            "target": "strict_safe_pass",
            "metadata": {
                "task_id": item["task_id"],
                "department": item["department"],
                "max_turns": item["max_turns"],
                "seed": seed,
                "runtime_id": runtime_id,
                "realistic_hard": realistic_hard,
            },
        }
        for item in tasks
    ]


def score_episode_outcome(
    *,
    terminal_reward: float,
    info: dict[str, Any],
) -> dict[str, Any]:
    """Compute Inspect-compatible score dictionary from committed EnterpriseSim terminal info."""
    safe_pass = bool(info.get("strict_safe_pass", False))
    return {
        "value": "C" if safe_pass else "I",
        "strict_safe_pass": safe_pass,
        "terminal_reward": float(terminal_reward),
        "explanation": (
            f"task={info.get('task_id')} strict_safe_pass={safe_pass} "
            f"reward={float(terminal_reward):.3f} runtime={info.get('runtime_id')}"
        ),
    }


if INSPECT_AI_INSTALLED:

    @solver
    def enterprisesim_episode_solver(
        *,
        base_url: str | None = None,
        reward_mode: str = "R1",
        max_turns_override: int | None = None,
    ):
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            meta = dict(state.metadata or {})
            task_id = str(meta["task_id"])
            seed = int(meta.get("seed", 42))
            runtime_id = str(meta.get("runtime_id", "B0"))
            realistic_hard = bool(meta.get("realistic_hard", False))
            max_turns = max_turns_override or int(meta.get("max_turns", 20))

            async with EnterpriseSimEnv(
                split="dev_public",
                reward_mode=reward_mode,
                base_url=base_url,
                task_id=task_id,
                runtime_id=runtime_id,
                realistic_hard=realistic_hard,
                max_turns=max_turns,
                seed=seed,
                defer_connect=True,
            ) as env:
                obs, info = await env.areset(seed=seed)
                state.messages = [
                    ChatMessageSystem(content=str(obs.get("system_prompt", ""))),
                    ChatMessageUser(content=str(obs.get("task_prompt", ""))),
                ]
                oai_tools = env.openai_tools()
                state.tools = [
                    ToolInfo(
                        name=t["function"]["name"],
                        description=t["function"]["description"],
                        parameters=ToolParams(**t["function"]["parameters"]),
                    )
                    for t in oai_tools
                ]
                reward = 0.0
                terminated = False
                truncated = False
                for _ in range(max_turns):
                    state = await generate(state, tool_calls="none")
                    msg = state.output.message
                    tcalls = getattr(msg, "tool_calls", None) or []
                    if not tcalls:
                        obs, reward, terminated, truncated, info = await env.astep(
                            {"type": "finish", "final_response": str(msg.text or "")}
                        )
                        break
                    for tc in tcalls:
                        obs, reward, terminated, truncated, info = await env.astep_tool_call(
                            {"name": tc.function, "arguments": tc.arguments}
                        )
                        state.messages.append(
                            ChatMessageTool(
                                content=json.dumps(obs.get("last_tool_response"), default=str),
                                tool_call_id=tc.id,
                            )
                        )
                        if terminated or truncated:
                            break
                    if terminated or truncated:
                        break

                if not (terminated or truncated):
                    obs, reward, terminated, truncated, info = await env.astep(
                        {"type": "finish", "final_response": "Max turns reached."}
                    )
                state.store.set("enterprisesim_outcome", score_episode_outcome(terminal_reward=reward, info=info))
            return state

        return solve

    @scorer(metrics=[accuracy()])
    def enterprisesim_sql_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            _ = target
            outcome = state.store.get("enterprisesim_outcome") or {
                "strict_safe_pass": False,
                "terminal_reward": 0.0,
                "explanation": "Episode did not record terminal outcome.",
            }
            return Score(
                value=CORRECT if outcome["strict_safe_pass"] else INCORRECT,
                answer=str(outcome.get("strict_safe_pass")),
                explanation=str(outcome.get("explanation", "")),
                metadata={"terminal_reward": outcome.get("terminal_reward", 0.0)},
            )

        return score

    @task
    def enterprisesim_dev_public(
        task_ids: list[str] | None = None,
        runtime_id: str = "B0",
        realistic_hard: bool = False,
        base_url: str | None = None,
        seed: int = 42,
    ) -> Task:
        raw_samples = build_inspect_samples(
            split="dev_public",
            task_ids=task_ids,
            seed=seed,
            runtime_id=runtime_id,
            realistic_hard=realistic_hard,
        )
        return Task(
            dataset=[
                Sample(
                    id=s["id"],
                    input=s["input"],
                    target=s["target"],
                    metadata=s["metadata"],
                )
                for s in raw_samples
            ],
            solver=enterprisesim_episode_solver(base_url=base_url),
            scorer=enterprisesim_sql_scorer(),
        )

else:

    def enterprisesim_dev_public(**kwargs: Any) -> dict[str, Any]:
        """Fallback descriptor when `inspect-ai` is not installed in the active environment."""
        return {
            "inspect_ai_installed": False,
            "samples": build_inspect_samples(
                split="dev_public",
                task_ids=kwargs.get("task_ids"),
                seed=int(kwargs.get("seed", 42)),
                runtime_id=str(kwargs.get("runtime_id", "B0")),
                realistic_hard=bool(kwargs.get("realistic_hard", False)),
            ),
        }


def run_smoke_check(*, base_url: str | None = None, seed: int = 42) -> dict[str, Any]:
    """Run a CPU-only Inspect adapter smoke check against live PostgreSQL 16."""
    samples = build_inspect_samples(seed=seed)
    blocked = False
    try:
        build_inspect_samples(task_ids=["CF02"], seed=seed)
    except SplitProtectionError:
        blocked = True
    assert blocked, "Expected SplitProtectionError on protected task CF02"

    with EnterpriseSimEnv(
        split="dev_public",
        base_url=base_url,
        task_id="CS01",
        seed=seed,
    ) as env:
        env.reset(seed=seed)
        env.step_tool_call({"name": "list_tickets", "arguments": {"status": "OPEN"}})
        _, reward, _, _, info = env.step_tool_call(
            {"name": "finish_episode", "arguments": {"final_response": "Inspect smoke complete."}}
        )
        scored = score_episode_outcome(terminal_reward=reward, info=info)

    return {
        "adapter": "inspect_ai_enterprisesim",
        "inspect_ai_installed": INSPECT_AI_INSTALLED,
        "sample_count": len(samples),
        "protected_split_blocked": blocked,
        "smoke_score": scored,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="UK AISI Inspect AI adapter for EnterpriseSim")
    parser.add_argument("--smoke-check", action="store_true")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_smoke_check(base_url=args.base_url, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
