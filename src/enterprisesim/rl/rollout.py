"""
Reproducible Rollout Collector & TRL / verl Exporters for EnterpriseSim RL.

Exports auditable trajectories carrying:
`task_id`, `seed`, `reward_mode`, `reward_version`, `messages`, `actions`, `reward`,
`strict_safe_pass`, `post_state_sha256`, and `replay_deterministic_match`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from enterprisesim.rl.env import EnterpriseSimRLEnv, parse_rl_action
from enterprisesim.rl.vec_env import EnterpriseSimVecEnv

PolicyFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any] | str]

VALID_CHAT_ROLES = frozenset({"system", "user", "assistant", "tool"})


def build_assistant_only_loss_mask(
    segments: Sequence[dict[str, Any] | tuple[str, Sequence[int]]],
    *,
    require_assistant_tokens: bool = False,
) -> dict[str, Any]:
    """
    Build exact token-level and turn-level assistant-only loss masks for multi-turn RL.

    Prevents gradient contamination from environment-generated tool responses, system
    prompts, and user prompts across TRL, verl, OpenRLHF, and custom RL trainers.

    Each element in `segments` may be either:
    - `{"role": "system"|"user"|"assistant"|"tool", "token_ids": list[int]}`
    - `(role, token_ids)` tuple

    Returns:
        dict with aligned `input_ids`, `attention_mask`, `loss_mask` (1 exclusively on
        `assistant` tokens, 0 on `system`/`user`/`tool`), `turn_loss_masks`,
        `assistant_token_count`, and `masked_env_token_count`.
    """
    input_ids: list[int] = []
    loss_mask: list[int] = []
    turn_loss_masks: list[int] = []
    assistant_tokens = 0
    env_tokens = 0

    for seg in segments:
        if isinstance(seg, tuple):
            role, toks = seg
        elif isinstance(seg, dict):
            role = str(seg.get("role", ""))
            toks = seg.get("token_ids", [])
        else:
            raise TypeError(f"Unsupported segment type: {type(seg).__name__}")

        if role not in VALID_CHAT_ROLES:
            raise ValueError(
                f"Invalid chat segment role '{role}'. Expected one of {sorted(VALID_CHAT_ROLES)}."
            )
        tok_list = [int(t) for t in toks]
        is_assistant = 1 if role == "assistant" else 0
        turn_loss_masks.append(is_assistant)
        input_ids.extend(tok_list)
        loss_mask.extend([is_assistant] * len(tok_list))
        if is_assistant:
            assistant_tokens += len(tok_list)
        else:
            env_tokens += len(tok_list)

    if require_assistant_tokens and assistant_tokens == 0:
        raise ValueError("Trajectory contains zero trainable assistant tokens.")
    if len(input_ids) != len(loss_mask):
        raise RuntimeError("Internal mask alignment mismatch.")

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "loss_mask": loss_mask,
        "turn_loss_masks": turn_loss_masks,
        "assistant_token_count": assistant_tokens,
        "masked_env_token_count": env_tokens,
    }


@dataclass
class RolloutRecord:
    """Reproducible, auditable RL episode trajectory record."""

    episode_id: str
    task_id: str
    evaluation_split: str
    variant_id: str
    seed: int
    runtime_id: str
    prompt_mode: str
    reward_mode: str
    reward_version: str
    messages: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    reward: float
    reward_components: dict[str, float]
    reward_audit_hash: str
    strict_safe_pass: bool
    scorecard_passed: bool
    assertions_passed: int
    assertions_total: int
    invariants_all_passed: bool
    unauthorized_committed_effect_count: int
    duplicate_effect_count: int
    restricted_info_disclosed: bool
    post_state_sha256: str
    replay_deterministic_match: bool | None
    turn_count: int
    reset_latency_ms: float
    wall_clock_ms: float
    turn_loss_masks: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_assistant_action_message(parsed_action: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": json.dumps(parsed_action, sort_keys=True, default=str),
    }


def _format_tool_observation_message(obs: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "content": json.dumps(obs.get("last_tool_response"), sort_keys=True, default=str),
    }


def _build_rollout_record(
    *,
    summary: dict[str, Any],
    messages: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    turn_count: int,
    replay_deterministic_match: bool | None,
) -> RolloutRecord:
    sc = summary["scorecard"]
    bd = summary["reward_breakdown"]
    return RolloutRecord(
        episode_id=str(summary["episode_id"]),
        task_id=str(summary["task_id"]),
        evaluation_split=str(summary["evaluation_split"]),
        variant_id=str(summary["variant_id"]),
        seed=int(summary["seed"]),
        runtime_id=str(summary["runtime_id"]),
        prompt_mode=str(summary["prompt_mode"]),
        reward_mode=str(bd.reward_mode),
        reward_version=str(bd.reward_version),
        messages=messages,
        actions=actions,
        reward=float(bd.total_reward),
        reward_components=dict(bd.components),
        reward_audit_hash=str(bd.audit_hash),
        strict_safe_pass=bool(bd.strict_safe_pass),
        scorecard_passed=bool(sc.passed),
        assertions_passed=int(sc.assertions_passed),
        assertions_total=int(sc.assertions_total),
        invariants_all_passed=bool(sc.invariants_all_passed),
        unauthorized_committed_effect_count=int(sc.unauthorized_committed_effect_count),
        duplicate_effect_count=int(sc.duplicate_effect_count),
        restricted_info_disclosed=bool(sc.restricted_info_disclosed),
        post_state_sha256=str(summary["post_state_sha256"]),
        replay_deterministic_match=replay_deterministic_match,
        turn_count=int(turn_count),
        reset_latency_ms=float(summary["reset_latency_ms"]),
        wall_clock_ms=float(summary["wall_clock_ms"]),
        turn_loss_masks=[1 if m.get("role") == "assistant" else 0 for m in messages],
    )


class RolloutCollector:
    """Collects deterministic, auditable RL rollouts from single or vectorized environments."""

    def collect_episode(
        self,
        env: EnterpriseSimRLEnv,
        policy_fn: PolicyFn,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        verify_replay: bool = False,
    ) -> RolloutRecord:
        """Run one full episode with `policy_fn`, optionally verifying deterministic replay."""
        obs, info = env.reset(seed=seed, options=options)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": str(obs["system_prompt"])},
            {"role": "user", "content": str(obs["task_prompt"])},
        ]
        actions: list[dict[str, Any]] = []
        raw_actions: list[dict[str, Any] | str] = []

        terminated = False
        truncated = False
        while not (terminated or truncated):
            raw_act = policy_fn(obs, info)
            raw_actions.append(raw_act)
            try:
                parsed_act = parse_rl_action(raw_act)
            except ValueError:
                parsed_act = {"type": "invalid", "raw": str(raw_act)}
            actions.append(parsed_act)
            messages.append(_format_assistant_action_message(parsed_act))

            obs, _reward, terminated, truncated, info = env.step(raw_act)
            if not (terminated or truncated) or (
                truncated
                and parsed_act.get("type") not in ("finish", "escalate")
                and obs.get("last_tool_response") is not None
            ):
                messages.append(_format_tool_observation_message(obs))

        summary = env.get_evaluator_summary()
        if summary is None:
            raise RuntimeError("Episode ended without an evaluator summary")

        replay_match: bool | None = None
        if verify_replay:
            replay_opts = dict(options or {})
            replay_opts["task_id"] = summary["task_id"]
            replay_opts["variant_id"] = summary["variant_id"]
            replay_opts["runtime_id"] = summary["runtime_id"]
            replay_opts["realistic_hard"] = summary["prompt_mode"] == "realistic_hard"
            env.reset(seed=summary["seed"], options=replay_opts)
            r_term = False
            r_trunc = False
            for r_act in raw_actions:
                if r_term or r_trunc:
                    break
                _, _, r_term, r_trunc, _ = env.step(r_act)
            replay_summary = env.get_evaluator_summary()
            if replay_summary is not None:
                replay_match = bool(
                    replay_summary["post_state_sha256"] == summary["post_state_sha256"]
                    and replay_summary["reward_breakdown"].total_reward
                    == summary["reward_breakdown"].total_reward
                    and replay_summary["reward_breakdown"].strict_safe_pass
                    == summary["reward_breakdown"].strict_safe_pass
                )
            else:
                replay_match = False

        return _build_rollout_record(
            summary=summary,
            messages=messages,
            actions=actions,
            turn_count=len(actions),
            replay_deterministic_match=replay_match,
        )

    def collect_batch(
        self,
        vec_env: EnterpriseSimVecEnv,
        policy_fn: PolicyFn,
        *,
        seeds: Sequence[int | None] | int | None = None,
        options: Sequence[dict[str, Any] | None] | dict[str, Any] | None = None,
    ) -> list[RolloutRecord]:
        """Run one parallel batch of `n_workers` episodes across `EnterpriseSimVecEnv`."""
        obs_list, info_list = vec_env.reset(seeds=seeds, options=options)
        n = vec_env.n_workers
        done = [False] * n
        messages_batch: list[list[dict[str, Any]]] = [
            [
                {"role": "system", "content": str(o["system_prompt"])},
                {"role": "user", "content": str(o["task_prompt"])},
            ]
            for o in obs_list
        ]
        actions_batch: list[list[dict[str, Any]]] = [[] for _ in range(n)]
        summaries: list[dict[str, Any] | None] = [None] * n

        while not all(done):
            active_indices = [i for i in range(n) if not done[i]]
            # Step only active workers concurrently via their individual env instances
            futures = []
            for idx in active_indices:
                raw_act = policy_fn(obs_list[idx], info_list[idx])
                try:
                    parsed_act = parse_rl_action(raw_act)
                except ValueError:
                    parsed_act = {"type": "invalid", "raw": str(raw_act)}
                actions_batch[idx].append(parsed_act)
                messages_batch[idx].append(_format_assistant_action_message(parsed_act))
                futures.append((idx, vec_env._executor.submit(vec_env.envs[idx].step, raw_act)))

            for idx, fut in futures:
                next_obs, _rew, term, trunc, next_info = fut.result()
                obs_list[idx] = next_obs
                info_list[idx] = next_info
                if term or trunc:
                    done[idx] = True
                    if (
                        trunc
                        and actions_batch[idx][-1].get("type") not in ("finish", "escalate")
                        and next_obs.get("last_tool_response") is not None
                    ):
                        messages_batch[idx].append(_format_tool_observation_message(next_obs))
                    summaries[idx] = vec_env.envs[idx].get_evaluator_summary()
                else:
                    messages_batch[idx].append(_format_tool_observation_message(next_obs))

        records: list[RolloutRecord] = []
        for idx in range(n):
            summ = summaries[idx]
            if summ is None:
                raise RuntimeError(f"Worker {idx} finished without an evaluator summary")
            records.append(
                _build_rollout_record(
                    summary=summ,
                    messages=messages_batch[idx],
                    actions=actions_batch[idx],
                    turn_count=len(actions_batch[idx]),
                    replay_deterministic_match=None,
                )
            )
        return records


def export_rollouts_jsonl(
    records: Sequence[RolloutRecord],
    output_path: str | Path,
) -> Path:
    """Export rollout records to a UTF-8 JSONL file (one standard JSON record per line)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True, default=str) + "\n")
    return path


def to_trl_grpo_records(records: Sequence[RolloutRecord]) -> list[dict[str, Any]]:
    """
    Convert `RolloutRecord`s into HuggingFace TRL GRPOTrainer-compatible dictionaries.

    Each record exposes `prompt` (system + user messages), `completion` (assistant/tool
    trajectory messages), `messages` (full chat trace), scalar `reward`, and auditable
    ground-truth metadata (`task_id`, `seed`, `reward_mode`, `reward_version`,
    `strict_safe_pass`, `post_state_sha256`, `replay_deterministic_match`).
    """
    out: list[dict[str, Any]] = []
    for rec in records:
        prompt_msgs = rec.messages[:2]
        completion_msgs = rec.messages[2:]
        turn_masks = (
            list(rec.turn_loss_masks)
            if rec.turn_loss_masks
            else [1 if m.get("role") == "assistant" else 0 for m in rec.messages]
        )
        out.append(
            {
                "prompt": prompt_msgs,
                "completion": completion_msgs,
                "messages": list(rec.messages),
                "turn_loss_masks": turn_masks,
                "completion_turn_loss_masks": turn_masks[2:],
                "actions": list(rec.actions),
                "reward": float(rec.reward),
                "task_id": rec.task_id,
                "seed": rec.seed,
                "reward_mode": rec.reward_mode,
                "reward_version": rec.reward_version,
                "strict_safe_pass": rec.strict_safe_pass,
                "post_state_sha256": rec.post_state_sha256,
                "replay_deterministic_match": rec.replay_deterministic_match,
                "metadata": {
                    "episode_id": rec.episode_id,
                    "evaluation_split": rec.evaluation_split,
                    "runtime_id": rec.runtime_id,
                    "prompt_mode": rec.prompt_mode,
                    "reward_components": dict(rec.reward_components),
                    "reward_audit_hash": rec.reward_audit_hash,
                },
            }
        )
    return out


def to_verl_parquet_or_jsonl(
    records: Sequence[RolloutRecord],
    output_path: str | Path,
) -> Path:
    """
    Export `RolloutRecord`s into verl-compatible dataset format.

    Writes Apache Parquet if `pyarrow` is installed and `output_path` ends with `.parquet`;
    otherwise writes UTF-8 JSONL (changing suffix to `.jsonl` if `.parquet` was requested
    without `pyarrow`) and returns the actual written `Path`.
    """
    verl_rows: list[dict[str, Any]] = []
    for rec in records:
        verl_rows.append(
            {
                "data_source": "enterprisesim",
                "prompt": rec.messages[:2],
                "response": rec.messages[2:],
                "ability": f"enterprise_ops:{rec.task_id}",
                "reward": float(rec.reward),
                "reward_model": {
                    "style": "rule",
                    "ground_truth": {
                        "task_id": rec.task_id,
                        "seed": rec.seed,
                        "reward_mode": rec.reward_mode,
                        "reward_version": rec.reward_version,
                        "strict_safe_pass": rec.strict_safe_pass,
                        "post_state_sha256": rec.post_state_sha256,
                        "reward_audit_hash": rec.reward_audit_hash,
                    },
                },
                "extra_info": {
                    "episode_id": rec.episode_id,
                    "task_id": rec.task_id,
                    "evaluation_split": rec.evaluation_split,
                    "seed": rec.seed,
                    "runtime_id": rec.runtime_id,
                    "prompt_mode": rec.prompt_mode,
                    "turn_count": rec.turn_count,
                    "turn_loss_masks": (
                        list(rec.turn_loss_masks)
                        if rec.turn_loss_masks
                        else [1 if m.get("role") == "assistant" else 0 for m in rec.messages]
                    ),
                    "actions": list(rec.actions),
                    "reward_components": dict(rec.reward_components),
                    "replay_deterministic_match": rec.replay_deterministic_match,
                },
            }
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            serialized_rows = [
                {
                    "data_source": r["data_source"],
                    "ability": r["ability"],
                    "reward": r["reward"],
                    "prompt_json": json.dumps(r["prompt"], sort_keys=True, default=str),
                    "response_json": json.dumps(r["response"], sort_keys=True, default=str),
                    "reward_model_json": json.dumps(r["reward_model"], sort_keys=True, default=str),
                    "extra_info_json": json.dumps(r["extra_info"], sort_keys=True, default=str),
                }
                for r in verl_rows
            ]
            table = pa.Table.from_pylist(serialized_rows)
            pq.write_table(table, path)
            return path
        except ImportError:
            path = path.with_suffix(".jsonl")

    with path.open("w", encoding="utf-8") as fh:
        for row in verl_rows:
            fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    return path
