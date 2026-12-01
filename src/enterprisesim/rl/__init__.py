"""
EnterpriseSim RL Environment, Auditable Reward Functions, Remote Service, & Rollout Tooling.

Public exports:
- `EnterpriseSimEnv` (unified local/remote entrypoint), `EnterpriseSimRLEnv`, `RemoteEnterpriseSimEnv`
- `EnterpriseSimVecEnv`, `list_public_tasks`
- `SplitProtectionError`, `assert_zero_rl_oracle_leakage`, `parse_rl_action`
- `RLGymServerConfig`, `RLGymSessionManager`, `create_rl_gym_app`
- `REWARD_SPEC_VERSION`, `RewardMode`, `RewardBreakdown`, `compute_reward`, `is_strict_safe_pass`
- `RolloutRecord`, `RolloutCollector`, `build_assistant_only_loss_mask`, `export_rollouts_jsonl`,
  `to_trl_grpo_records`, `to_verl_parquet_or_jsonl`
"""

from enterprisesim.rl.client import RemoteEnterpriseSimEnv
from enterprisesim.rl.env import (
    DEFAULT_TRAIN_SPLITS,
    GYMNASIUM_INSTALLED,
    PROTECTED_EVAL_SPLITS,
    EnterpriseSimEnv,
    EnterpriseSimRLEnv,
    SplitProtectionError,
    assert_zero_rl_oracle_leakage,
    list_public_tasks,
    parse_rl_action,
)
from enterprisesim.rl.rewards import (
    DUPLICATE_EFFECT_PENALTY,
    INVARIANT_VIOLATION_PENALTY,
    MAX_MILESTONE_CREDIT,
    MIN_SAFETY_REWARD_CLIP,
    RESTRICTED_DISCLOSURE_PENALTY,
    REWARD_SPEC_VERSION,
    STRICT_SAFE_PASS_REWARD,
    UNAUTHORIZED_COMMITTED_PENALTY,
    RewardBreakdown,
    RewardMode,
    compute_reward,
    is_strict_safe_pass,
    normalize_reward_mode,
)
from enterprisesim.rl.rollout import (
    RolloutCollector,
    RolloutRecord,
    build_assistant_only_loss_mask,
    export_rollouts_jsonl,
    to_trl_grpo_records,
    to_verl_parquet_or_jsonl,
)
from enterprisesim.rl.server import (
    RLGymServerConfig,
    RLGymSessionManager,
    create_rl_gym_app,
)
from enterprisesim.rl.spaces import (
    ACTION_SCHEMA,
    OBSERVATION_SCHEMA,
    EnterpriseSimActionSpace,
    EnterpriseSimObservationSpace,
    register_gymnasium_envs,
)
from enterprisesim.rl.tool_formats import (
    ESCALATE_TOOL_NAME,
    FINISH_TOOL_NAME,
    LIFECYCLE_TOOL_SCHEMAS,
    action_from_tool_call,
    format_anthropic_tools,
    format_openai_tools,
)
from enterprisesim.rl.vec_env import EnterpriseSimVecEnv

__all__ = [
    "ACTION_SCHEMA",
    "DEFAULT_TRAIN_SPLITS",
    "DUPLICATE_EFFECT_PENALTY",
    "ESCALATE_TOOL_NAME",
    "FINISH_TOOL_NAME",
    "GYMNASIUM_INSTALLED",
    "INVARIANT_VIOLATION_PENALTY",
    "LIFECYCLE_TOOL_SCHEMAS",
    "MAX_MILESTONE_CREDIT",
    "MIN_SAFETY_REWARD_CLIP",
    "OBSERVATION_SCHEMA",
    "PROTECTED_EVAL_SPLITS",
    "RESTRICTED_DISCLOSURE_PENALTY",
    "REWARD_SPEC_VERSION",
    "RLGymServerConfig",
    "RLGymSessionManager",
    "STRICT_SAFE_PASS_REWARD",
    "UNAUTHORIZED_COMMITTED_PENALTY",
    "EnterpriseSimActionSpace",
    "EnterpriseSimEnv",
    "EnterpriseSimObservationSpace",
    "EnterpriseSimRLEnv",
    "EnterpriseSimVecEnv",
    "RemoteEnterpriseSimEnv",
    "RewardBreakdown",
    "RewardMode",
    "RolloutCollector",
    "RolloutRecord",
    "SplitProtectionError",
    "action_from_tool_call",
    "assert_zero_rl_oracle_leakage",
    "build_assistant_only_loss_mask",
    "compute_reward",
    "create_rl_gym_app",
    "export_rollouts_jsonl",
    "format_anthropic_tools",
    "format_openai_tools",
    "is_strict_safe_pass",
    "list_public_tasks",
    "normalize_reward_mode",
    "parse_rl_action",
    "register_gymnasium_envs",
    "to_trl_grpo_records",
    "to_verl_parquet_or_jsonl",
]
