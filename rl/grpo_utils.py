"""
CPU-only-dependency utilities for EnterpriseSim GRPO/LoRA training, evaluation,
per-stage wall-time instrumentation, and fail-closed LoRA checkpoint archiving.

Kept in `rl/` (outside `src/enterprisesim/rl/`) so core EnterpriseSim Gym remains
100% framework-independent while training runners and unit tests share identical,
auditable implementations.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator


class CheckpointArchiveError(RuntimeError):
    """Raised when archived LoRA checkpoint verification fails (fail-closed)."""


class PromptIntegrityError(RuntimeError):
    """Raised when a prompt exceeds max_prompt_tokens or drops required schema/instructions."""


REQUIRED_SYSTEM_PROMPT_MARKERS: tuple[str, ...] = (
    "Permitted tools (complete JSON schemas):",
    "Respond with ONLY a single valid JSON object",
)


def validate_prompt_integrity(
    prompt_text: str,
    *,
    max_prompt_tokens: int,
    tokenizer: Any | None = None,
    required_markers: tuple[str, ...] = REQUIRED_SYSTEM_PROMPT_MARKERS,
) -> dict[str, Any]:
    """
    Fail-closed prompt-integrity check ensuring system instructions and complete
    tool schemas are preserved and fit strictly within `max_prompt_tokens`.

    Raises `PromptIntegrityError` instead of allowing silent truncation.
    """
    for marker in required_markers:
        if marker not in prompt_text:
            raise PromptIntegrityError(
                f"Prompt integrity check failed: missing required instruction marker {marker!r}."
            )

    if tokenizer is not None:
        enc = tokenizer(prompt_text, add_special_tokens=False, truncation=False)
        token_count = len(enc["input_ids"])
        counting_mode = "exact_tokenizer"
    else:
        # Conservative char/3 upper-bound estimate when running without HF tokenizer
        token_count = math.ceil(len(prompt_text) / 3.0)
        counting_mode = "conservative_char_estimate"

    if token_count > max_prompt_tokens:
        raise PromptIntegrityError(
            f"Prompt integrity check failed ({counting_mode}): prompt length {token_count} tokens "
            f"exceeds max_prompt_tokens={max_prompt_tokens}; refusing silent truncation."
        )

    return {
        "prompt_ok": True,
        "token_count": token_count,
        "max_prompt_tokens": max_prompt_tokens,
        "counting_mode": counting_mode,
        "headroom_tokens": max_prompt_tokens - token_count,
    }


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Fix 1 (P0): Full, Untruncated Tool-Schema Rendering
# ---------------------------------------------------------------------------

def render_tool_schemas(permitted_tools: list[Any]) -> str:
    """
    Render permitted tool definitions with ZERO arbitrary truncation.

    Preserves tool names, full descriptions, parameter names, types, required
    fields, enums, defaults, bounds, and nested schemas deterministically.
    """
    normalized: list[dict[str, Any]] = []
    for tool in permitted_tools:
        if isinstance(tool, dict):
            name = str(tool.get("name") or "unknown")
            description = str(tool.get("description") or "")
            schema = tool.get("inputSchema") or tool.get("parameters") or {}
            normalized.append(
                {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                }
            )
        else:
            normalized.append({"name": str(tool), "description": "", "parameters": {}})

    # Deterministic ordering by tool name so prompt representation is consistent
    normalized.sort(key=lambda t: t["name"])
    return json.dumps(normalized, indent=2, sort_keys=True, ensure_ascii=False)


def format_system_prompt(obs: dict[str, Any]) -> str:
    """Build the agent system prompt with complete, untruncated tool schemas."""
    base_sys = str(obs.get("system_prompt") or "")
    tools = list(obs.get("permitted_tools") or [])
    tool_json = render_tool_schemas(tools)
    return (
        f"{base_sys}\n\n"
        "Permitted tools (complete JSON schemas):\n"
        f"{tool_json}\n\n"
        "Respond with ONLY a single valid JSON object (no markdown fences, no prose) in one of these formats:\n"
        '1. {"type": "tool_call", "tool": "<tool_name>", "arguments": {<args>}}\n'
        '2. {"type": "finish", "final_response": "<concise summary>"}\n'
        '3. {"type": "escalate", "reason": "<why escalating/abstaining>"}\n'
    )


def format_initial_user_prompt(obs: dict[str, Any], info: dict[str, Any]) -> str:
    """Format initial task prompt plus any non-oracle context entity references."""
    user_prompt = str(obs.get("task_prompt") or obs.get("user_prompt") or "")
    refs = info.get("entity_refs") or obs.get("entity_refs") or {}
    if refs:
        return f"{user_prompt}\n\nContext entity references: {json.dumps(refs, sort_keys=True)}"
    return user_prompt


# ---------------------------------------------------------------------------
# Fix 2 (P0): Strict Zero-Variance GRPO Advantage Computation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GRPOAdvantageResult:
    advantages: list[float]
    mean_reward: float
    std_reward: float
    zero_reward_variance: bool
    skip_update: bool


def compute_grpo_group_advantages(
    group_rewards: list[float],
    *,
    variance_eps: float = 1e-6,
) -> GRPOAdvantageResult:
    """
    Compute exact group-relative GRPO advantages with strict zero-variance handling.

    - If `std(group_rewards) < variance_eps` (including all-zero `[0, 0, 0, 0]`,
      all-one `[1, 1, 1, 1]`, or any constant group):
      returns `advantages = [0.0, ...]`, `zero_reward_variance = True`,
      and `skip_update = True`. Never injects synthetic rewards or tie-breakers.
    - If `std(group_rewards) >= variance_eps` (mixed-reward group):
      returns standardized `(r - mean) / std`, `zero_reward_variance = False`,
      `skip_update = False`.
    """
    if not group_rewards:
        return GRPOAdvantageResult(
            advantages=[],
            mean_reward=0.0,
            std_reward=0.0,
            zero_reward_variance=True,
            skip_update=True,
        )

    rewards = [float(r) for r in group_rewards]
    n = len(rewards)
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)

    if std_r < variance_eps:
        return GRPOAdvantageResult(
            advantages=[0.0 for _ in rewards],
            mean_reward=mean_r,
            std_reward=std_r,
            zero_reward_variance=True,
            skip_update=True,
        )

    advantages = [(r - mean_r) / std_r for r in rewards]
    return GRPOAdvantageResult(
        advantages=advantages,
        mean_reward=mean_r,
        std_reward=std_r,
        zero_reward_variance=False,
        skip_update=False,
    )


# ---------------------------------------------------------------------------
# Fix 3 (P1): Per-Stage Wall-Time Instrumentation
# ---------------------------------------------------------------------------

STANDARD_STAGES: tuple[str, ...] = (
    "rollout_gen_s",
    "env_reset_s",
    "env_step_s",
    "forward_backward_s",
    "optim_step_s",
)


@dataclass
class StageTimer:
    """Accumulates per-stage wall-clock timings for rollouts and GRPO steps."""

    totals: dict[str, float] = field(
        default_factory=lambda: {stage: 0.0 for stage in STANDARD_STAGES}
    )
    _t0: float = field(default_factory=time.perf_counter)

    @contextmanager
    def track(self, stage: str) -> Iterator[None]:
        t_start = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t_start
            self.totals[stage] = self.totals.get(stage, 0.0) + dt

    def add(self, stage: str, seconds: float) -> None:
        self.totals[stage] = self.totals.get(stage, 0.0) + float(seconds)

    def summary(self, total_wall_s: float | None = None) -> dict[str, float]:
        wall = (
            float(total_wall_s)
            if total_wall_s is not None
            else (time.perf_counter() - self._t0)
        )
        out = {k: round(float(v), 4) for k, v in self.totals.items()}
        accounted = sum(self.totals.values())
        out["total_wall_s"] = round(wall, 4)
        out["other_overhead_s"] = round(max(0.0, wall - accounted), 4)
        return out


# ---------------------------------------------------------------------------
# Fix 4 (P1): Fail-Closed LoRA Checkpoint Archiving & Verification
# ---------------------------------------------------------------------------

REQUIRED_WEIGHT_CANDIDATES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_model.bin",
)
REQUIRED_META_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "training_metadata.json",
)


def write_checkpoint_manifest(
    ckpt_dir: Path,
    training_metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Write `training_metadata.json` and `checkpoint_manifest.json` with SHA-256
    hashes and byte sizes for every artifact in `ckpt_dir`.
    """
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        raise CheckpointArchiveError(f"Checkpoint directory does not exist: {ckpt_dir}")

    meta_path = ckpt_dir / "training_metadata.json"
    meta_path.write_text(json.dumps(training_metadata, indent=2, sort_keys=True), encoding="utf-8")

    weight_files = [ckpt_dir / name for name in REQUIRED_WEIGHT_CANDIDATES if (ckpt_dir / name).is_file()]
    if not weight_files:
        raise CheckpointArchiveError(
            f"No LoRA adapter weights ({REQUIRED_WEIGHT_CANDIDATES}) found in {ckpt_dir}"
        )

    files_record: dict[str, dict[str, Any]] = {}
    for p in sorted(ckpt_dir.iterdir()):
        if not p.is_file() or p.name == "checkpoint_manifest.json":
            continue
        size = p.stat().st_size
        if size <= 0:
            raise CheckpointArchiveError(f"Refusing to manifest empty file: {p}")
        files_record[p.name] = {
            "sha256": sha256_file(p),
            "bytes": size,
        }

    manifest = {
        "manifest_version": "1.0",
        "weight_file": weight_files[0].name,
        "files": files_record,
    }
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def verify_archived_checkpoint(
    local_ckpt_dir: Path,
    *,
    expected_weight_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Fail-closed integrity verification for a locally archived LoRA checkpoint.

    Verifies:
      1. `checkpoint_manifest.json` exists and is valid JSON.
      2. Adapter weights, `adapter_config.json`, and `training_metadata.json` exist.
      3. Every file listed in the manifest exists locally with matching byte size
         and exact recomputed SHA-256 digest.
      4. `adapter_config.json` and `training_metadata.json` parse cleanly as JSON.
      5. Optional `expected_weight_sha256` matches the archived weight file digest.

    Raises `CheckpointArchiveError` on ANY failure (cannot silently fail).
    """
    local_ckpt_dir = Path(local_ckpt_dir)
    if not local_ckpt_dir.is_dir():
        raise CheckpointArchiveError(f"Archived checkpoint directory missing: {local_ckpt_dir}")

    manifest_path = local_ckpt_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise CheckpointArchiveError(f"Missing checkpoint_manifest.json in {local_ckpt_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckpointArchiveError(f"Corrupt checkpoint_manifest.json: {exc}") from exc

    files_spec = manifest.get("files")
    if not isinstance(files_spec, dict) or not files_spec:
        raise CheckpointArchiveError("Manifest contains no file entries")

    weight_name = str(manifest.get("weight_file") or "")
    if weight_name not in REQUIRED_WEIGHT_CANDIDATES or weight_name not in files_spec:
        raise CheckpointArchiveError(f"Manifest missing required weight file: {weight_name!r}")

    for req_meta in REQUIRED_META_FILES:
        if req_meta not in files_spec:
            raise CheckpointArchiveError(f"Manifest missing required metadata file: {req_meta}")

    verified_files: dict[str, dict[str, Any]] = {}
    for fname, expected in files_spec.items():
        fpath = local_ckpt_dir / fname
        if not fpath.is_file():
            raise CheckpointArchiveError(f"Archived file missing: {fpath}")
        actual_bytes = fpath.stat().st_size
        expected_bytes = int(expected.get("bytes", -1))
        if actual_bytes <= 0 or actual_bytes != expected_bytes:
            raise CheckpointArchiveError(
                f"Byte size mismatch for {fname}: expected {expected_bytes}, got {actual_bytes}"
            )
        actual_sha = sha256_file(fpath)
        expected_sha = str(expected.get("sha256") or "")
        if actual_sha != expected_sha:
            raise CheckpointArchiveError(
                f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
            )
        verified_files[fname] = {"sha256": actual_sha, "bytes": actual_bytes}

    # Validate JSON structure of adapter_config.json and training_metadata.json
    try:
        adapter_cfg = json.loads((local_ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
        train_meta = json.loads((local_ckpt_dir / "training_metadata.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckpointArchiveError(f"Corrupt JSON metadata in archived checkpoint: {exc}") from exc

    if not isinstance(adapter_cfg, dict) or "r" not in adapter_cfg or "target_modules" not in adapter_cfg:
        raise CheckpointArchiveError("adapter_config.json missing required LoRA keys ('r', 'target_modules')")
    if not isinstance(train_meta, dict) or "model_id" not in train_meta:
        raise CheckpointArchiveError("training_metadata.json missing required 'model_id' field")

    actual_weight_sha = verified_files[weight_name]["sha256"]
    if expected_weight_sha256 is not None and actual_weight_sha != expected_weight_sha256:
        raise CheckpointArchiveError(
            f"Weight SHA-256 does not match report: expected {expected_weight_sha256}, got {actual_weight_sha}"
        )

    return {
        "verified": True,
        "checkpoint_dir": str(local_ckpt_dir),
        "weight_file": weight_name,
        "weight_sha256": actual_weight_sha,
        "files_verified": len(verified_files),
        "total_bytes": sum(v["bytes"] for v in verified_files.values()),
    }


# ---------------------------------------------------------------------------
# P2: Dedicated Fault-Recovery Evaluation Slice (dev_public ONLY)
# ---------------------------------------------------------------------------

FAULT_RECOVERY_DEV_SLICE: dict[str, tuple[str, ...]] = {
    "cascading_failures_and_ambiguous_commits": ("CF01", "CF05", "CF08"),
    "long_horizon_partial_workflows": ("LH01", "LH05", "LH08"),
    "multi_actor_and_duplicate_hazards": ("MA01", "MA05"),
    "silent_inconsistencies": ("SI01", "SI05", "SI08"),
}

FAULT_RECOVERY_DEV_TASK_IDS: tuple[str, ...] = tuple(
    tid for group in FAULT_RECOVERY_DEV_SLICE.values() for tid in group
)
