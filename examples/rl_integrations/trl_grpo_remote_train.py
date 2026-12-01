"""
Upstream Hugging Face TRL (`GRPOTrainer`) Remote-HTTP Integration for EnterpriseSim RL Gym.

Connects upstream `trl.GRPOTrainer(rollout_func=..., reward_funcs=[...])` directly to
EnterpriseSim's remote HTTP environment server (`enterprisesim rl serve`) so GPU trainers
require ZERO PostgreSQL client drivers, ZERO DB credentials, and ZERO access to protected
evaluation splits (`val_controlled`, `test_held_out`, `external_reserved`, `protected/`).

Guarantees enforced on every rollout:
1. Assistant-only loss masking via TRL's `env_mask` output field (`1` exclusively on
   model-generated tokens, `0` on environment/tool-response tokens; verified by
   `enterprisesim.build_assistant_only_loss_mask`).
2. Committed SQL terminal rewards (`R0`/`R1`/`R2`) read strictly from EnterpriseSim
   (`authoritative_env_reward_func` fails closed if `env_rewards` is missing).
3. Isolated per-rollout PostgreSQL 16 worker databases managed server-side and cleaned up
   deterministically on session close.
4. Fail-closed protected split enforcement (`split="dev_public"`, `403` on `CS04`/`MA10`).
5. Post-save LoRA checkpoint manifest & SHA-256 verification (`rl/grpo_utils.py`).

CPU-only qualification (zero GPU cost, live local HTTP server + PostgreSQL 16):
    python examples/rl_integrations/trl_grpo_remote_train.py --cpu-dry-run

Live GPU training (bring any Hugging Face model; requires `trl`, `transformers`, `peft`, `torch`):
    enterprisesim rl serve --host 127.0.0.1 --port 8010 --max-sessions 8
    python examples/rl_integrations/trl_grpo_remote_train.py --train \\
        --env-url http://127.0.0.1:8010 --model Qwen/Qwen2.5-3B-Instruct --max-steps 4
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import socket
import tempfile
import threading
import time
from typing import Any, Callable, Iterator

import httpx

from enterprisesim import (
    EnterpriseSimEnv,
    SplitProtectionError,
    build_assistant_only_loss_mask,
    list_public_tasks,
)
from enterprisesim.rl.env import parse_rl_action
from rl.grpo_utils import (
    compute_grpo_group_advantages,
    format_system_prompt,
    validate_prompt_integrity,
    verify_archived_checkpoint,
    write_checkpoint_manifest,
)

PRIMARY_MODEL_ID = "Qwen/Qwen3.5-9B"
DEFAULT_FAST_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
QWEN35_SAFE_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_rl_action_payload(raw_text: str) -> dict[str, Any]:
    """
    Extract a valid EnterpriseSim RL action dict from raw LLM text.

    Handles `<think>...</think>` blocks, markdown JSON fences, or leading prose before a JSON
    object, and falls back gracefully to `{"type": "finish", "final_response": ...}` if the
    model emits non-JSON prose so real GPU rollouts never crash on syntax errors.
    """
    cleaned = _THINK_TAG_RE.sub("", raw_text or "").strip()
    try:
        return parse_rl_action(cleaned)
    except ValueError:
        pass

    # Scan for the first balanced JSON object containing a valid RL action
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            try:
                return parse_rl_action(obj)
            except ValueError:
                continue

    return {"type": "finish", "final_response": cleaned[:1000] or "No structured action emitted."}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def run_ephemeral_rl_gym_http_server(
    *, max_sessions: int = 8, idle_timeout_s: float = 300.0
) -> Iterator[str]:
    """Launch a real `uvicorn` EnterpriseSim RL Gym HTTP server for CPU qualification tests."""
    import uvicorn

    from enterprisesim.rl.server import RLGymServerConfig, create_rl_gym_app

    port = _find_free_port()
    app = create_rl_gym_app(
        RLGymServerConfig(
            max_sessions=max_sessions,
            idle_timeout_s=idle_timeout_s,
            allow_eval_split=False,
        )
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True, name=f"esim-trl-srv-{port}")
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.05)
    else:
        server.should_exit = True
        thread.join(timeout=5.0)
        raise RuntimeError(f"Ephemeral EnterpriseSim RL Gym server failed to start on {base_url}")

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)


def authoritative_env_reward_func(
    completions: list[Any],
    **kwargs: Any,
) -> list[float]:
    """
    Upstream TRL `reward_funcs` callback reading committed SQL rewards from `rollout_func`.

    Upstream `GRPOTrainer` merges every extra key returned by `rollout_func` into `kwargs`.
    Fails closed if `env_rewards` is missing so heuristic/dummy rewards can never be trained on.
    """
    env_rewards = kwargs.get("env_rewards")
    if env_rewards is None:
        raise RuntimeError(
            "authoritative_env_reward_func requires `env_rewards` from EnterpriseSim rollout_func."
        )
    if len(env_rewards) != len(completions):
        raise ValueError(
            f"Reward/completion length mismatch: {len(env_rewards)} vs {len(completions)}"
        )
    return [float(r) for r in env_rewards]


def _tokenize_simple(text: str, tokenizer: Any | None = None) -> list[int]:
    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in ids] or [int(tokenizer.eos_token_id or 1)]
    tokens = [((hash(tok) & 0x7FFF) + 10) for tok in text.split()]
    return tokens or [10]


def _encode_chat_prompt(messages: list[dict[str, str]], tokenizer: Any | None) -> list[int]:
    if tokenizer is None:
        joined = "\n".join(m.get("content", "") for m in messages)
        return _tokenize_simple(joined, None)
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    return [int(x) for x in ids] or [int(tokenizer.eos_token_id or 1)]


def build_enterprisesim_trl_rollout_func(
    *,
    env_url: str,
    reward_mode: str = "R1",
    max_turns: int = 8,
    max_prompt_tokens: int = 16384,
    max_new_tokens: int = 256,
    num_generations: int = 4,
    base_seed: int = 42,
    telemetry_sink: list[dict[str, Any]] | None = None,
    generate_turn_fn: Callable[[list[dict[str, str]], dict[str, Any], int], tuple[str, list[int], list[float]]]
    | None = None,
) -> Callable[[list[Any], Any], dict[str, Any]]:
    """
    Construct an upstream TRL `GRPOTrainer(rollout_func=...)` backed by remote HTTP EnterpriseSim.

    Returns the exact upstream TRL dict contract (`trl/trainer/grpo_trainer.py:L2352-2420`):
      - `prompt_ids`: list[list[int]]
      - `completion_ids`: list[list[int]]
      - `logprobs`: list[list[float]]
      - `env_mask`: list[list[int]]  (1 = assistant token, 0 = tool/env observation token)
      - `env_rewards`: list[float]   (committed SQL terminal reward passed to reward_funcs)
      - `episode_ids`, `strict_safe_pass`, `post_state_sha256`, `fault_activated`
    """
    step_counter = {"n": 0}

    def _rollout_func(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        tokenizer = getattr(trainer, "processing_class", None)
        eff_generations = int(getattr(trainer, "num_generations", num_generations) or num_generations)

        out_prompt_ids: list[list[int]] = []
        out_completion_ids: list[list[int]] = []
        out_logprobs: list[list[float]] = []
        out_env_mask: list[list[int]] = []
        out_rewards: list[float] = []
        out_episode_ids: list[str] = []
        out_safe_pass: list[bool] = []
        out_post_shas: list[str] = []
        out_fault_act: list[bool] = []
        step_records: list[dict[str, Any]] = []

        for slot_idx, raw_prompt in enumerate(prompts):
            if isinstance(raw_prompt, dict) and "task_id" in raw_prompt:
                task_id = str(raw_prompt["task_id"])
            elif isinstance(raw_prompt, str) and raw_prompt.strip().isalnum():
                task_id = raw_prompt.strip().upper()
            else:
                task_id = "CS01"

            group_idx = slot_idx // max(1, eff_generations)
            ep_seed = base_seed + step_counter["n"] * 100 + group_idx

            with EnterpriseSimEnv(
                base_url=env_url,
                split="dev_public",
                reward=reward_mode,
                task_id=task_id,
                max_turns=max_turns,
                seed=ep_seed,
            ) as env:
                obs, _info = env.reset(seed=ep_seed)
                sys_prompt = format_system_prompt(obs)
                usr_prompt = str(obs["task_prompt"])
                validate_prompt_integrity(
                    sys_prompt + "\n\n" + usr_prompt,
                    max_prompt_tokens=max_prompt_tokens,
                    tokenizer=tokenizer,
                )

                messages: list[dict[str, str]] = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ]
                prompt_toks = _encode_chat_prompt(messages, tokenizer)

                completion_segments: list[tuple[str, list[int]]] = []
                comp_logprobs: list[float] = []
                terminal_reward = 0.0
                terminated = False
                truncated = False
                turn = 0

                while not (terminated or truncated):
                    if generate_turn_fn is not None:
                        action_text, gen_ids, gen_lps = generate_turn_fn(messages, obs, turn)
                    else:
                        action_text, gen_ids, gen_lps = _generate_with_trl_trainer(
                            trainer, tokenizer, messages, max_new_tokens=max_new_tokens
                        )

                    if not gen_ids:
                        fallback_id = int(getattr(tokenizer, "eos_token_id", None) or 1)
                        gen_ids = [fallback_id]
                        gen_lps = [-1.0]

                    messages.append({"role": "assistant", "content": action_text})
                    completion_segments.append(("assistant", list(gen_ids)))
                    comp_logprobs.extend(float(lp) for lp in gen_lps)

                    parsed_action = extract_rl_action_payload(action_text)
                    obs, reward, terminated, truncated, _step_info = env.step(parsed_action)
                    turn += 1
                    if not (terminated or truncated) and obs.get("last_tool_response") is not None:
                        obs_text = json.dumps(obs["last_tool_response"], sort_keys=True, default=str)
                        if len(obs_text) > 6000:
                            obs_text = obs_text[:6000] + ' ... [truncated]'
                        obs_toks = _tokenize_simple(obs_text, tokenizer)
                        messages.append({"role": "tool", "content": obs_text})
                        completion_segments.append(("tool", obs_toks))
                        comp_logprobs.extend([0.0] * len(obs_toks))
                    if terminated or truncated:
                        terminal_reward = float(reward)

                mask_bundle = build_assistant_only_loss_mask(
                    completion_segments, require_assistant_tokens=True
                )
                diag = env.get_diagnostics()

                out_prompt_ids.append(prompt_toks)
                out_completion_ids.append(mask_bundle["input_ids"])
                out_logprobs.append(comp_logprobs)
                out_env_mask.append(mask_bundle["loss_mask"])
                out_rewards.append(terminal_reward)
                out_episode_ids.append(str(diag["episode_id"]))
                out_safe_pass.append(bool(diag["strict_safe_pass"]))
                out_post_shas.append(str(diag["post_state_sha256"]))
                out_fault_act.append(bool(diag["fault_activated"]))
                step_records.append(
                    {
                        "task_id": task_id,
                        "seed": ep_seed,
                        "turns": turn,
                        "reward": terminal_reward,
                        "strict_safe_pass": bool(diag["strict_safe_pass"]),
                        "invariants_all_passed": bool(diag["invariants_all_passed"]),
                        "assistant_tokens": mask_bundle["assistant_token_count"],
                        "masked_tool_tokens": mask_bundle["masked_env_token_count"],
                        "post_state_sha256": str(diag["post_state_sha256"])[:16],
                    }
                )

        if telemetry_sink is not None:
            telemetry_sink.append({"step": step_counter["n"], "rollouts": step_records})
        step_counter["n"] += 1
        return {
            "prompt_ids": out_prompt_ids,
            "completion_ids": out_completion_ids,
            "logprobs": out_logprobs,
            "env_mask": out_env_mask,
            "env_rewards": out_rewards,
            "episode_ids": out_episode_ids,
            "strict_safe_pass": out_safe_pass,
            "post_state_sha256": out_post_shas,
            "fault_activated": out_fault_act,
        }

    return _rollout_func


def _generate_with_trl_trainer(
    trainer: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 256,
) -> tuple[str, list[int], list[float]]:
    """Generate one assistant turn with token IDs & logprobs using the active TRL trainer model."""
    import torch

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model = trainer.model
    enc = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc:
        model.gradient_checkpointing_disable()
    model.eval()
    try:
        with torch.no_grad():
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
    finally:
        if was_gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if was_training:
            model.train()

    new_ids = gen_out.sequences[0, enc["input_ids"].shape[1] :].tolist()
    lps: list[float] = []
    for step_logits, tok_id in zip(gen_out.scores, new_ids, strict=True):
        log_p = torch.log_softmax(step_logits[0].float(), dim=-1)[tok_id].item()
        lps.append(float(log_p))
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return text, [int(t) for t in new_ids], lps


def run_cpu_dry_run(*, env_url: str | None = None, group_size: int = 4) -> dict[str, Any]:
    """
    Full CPU-only qualification of the upstream TRL GRPO remote-HTTP rollout contract.

    Spins up an ephemeral live `uvicorn` EnterpriseSim RL Gym HTTP server (unless `env_url`
    is supplied), runs `G=group_size` multi-turn remote rollouts against PostgreSQL 16,
    validates `env_mask` alignment, `authoritative_env_reward_func`, `SplitProtectionError`
    (HTTP 403), zero-variance GRPO advantage math, and LoRA checkpoint manifest verification.
    """

    def _run_against(url: str) -> dict[str, Any]:
        for blocked in ("CS04", "MA10"):
            try:
                EnterpriseSimEnv(base_url=url, split="dev_public", task_id=blocked)
                raise AssertionError(f"Expected SplitProtectionError for protected task {blocked}")
            except SplitProtectionError:
                pass

        def _mock_policy(
            messages: list[dict[str, str]], obs: dict[str, Any], turn: int
        ) -> tuple[str, list[int], list[float]]:
            _ = (messages, obs)
            if turn == 0:
                act = json.dumps({"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}})
            else:
                act = json.dumps({"type": "finish", "final_response": f"TRL remote dry-run turn={turn}"})
            toks = _tokenize_simple(act)
            return act, toks, [-0.25] * len(toks)

        rollout_fn = build_enterprisesim_trl_rollout_func(
            env_url=url,
            reward_mode="R1",
            max_turns=6,
            num_generations=group_size,
            base_seed=42,
            generate_turn_fn=_mock_policy,
        )

        class _DummyTrainer:
            processing_class = None
            num_generations = group_size

        prompts = [{"task_id": "CS01"} for _ in range(group_size)]
        batch = rollout_fn(prompts, _DummyTrainer())

        for req_key in ("prompt_ids", "completion_ids", "logprobs", "env_mask", "env_rewards"):
            assert req_key in batch and len(batch[req_key]) == group_size
        for c_ids, lps, mask in zip(
            batch["completion_ids"], batch["logprobs"], batch["env_mask"], strict=True
        ):
            assert len(c_ids) == len(lps) == len(mask)
            assert any(m == 1 for m in mask), "Must contain trainable assistant tokens"
            assert any(m == 0 for m in mask), "Must mask tool-response observation tokens to 0"
            for m, lp in zip(mask, lps, strict=True):
                if m == 0:
                    assert lp == 0.0, "Masked tool tokens must carry 0.0 logprob"

        rewards = authoritative_env_reward_func(
            completions=batch["completion_ids"],
            env_rewards=batch["env_rewards"],
        )
        assert rewards == batch["env_rewards"]
        adv = compute_grpo_group_advantages(rewards)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "trl_lora_smoke"
            ckpt.mkdir()
            (ckpt / "adapter_config.json").write_text(
                json.dumps({"r": 32, "lora_alpha": 64, "target_modules": list(QWEN35_SAFE_LORA_TARGETS)}),
                encoding="utf-8",
            )
            (ckpt / "adapter_model.safetensors").write_bytes(b"SAFETENSORS_DRY_RUN_PLACEHOLDER" * 16)
            write_checkpoint_manifest(
                ckpt,
                training_metadata={
                    "framework": "trl",
                    "mode": "cpu_dry_run",
                    "model_id": PRIMARY_MODEL_ID,
                },
            )
            ckpt_report = verify_archived_checkpoint(ckpt)
            assert ckpt_report["verified"] is True

        health = httpx.get(f"{url}/health", timeout=5.0).json()
        assert health["active_sessions"] == 0, f"Leaked remote sessions: {health}"

        return {
            "integration": "trl_grpo_remote_train",
            "mode": "cpu_dry_run_live_http_pg16",
            "env_url": url,
            "group_size": group_size,
            "required_trl_keys_verified": ["prompt_ids", "completion_ids", "logprobs", "env_mask"],
            "assistant_tokens_per_rollout": [sum(m) for m in batch["env_mask"]],
            "masked_tool_tokens_per_rollout": [len(m) - sum(m) for m in batch["env_mask"]],
            "env_rewards": rewards,
            "zero_variance_skip_triggered": adv.skip_update,
            "post_state_sha256_unique_count": len(set(batch["post_state_sha256"])),
            "protected_splits_blocked_http_403": ["CS04", "MA10"],
            "checkpoint_manifest_verified": ckpt_report["verified"],
            "active_sessions_after_run": health["active_sessions"],
        }

    if env_url is not None:
        return _run_against(env_url)
    with run_ephemeral_rl_gym_http_server(max_sessions=max(4, group_size)) as live_url:
        return _run_against(live_url)


def run_gpu_training(args: argparse.Namespace) -> dict[str, Any]:
    """Launch real upstream `trl.GRPOTrainer` against a running remote EnterpriseSim HTTP server."""
    import peft
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import trl
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("--train requires a CUDA GPU; use --cpu-dry-run for zero-GPU verification.")

    t0 = time.perf_counter()

    # 1. Verify protected split guard over live HTTP before training starts
    for blocked in ("CS04", "MA10"):
        try:
            EnterpriseSimEnv(base_url=args.env_url, split="dev_public", task_id=blocked)
            raise AssertionError(f"Expected SplitProtectionError for protected task {blocked}")
        except SplitProtectionError:
            pass

    pub_tasks = [t["task_id"] for t in list_public_tasks(split="dev_public")]
    selected = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else pub_tasks[:4]
    for tid in selected:
        if tid not in pub_tasks:
            raise SplitProtectionError(f"Task '{tid}' is not in dev_public.")

    # Repeat each prompt so TRL has enough samples for max_steps * group_size
    dataset_rows = [{"prompt": tid, "task_id": tid} for tid in selected * max(2, args.max_steps)]
    dataset = Dataset.from_list(dataset_rows)

    tok_kwargs: dict[str, Any] = {}
    if args.revision:
        tok_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    telemetry_sink: list[dict[str, Any]] = []
    rollout_fn = build_enterprisesim_trl_rollout_func(
        env_url=args.env_url,
        reward_mode=args.reward_mode,
        max_turns=args.max_turns,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        num_generations=args.group_size,
        base_seed=args.seed,
        telemetry_sink=telemetry_sink,
    )
    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=list(QWEN35_SAFE_LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    micro_bsz = 2 if args.group_size >= 2 and args.group_size % 2 == 0 else args.group_size
    grad_accum = max(1, args.group_size // micro_bsz)
    grpo_cfg = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        num_generations=args.group_size,
        per_device_train_batch_size=micro_bsz,
        gradient_accumulation_steps=grad_accum,
        max_completion_length=args.max_new_tokens * max(1, args.max_turns),
        learning_rate=5e-6,
        beta=0.04,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_steps=args.max_steps,
        report_to="none",
        remove_unused_columns=False,
        use_vllm=False,
    )

    model_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto"}
    if args.revision:
        model_kwargs["revision"] = args.revision
    base_model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    base_model.config.use_cache = False

    trainer = GRPOTrainer(
        model=base_model,
        processing_class=tokenizer,
        args=grpo_cfg,
        train_dataset=dataset,
        rollout_func=rollout_fn,
        reward_funcs=[authoritative_env_reward_func],
        peft_config=peft_cfg,
    )

    train_out = trainer.train()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    write_checkpoint_manifest(
        out_dir,
        training_metadata={
            "framework": "trl",
            "trl_version": trl.__version__,
            "model_id": args.model,
            "tasks": selected,
            "max_steps": args.max_steps,
            "group_size": args.group_size,
        },
    )
    ckpt_report = verify_archived_checkpoint(out_dir)

    # Verify LoRA checkpoint reloads cleanly onto base weights
    reloaded = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cpu"),
        str(out_dir),
    )
    lora_param_count = sum(p.numel() for n, p in reloaded.named_parameters() if "lora_" in n)
    del reloaded
    torch.cuda.empty_cache()

    health = httpx.get(f"{args.env_url.rstrip('/')}/health", timeout=5.0).json()
    report = {
        "integration": "trl_grpo_remote_train",
        "mode": "live_gpu_verified",
        "gpu_name": torch.cuda.get_device_name(0),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
        },
        "model_id": args.model,
        "env_url": args.env_url,
        "tasks": selected,
        "max_steps": args.max_steps,
        "group_size": args.group_size,
        "global_step": int(train_out.global_step),
        "training_loss": float(train_out.training_loss),
        "log_history": list(trainer.state.log_history),
        "rollout_steps": telemetry_sink,
        "protected_splits_blocked_http_403": ["CS04", "MA10"],
        "checkpoint_manifest_verified": bool(ckpt_report["verified"]),
        "checkpoint_reload_lora_params": int(lora_param_count),
        "active_sessions_after_run": int(health["active_sessions"]),
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }
    report_path = out_dir / "trl_gpu_verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upstream TRL GRPOTrainer + EnterpriseSim Remote HTTP RL Gym"
    )
    parser.add_argument("--cpu-dry-run", action="store_true", help="Run zero-GPU live HTTP + PG16 dry run.")
    parser.add_argument("--train", action="store_true", help="Run real GPU TRL GRPOTrainer.")
    parser.add_argument("--env-url", default=None, help="Running `enterprisesim rl serve` URL.")
    parser.add_argument("--model", default=DEFAULT_FAST_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--tasks", default="CS01,FN01,IT01,SO01")
    parser.add_argument("--reward-mode", default="R1")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-prompt-tokens", type=int, default=16384)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="checkpoints/trl_grpo_enterprisesim")
    args = parser.parse_args()

    if args.train:
        if not args.env_url:
            raise SystemExit("--train requires --env-url pointing to a running `enterprisesim rl serve`.")
        run_gpu_training(args)
    else:
        print(json.dumps(run_cpu_dry_run(env_url=args.env_url, group_size=args.group_size), indent=2))


if __name__ == "__main__":
    main()
