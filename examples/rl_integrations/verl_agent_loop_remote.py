"""
Upstream `verl` `AgentLoopBase` Async Multi-Turn Integration for EnterpriseSim RL Gym.

Matches the exact upstream `volcengine/verl` V1 AgentLoop contract
(`verl/experimental/agent_loop/agent_loop.py:L79-290`):
- Subclasses real `verl.experimental.agent_loop.agent_loop.AgentLoopBase` when `verl` is
  installed (with a protocol-identical fallback base class for CPU-only CPU environments).
- Implements `async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput`
  using EnterpriseSim's native async remote HTTP client (`await env.areset()`, `await env.astep()`,
  `await env.aget_diagnostics()`, `await env.aclose()`).
- Emits exact token-level `response_mask` (`1` exclusively on LLM-generated assistant tokens,
  `0` on environment/tool-response tokens via `enterprisesim.build_assistant_only_loss_mask`).
- Enforces server-side `dev_public` split protection, per-session PostgreSQL 16 isolation,
  and deterministic `post_state_sha256` verification.

CPU-only async multi-worker qualification (zero GPU cost, live HTTP server + PG16):
    python examples/rl_integrations/verl_agent_loop_remote.py --cpu-dry-run

Live GPU verification with real upstream `verl` + CUDA actor update:
    enterprisesim rl serve --host 127.0.0.1 --port 8010 --max-sessions 8
    python examples/rl_integrations/verl_agent_loop_remote.py --train \\
        --env-url http://127.0.0.1:8010 --model Qwen/Qwen2.5-3B-Instruct --max-steps 2
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
import time
from typing import Any, ClassVar

import httpx

from enterprisesim import (
    EnterpriseSimEnv,
    SplitProtectionError,
    build_assistant_only_loss_mask,
    list_public_tasks,
)
from examples.rl_integrations.trl_grpo_remote_train import (
    DEFAULT_FAST_MODEL_ID,
    QWEN35_SAFE_LORA_TARGETS,
    extract_rl_action_payload,
    run_ephemeral_rl_gym_http_server,
)
from rl.grpo_utils import (
    format_system_prompt,
    validate_prompt_integrity,
    verify_archived_checkpoint,
    write_checkpoint_manifest,
)

try:  # Optional upstream verl import - never required in core CPU installs
    from verl.experimental.agent_loop.agent_loop import (  # type: ignore[import-not-found]
        AgentLoopBase as _UpstreamAgentLoopBase,
        AgentLoopMetrics as _UpstreamAgentLoopMetrics,
        AgentLoopOutput as _UpstreamAgentLoopOutput,
    )

    VERL_INSTALLED = True
except ImportError:
    VERL_INSTALLED = False

    @dataclass
    class _UpstreamAgentLoopMetrics:  # type: ignore[no-redef]
        generate_sequences: float = 0.0
        tool_calls: float = 0.0
        compute_score: float = 0.0
        num_preempted: int = -1

    @dataclass
    class _UpstreamAgentLoopOutput:  # type: ignore[no-redef]
        prompt_ids: list[int]
        response_ids: list[int]
        response_mask: list[int]
        response_logprobs: list[float] | None = None
        routed_experts: Any = None
        multi_modal_data: dict[str, Any] | None = None
        reward_score: float | None = None
        num_turns: int = 0
        metrics: _UpstreamAgentLoopMetrics = field(default_factory=_UpstreamAgentLoopMetrics)
        extra_fields: dict[str, Any] = field(default_factory=dict)

    class _UpstreamAgentLoopBase:  # type: ignore[no-redef]
        merges_context_messages: ClassVar[bool] = False

        def __init__(
            self,
            trainer_config: Any = None,
            server_manager: Any = None,
            tokenizer: Any = None,
            processor: Any = None,
            dataset_cls: Any = None,
            data_config: Any = None,
            hf_model_type: str | None = None,
            **kwargs: Any,
        ) -> None:
            self.config = getattr(trainer_config, "config", trainer_config)
            self.server_manager = server_manager
            self.tokenizer = tokenizer
            self.processor = processor
            self.dataset_cls = dataset_cls
            self.data_config = getattr(data_config, "config", data_config)


def _encode_text(text: str, tokenizer: Any | None = None) -> list[int]:
    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in ids] or [int(tokenizer.eos_token_id or 1)]
    toks = [((hash(w) & 0x7FFF) + 10) for w in text.split()]
    return toks or [10]


def _encode_chat_prompt(messages: list[dict[str, str]], tokenizer: Any | None = None) -> list[int]:
    if tokenizer is None:
        return _encode_text("\n".join(m.get("content", "") for m in messages), None)
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return _encode_text(rendered, tokenizer)


class EnterpriseSimVerlRemoteAgentLoop(_UpstreamAgentLoopBase):  # type: ignore[misc]
    """
    Upstream `verl` `AgentLoopBase` implementation driving remote HTTP EnterpriseSim sessions.

    In distributed `verl` Ray workers, `self.server_manager.generate(...)` dispatches async
    generation requests to vLLM/SGLang while `await env.astep(...)` executes against the
    decoupled CPU/PostgreSQL 16 `enterprisesim rl serve` cluster.
    """

    merges_context_messages: ClassVar[bool] = True

    def __init__(
        self,
        trainer_config: Any = None,
        server_manager: Any = None,
        tokenizer: Any = None,
        processor: Any = None,
        dataset_cls: Any = None,
        data_config: Any = None,
        hf_model_type: str | None = None,
        *,
        env_url: str = "http://127.0.0.1:8010",
        reward_mode: str = "R1",
        max_turns: int = 8,
        max_prompt_tokens: int = 16384,
        **kwargs: Any,
    ) -> None:
        super_trainer_cfg = trainer_config
        super_data_cfg = data_config
        if VERL_INSTALLED:
            from types import SimpleNamespace

            if super_trainer_cfg is None:
                super_trainer_cfg = SimpleNamespace(
                    config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout={}))
                )
            if super_data_cfg is None:
                super_data_cfg = SimpleNamespace(config={})

        if VERL_INSTALLED and tokenizer is None:
            # Allow --cpu-dry-run without a HF tokenizer even when upstream verl is installed
            self.config = super_trainer_cfg.config
            self.server_manager = server_manager
            self.tokenizer = None
            self.processor = processor
            self.dataset_cls = dataset_cls
            self.data_config = super_data_cfg.config
        else:
            super().__init__(
                trainer_config=super_trainer_cfg,
                server_manager=server_manager,
                tokenizer=tokenizer,
                processor=processor,
                dataset_cls=dataset_cls,
                data_config=super_data_cfg,
                hf_model_type=hf_model_type,
                **kwargs,
            )
        self.env_url = env_url.rstrip("/")
        self.reward_mode = reward_mode
        self.max_turns = int(max_turns)
        self.max_prompt_tokens = int(max_prompt_tokens)

    async def _generate_turn(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        messages: list[dict[str, str]],
        obs: dict[str, Any],
        sampling_params: dict[str, Any],
    ) -> tuple[str, list[int], list[float]]:
        """Dispatch one async generation call to upstream `verl` `LLMServerClient`."""
        if self.server_manager is None:
            raise RuntimeError("server_manager must be configured to generate assistant turns.")
        out = await self.server_manager.generate(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            messages=messages,
            obs=obs,
        )
        token_ids = [int(t) for t in out.token_ids]
        logprobs = (
            [float(x) for x in out.log_probs]
            if getattr(out, "log_probs", None) is not None
            else [0.0] * len(token_ids)
        )
        if not token_ids:
            fallback_id = int(getattr(self.tokenizer, "eos_token_id", None) or 1)
            token_ids = [fallback_id]
            logprobs = [-1.0]
        if getattr(out, "text", None) is not None:
            text = str(out.text)
        elif self.tokenizer is not None:
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        else:
            raise RuntimeError("Generation output must supply `text` or a tokenizer.")
        return text, token_ids, logprobs

    async def run(
        self,
        sampling_params: dict[str, Any],
        **kwargs: Any,
    ) -> _UpstreamAgentLoopOutput:
        """Execute one full async multi-turn episode returning upstream `AgentLoopOutput`."""
        task_id = str(kwargs.get("task_id", "CS01"))
        seed = int(kwargs.get("seed", 42))
        request_id = str(kwargs.get("request_id", f"verl-{task_id.lower()}-{seed}"))
        async_http_client = kwargs.get("async_http_client")

        gen_time_s = 0.0
        tool_time_s = 0.0
        t_start = time.perf_counter()

        async with EnterpriseSimEnv(
            base_url=self.env_url,
            async_http_client=async_http_client,
            defer_connect=True,
            split="dev_public",
            reward=self.reward_mode,
            task_id=task_id,
            max_turns=self.max_turns,
            seed=seed,
        ) as env:
            obs, _info = await env.areset(seed=seed)
            sys_prompt = format_system_prompt(obs)
            usr_prompt = str(obs["task_prompt"])
            validate_prompt_integrity(
                sys_prompt + "\n\n" + usr_prompt,
                max_prompt_tokens=self.max_prompt_tokens,
                tokenizer=self.tokenizer,
            )

            messages: list[dict[str, str]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": usr_prompt},
            ]
            prompt_ids = _encode_chat_prompt(messages, self.tokenizer)
            running_ids = list(prompt_ids)

            response_segments: list[tuple[str, list[int]]] = []
            response_logprobs: list[float] = []
            terminated = False
            truncated = False
            terminal_reward = 0.0
            turns = 0

            while not (terminated or truncated):
                t_g = time.perf_counter()
                action_text, gen_ids, gen_lps = await self._generate_turn(
                    request_id=f"{request_id}-t{turns}",
                    prompt_ids=running_ids,
                    messages=messages,
                    obs=obs,
                    sampling_params=sampling_params,
                )
                gen_time_s += time.perf_counter() - t_g

                messages.append({"role": "assistant", "content": action_text})
                response_segments.append(("assistant", gen_ids))
                response_logprobs.extend(gen_lps)
                running_ids.extend(gen_ids)

                parsed_action = extract_rl_action_payload(action_text)
                t_tool = time.perf_counter()
                obs, reward, terminated, truncated, _step_info = await env.astep(parsed_action)
                tool_time_s += time.perf_counter() - t_tool
                turns += 1

                if not (terminated or truncated) and obs.get("last_tool_response") is not None:
                    obs_text = json.dumps(obs["last_tool_response"], sort_keys=True, default=str)
                    if len(obs_text) > 6000:
                        obs_text = obs_text[:6000] + ' ... [truncated]'
                    obs_ids = _encode_text(obs_text, self.tokenizer)
                    messages.append({"role": "tool", "content": obs_text})
                    response_segments.append(("tool", obs_ids))
                    response_logprobs.extend([0.0] * len(obs_ids))
                    running_ids.extend(obs_ids)

                if terminated or truncated:
                    terminal_reward = float(reward)

            t_score = time.perf_counter()
            diag = await env.aget_diagnostics()
            score_time_s = time.perf_counter() - t_score

        mask_bundle = build_assistant_only_loss_mask(
            response_segments, require_assistant_tokens=True
        )
        metrics = _UpstreamAgentLoopMetrics(
            generate_sequences=round(gen_time_s, 4),
            tool_calls=round(tool_time_s, 4),
            compute_score=round(score_time_s, 4),
        )
        return _UpstreamAgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=mask_bundle["input_ids"],
            response_mask=mask_bundle["loss_mask"],
            response_logprobs=response_logprobs,
            reward_score=terminal_reward,
            num_turns=len(messages),
            metrics=metrics,
            extra_fields={
                "task_id": diag["task_id"],
                "episode_id": diag["episode_id"],
                "seed": seed,
                "strict_safe_pass": bool(diag["strict_safe_pass"]),
                "invariants_all_passed": bool(diag["invariants_all_passed"]),
                "fault_activated": bool(diag["fault_activated"]),
                "post_state_sha256": str(diag["post_state_sha256"]),
                "wall_clock_s": round(time.perf_counter() - t_start, 4),
                "assistant_token_count": mask_bundle["assistant_token_count"],
                "masked_env_token_count": mask_bundle["masked_env_token_count"],
                "verl_installed": VERL_INSTALLED,
            },
        )


class _MockAsyncLLMServerManager:
    """Async stand-in for `verl` `LLMServerClient` during CPU-only CPU dry-run qualification."""

    @dataclass
    class _TokenOutput:
        text: str
        token_ids: list[int]
        log_probs: list[float]

    async def generate(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        messages: list[dict[str, str]],
        obs: dict[str, Any],
    ) -> _TokenOutput:
        _ = (request_id, prompt_ids, sampling_params, messages)
        if obs["turn_index"] == 0:
            tool = obs["permitted_tools"][0]["name"] if obs.get("permitted_tools") else "list_tickets"
            if tool == "get_ticket":
                tool = "list_tickets" if any(t["name"] == "list_tickets" for t in obs["permitted_tools"]) else tool
            args = {"status": "OPEN"} if tool == "list_tickets" else {}
            text = json.dumps({"type": "tool_call", "tool": tool, "arguments": args})
        else:
            text = json.dumps({"type": "finish", "final_response": "verl async dry-run complete."})
        ids = _encode_text(text)
        return self._TokenOutput(text=text, token_ids=ids, log_probs=[-0.2] * len(ids))


class _LocalHFAsyncLLMServerManager:
    """CUDA Hugging Face async LLMServerManager bridge for single-GPU `verl` verification."""

    @dataclass
    class _TokenOutput:
        text: str
        token_ids: list[int]
        log_probs: list[float]

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._gpu_lock = asyncio.Lock()

    async def generate(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        messages: list[dict[str, str]],
        obs: dict[str, Any],
    ) -> _TokenOutput:
        _ = (request_id, prompt_ids, obs)
        import torch

        def _sync_gen() -> tuple[str, list[int], list[float]]:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            enc = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
            was_training = self.model.training
            was_gc = bool(getattr(self.model, "is_gradient_checkpointing", False))
            if was_gc:
                self.model.gradient_checkpointing_disable()
            self.model.eval()
            try:
                with torch.no_grad():
                    gen_out = self.model.generate(
                        **enc,
                        max_new_tokens=int(sampling_params.get("max_tokens", 192)),
                        do_sample=True,
                        temperature=float(sampling_params.get("temperature", 0.7)),
                        top_p=float(sampling_params.get("top_p", 0.95)),
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=True,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    )
            finally:
                if was_gc:
                    self.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                if was_training:
                    self.model.train()

            new_ids = gen_out.sequences[0, enc["input_ids"].shape[1] :].tolist()
            lps: list[float] = []
            for step_logits, tok_id in zip(gen_out.scores, new_ids, strict=True):
                lps.append(float(torch.log_softmax(step_logits[0].float(), dim=-1)[tok_id].item()))
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            return text, [int(t) for t in new_ids], lps

        async with self._gpu_lock:
            text, ids, lps = await asyncio.to_thread(_sync_gen)
        return self._TokenOutput(text=text, token_ids=ids, log_probs=lps)


async def run_cpu_dry_run_async(
    *, env_url: str | None = None, concurrency: int = 4
) -> dict[str, Any]:
    """
    Execute `concurrency` parallel async `AgentLoop.run()` rollouts over live HTTP + PG16.

    Verifies:
    - Concurrent isolated PostgreSQL 16 worker sessions (`asyncio.gather`)
    - Exact token-level `response_mask` (1 = assistant, 0 = tool obs)
    - Protected split firewall (`CS04`, `MA10` -> `SplitProtectionError` / HTTP 403)
    - Zero leaked sessions after teardown (`active_sessions == 0`)
    """

    async def _exec(url: str) -> dict[str, Any]:
        for blocked in ("CS04", "MA10"):
            try:
                async with EnterpriseSimEnv(
                    base_url=url, split="dev_public", task_id=blocked, defer_connect=True
                ) as env:
                    await env.areset(seed=42)
                raise AssertionError(f"Expected SplitProtectionError for {blocked}")
            except SplitProtectionError:
                pass

        loop = EnterpriseSimVerlRemoteAgentLoop(
            server_manager=_MockAsyncLLMServerManager(),
            env_url=url,
            reward_mode="R1",
            max_turns=6,
        )
        tasks = ["CS01", "SO01", "FN01", "IT01"][:concurrency]
        outputs = await asyncio.gather(
            *(
                loop.run(
                    sampling_params={"temperature": 0.7, "max_tokens": 256},
                    task_id=tid,
                    seed=42,
                    request_id=f"verl-dry-{i}",
                )
                for i, tid in enumerate(tasks)
            )
        )

        for out in outputs:
            assert len(out.response_ids) == len(out.response_mask) == len(out.response_logprobs or [])
            assert any(m == 1 for m in out.response_mask)
            assert any(m == 0 for m in out.response_mask)
            assert out.extra_fields["invariants_all_passed"] is True
            assert len(out.extra_fields["post_state_sha256"]) == 64

        health = httpx.get(f"{url}/health", timeout=5.0).json()
        assert health["active_sessions"] == 0, f"Leaked remote sessions: {health}"

        return {
            "integration": "verl_agent_loop_remote",
            "mode": "cpu_async_dry_run_live_http_pg16",
            "verl_installed": VERL_INSTALLED,
            "env_url": url,
            "concurrent_rollouts": len(outputs),
            "tasks": [o.extra_fields["task_id"] for o in outputs],
            "rewards": [o.reward_score for o in outputs],
            "assistant_tokens": [o.extra_fields["assistant_token_count"] for o in outputs],
            "masked_tool_tokens": [o.extra_fields["masked_env_token_count"] for o in outputs],
            "post_state_sha256s": [o.extra_fields["post_state_sha256"][:12] for o in outputs],
            "protected_splits_blocked_http_403": ["CS04", "MA10"],
            "active_sessions_after_run": health["active_sessions"],
        }

    if env_url is not None:
        return await _exec(env_url)
    with run_ephemeral_rl_gym_http_server(max_sessions=max(4, concurrency)) as live_url:
        return await _exec(live_url)


async def run_gpu_training_async(args: argparse.Namespace) -> dict[str, Any]:
    """
    Live CUDA verification using real upstream `verl` `AgentLoopBase` + `verl.trainer.ppo.core_algos`
    over concurrent async remote HTTP rollouts against `enterprisesim rl serve`.
    """
    import numpy as np
    import peft
    from peft import LoraConfig, PeftModel, get_peft_model
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import verl
    from verl.trainer.ppo import core_algos

    if not VERL_INSTALLED:
        raise RuntimeError("--train requires upstream `verl` installed (VERL_INSTALLED=False).")
    if not torch.cuda.is_available():
        raise RuntimeError("--train requires a CUDA GPU.")

    t0 = time.perf_counter()

    # 1. Protected split firewall over async HTTP
    for blocked in ("CS04", "MA10"):
        try:
            async with EnterpriseSimEnv(
                base_url=args.env_url, split="dev_public", task_id=blocked, defer_connect=True
            ) as env:
                await env.areset(seed=args.seed)
            raise AssertionError(f"Expected SplitProtectionError for {blocked}")
        except SplitProtectionError:
            pass

    pub_tasks = [t["task_id"] for t in list_public_tasks(split="dev_public")]
    selected = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for tid in selected:
        if tid not in pub_tasks:
            raise SplitProtectionError(f"Task '{tid}' is not in dev_public.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0"
    )
    base.config.use_cache = False
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=list(QWEN35_SAFE_LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-6)

    init_snapshot = {
        n: p.detach().float().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }

    server_mgr = _LocalHFAsyncLLMServerManager(model, tokenizer)
    agent_loop = EnterpriseSimVerlRemoteAgentLoop(
        server_manager=server_mgr,
        tokenizer=tokenizer,
        hf_model_type=getattr(base.config, "model_type", None),
        env_url=args.env_url,
        reward_mode=args.reward_mode,
        max_turns=args.max_turns,
    )
    assert isinstance(agent_loop, _UpstreamAgentLoopBase)

    step_logs: list[dict[str, Any]] = []
    for step_idx in range(args.max_steps):
        step_tasks = [selected[(step_idx * args.concurrency + i) % len(selected)] for i in range(args.concurrency)]
        outputs = await asyncio.gather(
            *(
                agent_loop.run(
                    sampling_params={"temperature": 0.7, "top_p": 0.95, "max_tokens": args.max_new_tokens},
                    task_id=tid,
                    seed=args.seed + step_idx * 10,
                    request_id=f"verl-gpu-s{step_idx}-r{i}",
                )
                for i, tid in enumerate(step_tasks)
            )
        )
        for out in outputs:
            assert isinstance(out, _UpstreamAgentLoopOutput)
            assert len(out.response_ids) == len(out.response_mask) == len(out.response_logprobs or [])
            assert sum(out.response_mask) > 0

        # 1. Compute group advantages via real upstream `verl.trainer.ppo.core_algos`
        bsz = len(outputs)
        max_resp = max(len(o.response_ids) for o in outputs)
        device = next(model.parameters()).device

        response_mask_all = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)
        token_rewards_all = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)
        for idx, out in enumerate(outputs):
            r_len = len(out.response_ids)
            response_mask_all[idx, :r_len] = torch.tensor(
                out.response_mask, dtype=torch.float32, device=device
            )
            token_rewards_all[idx, r_len - 1] = float(out.reward_score or 0.0)

        index_arr = np.array([f"step{step_idx}" for _ in range(bsz)], dtype=object)
        adv_sig = inspect.signature(core_algos.compute_grpo_outcome_advantage)
        adv_kwargs: dict[str, Any] = {
            "token_level_rewards": token_rewards_all,
            "response_mask": response_mask_all,
            "index": index_arr,
        }
        if "eos_mask" in adv_sig.parameters and "response_mask" not in adv_sig.parameters:
            adv_kwargs["eos_mask"] = adv_kwargs.pop("response_mask")
        advantages_all, _returns = core_algos.compute_grpo_outcome_advantage(**adv_kwargs)

        # 2. Micro-batched gradient accumulation per rollout so peak VRAM stays low even on long multi-turn traces
        ppo_sig = inspect.signature(core_algos.compute_policy_loss)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        pg_loss_accum = 0.0
        total_loss_accum = 0.0
        for idx, out in enumerate(outputs):
            r_len = len(out.response_ids)
            full_ids = out.prompt_ids + out.response_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0]
            p_len = len(out.prompt_ids)
            shift_logits = logits[p_len - 1 : p_len - 1 + r_len, :].float()
            target_ids = torch.tensor(out.response_ids, dtype=torch.long, device=device)
            new_lp = (
                torch.log_softmax(shift_logits, dim=-1)
                .gather(-1, target_ids.unsqueeze(-1))
                .squeeze(-1)
                .unsqueeze(0)
            )
            old_lp = torch.tensor(
                [out.response_logprobs or [0.0] * r_len], dtype=torch.float32, device=device
            )
            rmask = response_mask_all[idx : idx + 1, :r_len]
            adv_i = advantages_all[idx : idx + 1, :r_len]

            ppo_kwargs: dict[str, Any] = {
                "old_log_prob": old_lp,
                "log_prob": new_lp,
                "advantages": adv_i,
                "response_mask": rmask,
                "cliprange": 0.2,
            }
            if "eos_mask" in ppo_sig.parameters and "response_mask" not in ppo_sig.parameters:
                ppo_kwargs["eos_mask"] = ppo_kwargs.pop("response_mask")
            pg_loss_i = core_algos.compute_policy_loss(**ppo_kwargs)[0]
            kl_anchor_i = (
                0.01
                * (((new_lp - old_lp) ** 2) * rmask).sum()
                / rmask.sum().clamp_min(1.0)
            )
            loss_i = (pg_loss_i + kl_anchor_i) / float(bsz)
            loss_i.backward()
            pg_loss_accum += float(pg_loss_i.item()) / float(bsz)
            total_loss_accum += float(loss_i.item())
            del logits, shift_logits, new_lp, loss_i

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        torch.cuda.empty_cache()

        step_logs.append(
            {
                "step": step_idx,
                "tasks": [o.extra_fields["task_id"] for o in outputs],
                "rewards": [float(o.reward_score or 0.0) for o in outputs],
                "pg_loss": round(pg_loss_accum, 6),
                "total_loss": round(total_loss_accum, 6),
                "grad_norm": round(grad_norm, 6),
                "assistant_tokens": [int(o.extra_fields["assistant_token_count"]) for o in outputs],
                "masked_tool_tokens": [int(o.extra_fields["masked_env_token_count"]) for o in outputs],
                "post_state_sha256s": [o.extra_fields["post_state_sha256"][:16] for o in outputs],
                "metrics_gen_s": [o.metrics.generate_sequences for o in outputs],
                "metrics_tool_s": [o.metrics.tool_calls for o in outputs],
            }
        )

    l2_delta = sum(
        float((p.detach().float() - init_snapshot[n]).norm().item())
        for n, p in model.named_parameters()
        if p.requires_grad
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    write_checkpoint_manifest(
        out_dir,
        training_metadata={
            "framework": "verl",
            "verl_version": getattr(verl, "__version__", "installed"),
            "model_id": args.model,
            "tasks": selected,
            "max_steps": args.max_steps,
            "concurrency": args.concurrency,
        },
    )
    ckpt_report = verify_archived_checkpoint(out_dir)

    reloaded = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cpu"),
        str(out_dir),
    )
    lora_param_count = sum(p.numel() for n, p in reloaded.named_parameters() if "lora_" in n)
    del reloaded
    torch.cuda.empty_cache()

    health = httpx.get(f"{args.env_url.rstrip('/')}/health", timeout=5.0).json()
    report = {
        "integration": "verl_agent_loop_remote",
        "mode": "live_gpu_verified",
        "verl_installed": VERL_INSTALLED,
        "verl_version": getattr(verl, "__version__", "installed"),
        "gpu_name": torch.cuda.get_device_name(0),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "model_id": args.model,
        "env_url": args.env_url,
        "tasks": selected,
        "max_steps": args.max_steps,
        "concurrency": args.concurrency,
        "steps": step_logs,
        "lora_weight_l2_delta": round(l2_delta, 6),
        "protected_splits_blocked_http_403": ["CS04", "MA10"],
        "checkpoint_manifest_verified": bool(ckpt_report["verified"]),
        "checkpoint_reload_lora_params": int(lora_param_count),
        "active_sessions_after_run": int(health["active_sessions"]),
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }
    report_path = out_dir / "verl_gpu_verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upstream verl AgentLoopBase + EnterpriseSim Async Remote HTTP RL Gym"
    )
    parser.add_argument("--cpu-dry-run", action="store_true", help="Run zero-GPU async HTTP + PG16 dry run.")
    parser.add_argument("--train", action="store_true", help="Run real GPU verl AgentLoopBase + GRPO update.")
    parser.add_argument("--env-url", default=None, help="Running `enterprisesim rl serve` URL.")
    parser.add_argument("--model", default=DEFAULT_FAST_MODEL_ID)
    parser.add_argument("--tasks", default="CS01,SO01,FN01,IT01")
    parser.add_argument("--reward-mode", default="R1")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="checkpoints/verl_agent_loop_enterprisesim")
    args = parser.parse_args()

    if args.train:
        if not args.env_url:
            raise SystemExit("--train requires --env-url pointing to a running `enterprisesim rl serve`.")
        asyncio.run(run_gpu_training_async(args))
    else:
        print(json.dumps(asyncio.run(run_cpu_dry_run_async(env_url=args.env_url, concurrency=args.concurrency)), indent=2))


if __name__ == "__main__":
    main()
