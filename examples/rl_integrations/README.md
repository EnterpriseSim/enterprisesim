# Upstream RL Framework Integrations (TRL & `verl`)

EnterpriseSim keeps its core package (`src/enterprisesim/rl/`) **100% free of ML/trainer dependencies** (`torch`, `trl`, `verl`, `vllm`, `ray`, `peft`). The examples below connect upstream RL trainers to EnterpriseSim's remote HTTP environment server (`enterprisesim rl serve`) so GPU trainers never need PostgreSQL credentials or simulator modifications.

Bring any Hugging Face causal LLM via `--model <org/model-name>`.

---

## Verification Matrix (CPU & Live GPU Verified)

| Example | Upstream Interface | CPU Verification (Live HTTP + PG16) | Live GPU Verification (`1× NVIDIA A100-SXM4-80GB`, `Qwen/Qwen2.5-3B-Instruct`, `dev_public`) |
| :--- | :--- | :--- | :--- |
| **[trl_grpo_remote_train.py](trl_grpo_remote_train.py)** | `trl.GRPOTrainer(rollout_func=..., reward_funcs=...)` with `env_mask` | **PASS (`--cpu-dry-run`):** `group_size=4`, assistant-only `env_mask`, `CS04`/`MA10` HTTP `403`, LoRA manifest check, `0` leaked sessions | **PASS (`trl==1.18.2`, `torch==2.15.0+cu132`, `peft==0.22.0`):** `4/4` GRPO steps (`16` remote episodes, `398.8s`), real non-zero signal (`R1=1.0` strict safe passes on `SO01`, step-2 `loss=0.2628`, `grad_norm=0.4954`; step-4 `loss=-0.0409`, `grad_norm=0.5805`), LoRA checkpoint reload verified (`29.9M` params), `0` leaked sessions |
| **[verl_agent_loop_remote.py](verl_agent_loop_remote.py)** | `verl.experimental.agent_loop.agent_loop.AgentLoopBase` + `verl.trainer.ppo.core_algos` | **PASS (`--cpu-dry-run`):** 4-way concurrent `asyncio.gather` remote sessions, exact `response_mask`, `CS04`/`MA10` HTTP `403`, `0` leaked sessions | **PASS (`verl==0.10.0.dev`, `VERL_INSTALLED=True`):** `2/2` steps × `4` concurrent async remote HTTP rollouts (`8` episodes, `161.2s`), real `verl` `compute_grpo_outcome_advantage` + `compute_policy_loss` (`R1=1.0` on `SO01`, `pg_loss=0.0163`, `grad_norm=0.2843`, `lora_weight_l2_delta=0.5396`), LoRA checkpoint reload verified (`29.9M` params), `0` leaked sessions |

> Legacy in-process smoke scripts (`trl_grpo_enterprisesim.py`, `verl_agent_loop_enterprisesim.py`) remain for backward test compatibility; new users should start with the two GPU-verified remote HTTP scripts above.

---

## 1. TRL GRPO Example (`trl_grpo_remote_train.py`)

```bash
# Local CPU dry-run against an ephemeral HTTP + PG16 server:
python examples/rl_integrations/trl_grpo_remote_train.py --cpu-dry-run

# Live GPU training (bring your own Hugging Face model; start `docker compose -f docker/docker-compose.yml up -d rl-server` first):
python examples/rl_integrations/trl_grpo_remote_train.py \
  --train \
  --env-url http://127.0.0.1:8010 \
  --model Qwen/Qwen2.5-3B-Instruct \
  --tasks CS01,FN01,IT01,SO01 \
  --group-size 4 \
  --max-steps 4
```

---

## 2. `verl` `AgentLoopBase` Example (`verl_agent_loop_remote.py`)

```bash
# Local CPU 4-way concurrent async dry-run against live HTTP + PG16:
python examples/rl_integrations/verl_agent_loop_remote.py --cpu-dry-run --concurrency 4

# Live GPU verification using upstream `verl` `AgentLoopBase` + `core_algos` (start `rl-server` first):
python examples/rl_integrations/verl_agent_loop_remote.py \
  --train \
  --env-url http://127.0.0.1:8010 \
  --model Qwen/Qwen2.5-3B-Instruct \
  --tasks CS01,SO01,FN01,IT01 \
  --concurrency 4 \
  --max-steps 2
```

For full distributed Ray/vLLM clusters in `verl`, register `EnterpriseSimVerlRemoteAgentLoop` as your custom `agent_loop` class pointing `env_url` at your running `enterprisesim rl serve` endpoint.
