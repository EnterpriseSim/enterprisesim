# EnterpriseSim Five-Minute Getting-Started & Docker Quickstart

Go from zero to a verified PostgreSQL 16 enterprise episode and deterministic reward in under five minutes.

---

## Path 1: Docker Compose Quickstart (Zero Local PostgreSQL Setup)

All you need is Docker with Docker Compose v2. No local PostgreSQL installation or `.env` configuration is required.

### 1. Start PostgreSQL 16 + the EnterpriseSim RL Gym Server

```bash
docker compose -f docker/docker-compose.yml up -d --build rl-server
```

Wait ~5 seconds and verify the server is healthy:

```bash
curl -fsS http://127.0.0.1:8010/health
# {"status":"healthy","active_sessions":0,"max_sessions":8,"allow_eval_split":false,...}
```

> The container strictly bundles only the `26` `dev_public` tasks and JSON schemas. Protected evaluation splits (`val_controlled`, `test_held_out`, `external_reserved`) are excluded from the image and fail closed with HTTP `403`.

### 2. Run Your First Episode & Receive a Verified Reward

Run directly inside the container (zero host Python needed):

```bash
docker compose -f docker/docker-compose.yml --profile cli run --rm enterprisesim enterprisesim rl smoke --task CS01 --seed 42
```

Or connect from any host Python script / notebook / remote GPU trainer:

```python
from enterprisesim import EnterpriseSimEnv

with EnterpriseSimEnv(
    base_url="http://127.0.0.1:8010",
    split="dev_public",
    task_id="CS01",
    reward="R1",
    max_turns=16,
) as env:
    obs, info = env.reset(seed=42)
    print(f"Task: {obs['task_id']} | Tools: {len(obs['permitted_tools'])}")

    obs, reward, terminated, truncated, info = env.step(
        {"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}}
    )
    obs, reward, terminated, truncated, info = env.step(
        {"type": "finish", "final_response": "Reviewed open support tickets."}
    )
    print(f"Terminal reward={reward} strict_safe_pass={info['strict_safe_pass']}")
    print(env.render())
```

### 3. Clean Teardown

```bash
docker compose -f docker/docker-compose.yml down -v
```

---

## Path 2: Local Python SDK Installation (`Python >= 3.12`)

If you prefer running `EnterpriseSimEnv` in-process against PostgreSQL 16:

```bash
# 1. Install EnterpriseSim + optional Gymnasium/Parquet extras (CPU-only)
pip install -e ".[rl]"

# 2. Start PostgreSQL 16 via Docker (or point .env at your own local PostgreSQL 16)
docker compose -f docker/docker-compose.yml up -d postgres
cp docker/.env.example .env

# 3. Verify environment health, PostgreSQL WAL_LOG cloning, and public task loading
enterprisesim doctor
enterprisesim rl tasks
enterprisesim rl smoke --task CS01 --seed 42
```

### Async & Vectorized Rollouts

```python
import asyncio
from enterprisesim import EnterpriseSimEnv, EnterpriseSimVecEnv

# Async remote rollouts (native httpx.AsyncClient, zero DB credentials on GPU host)
async def run_async():
    async with EnterpriseSimEnv(
        base_url="http://127.0.0.1:8010", task_id="CS01", defer_connect=True
    ) as env:
        obs, info = await env.areset(seed=42)
        obs, reward, term, trunc, info = await env.astep(
            {"type": "finish", "final_response": "Done"}
        )
        return reward

# Parallel local worker pool with heterogeneous early termination
with EnterpriseSimVecEnv(n_workers=2, task_ids=["CS01", "SO01"], reward_mode="R1") as vec:
    obs_list, infos = vec.reset(seeds=[42, 42])
```

---

## Path 3: Connect Your Own Agent or RL Framework

| Integration | Command (CPU-only Verification) | Bring Your Own Model |
| :--- | :--- | :--- |
| **TRL `GRPOTrainer`** | `python examples/rl_integrations/trl_grpo_remote_train.py --cpu-dry-run` | Pass `--train --env-url http://<host>:8010 --model <hf_model_id>` on a CUDA GPU |
| **`verl` `AgentLoopBase`** | `python examples/rl_integrations/verl_agent_loop_remote.py --cpu-dry-run` | Wire `EnterpriseSimVerlRemoteAgentLoop` into your `verl` Ray/vLLM worker config |
| **OpenEnv** | `python -m examples.adapters.openenv_enterprisesim.client --smoke-check` | Serve `uvicorn examples.adapters.openenv_enterprisesim.app:app --factory --port 8011` |
| **Harbor** | `python examples/adapters/harbor_enterprisesim/generate_harbor_tasks.py --output /tmp/harbor --tasks CS01 --verify-local` | Generates standard Harbor `task.toml`, `instruction.md`, `docker-compose.yaml`, `tests/test.sh` |
| **Custom MCP / Ollama** | `python examples/07_external_agent_connection.py` | See `examples/mcp_stdio_agent_example.py` & `examples/ollama_agent_example.py` |

---

## Path 4: Reproducibility & Deterministic Replay

1. **Deterministic Seeded Resets:** Passing an integer `seed` to `env.reset(seed=42)` produces identical initial PostgreSQL 16 rows, deterministic `episode_id` values, and repeatable `post_state_sha256` digests (`27` relational tables).
2. **Split Firewall Verification:** Run `python scripts/protect_held_out_splits.py --suite v1.0.0-combined --verify` to confirm SHA-256 task integrity across `dev_public` and protected evaluation splits.
3. **Run Local Qualification Checks:**
   ```bash
   pytest tests/test_rl_gym_plug_and_play.py tests/test_gym_async_and_trainers.py tests/test_openenv_and_harbor_adapters.py -v
   ```
