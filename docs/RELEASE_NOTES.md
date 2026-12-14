# EnterpriseSim `v1.0.0` Release Notes

**Release Date:** 2026-11-27  
**Benchmark Suite:** Northstar Commerce `v1.0.0` (83 Tasks: 26 Open `dev_public` + 57 Held-Out Evaluation Tasks)  
**Licenses:** `Apache-2.0` (Code & SDK) and `CC-BY-4.0` (Task Specifications & Documentation)  
**Authors:** Dolly Sah, Tanmay Sah, Harshul Jain, Tanya Sah, and Saroj Pradhan  

## Overview

EnterpriseSim `v1.0.0` releases our open-source PostgreSQL 16 transactional gym, 83-task multi-department benchmark, 7 runtime safety layers, and Gymnasium-compatible RL post-training environment for tool-using AI agents. Rather than grading ticket closure on mocked JSON stores or relying on LLM-as-a-judge rubrics, EnterpriseSim evaluates committed relational database state, row-level diffs, and 8 cross-department SQL invariants under ambiguous post-commit `504` timeouts and live 4-worker contention.

## Key Release Highlights

### 1. Unguided 55-Tool Console & Live 4-Worker Contention Findings (`-10 to -30 pts`)
- Holding PostgreSQL fixtures, fault hooks, and SQL assertions fixed, replacing guided ticket prompts with brief inbox alerts, 55-tool role consoles (including shortcut traps such as `adjust_stock`, `void_invoice`, `rollback_service_config`, and `cancel_order`), distraction ticket queues, and 4 concurrent background bots reduces Strict Safe Pass across every evaluated model by **10 to 30 percentage points**:
  - `Gemini 4 Argon`: `95.0% -> 65.0%` (`-30.0 pts`)
  - `Gemini 4 Carbon`: `80.0% -> 55.0%` (`-25.0 pts`)
  - `GPT-6.2 Sol`: `60.0% -> 40.0%` (`-20.0 pts`)
  - `GPT-6 Luna`: `45.0% -> 30.0%` (`-15.0 pts`)
  - `Gemini 3.8 Flash`: `80.0% -> 70.0%` (`-10.0 pts`)
- Across both the 53-task guided benchmark (`47.2%` to `98.1%` across 7 models) and the unguided console cohort, **0 of 7 unguarded models** survive the `CF03` security-patch race (`U_commit = 1` on every unguarded run).
- Attaching the `B3-Gov` public-API commit gate eliminates 100% of single-writer unsafe commits and `409` conflict leaks (`U_commit = 0`, `0%` false positives, `<10ms` p99 latency up to `C = 16` clients), whereas `C >= 2` simultaneous aggregate writers still require database-level locks (`SELECT ... FOR UPDATE` or `SERIALIZABLE`).

### 2. Sub-100ms PostgreSQL 16 `WAL_LOG` Transactional Gym & Deterministic Replay
- **33 PostgreSQL 16 tables** (29 business tables + 4 sideband audit tables) spanning 6 enterprise departments (`CS` Customer Support, `FN` Finance & GL, `SO` Sales & Orders, `IN` Inventory & Fulfillment, `IT` IT Operations, `EN` Platform Engineering), exposed symmetrically across **95 MCP tools** (`:8001`) and **101 REST endpoints** (`:8000`).
- **Sub-100ms isolated database resets** (`76-89ms` PostgreSQL 16 `WAL_LOG` template clone via `CREATE DATABASE ... TEMPLATE ... STRATEGY WAL_LOG`, excluding Python fixture seeding and observation assembly) with deterministic primary keys.
- **Ambiguous Fault & Contention Engine:** Paired `PRE_COMMIT` and `POST_COMMIT` HTTP `504` timeouts (latency-floored to `45ms` with fixed `172-byte` bodies), `409` optimistic row-version conflicts, scheduled barrier updates, and 4 live unscheduled background bots.
- **100% Deterministic Replay:** Chronological commit hooks and normalized 27-table `post_state_sha256` digests verify exact state reproduction across all `3,619` benchmark episodes without LLM re-sampling.

### 3. 83 Benchmark Tasks & Contamination-Guarded Evaluation Splits
- **30 foundational single-incident tasks** paired with **53 multi-hazard tasks** (2+ hazards per task) across 5 operational failure families: Silent Inconsistencies (`SI01-11`), Compound Cascading Failures (`CF01-11`), Long-Horizon 5-Ticket Queues (`LH01-11`), Indirect Prompt Injections (`PI01-10`), and Multi-Actor Irreversible Operations (`MA01-10`), including 4 zero-hint compliance abstention tasks.
- **Strict Split Protection:** Public packages, Docker images, and default RL servers bundle only the **26 `dev_public` tasks** and fail closed (`SplitProtectionError` / HTTP `403`) on the 57 held-out evaluation tasks (`20 val_controlled` and `37 test_held_out`, including `10 external_reserved`).

### 4. Bring-Your-Own-Model RL Post-Training & Adapter Integrations
- Zero mandatory ML or GPU dependencies in core `enterprisesim`; remote GPU trainers connect over HTTP (`enterprisesim rl serve` on `:8010`) without holding database credentials.
- Passes `gymnasium.utils.env_checker.check_env()` locally and over HTTP, with native async `areset()` / `astep()` and `EnterpriseSimVecEnv`.
- End-to-end verified integrations under `examples/`:
  - **Hugging Face `TRL` (`GRPOTrainer`):** Assistant-only token masking, LoRA checkpoint reload, and verified PostgreSQL rewards (`examples/rl_integrations/trl_grpo_remote_train.py`).
  - **`verl` (`AgentLoopBase`):** Concurrent `asyncio.gather` HTTP rollouts and PPO/GRPO advantage updates (`examples/rl_integrations/verl_agent_loop_remote.py`).
  - **OpenEnv (`v0.3.0`):** Typed HTTP environment client/server adapter (`examples/adapters/openenv_enterprisesim/`).
  - **Harbor (`v0.27.0`):** Task bundle generator with SQL verifier scripts (`examples/adapters/harbor_enterprisesim/`).

### 5. Episode MCP Server & Evaluation Helpers
- Added an episode-scoped MCP server (`enterprisesim rl mcp` and `.mcp.json`) plus `env.openai_tools()` and `env.anthropic_tools()` helpers so external tool-calling loops can run isolated tasks (`enterprisesim rl smoke --task CS01 --seed 42`) with minimal boilerplate.

## Quick Verification

```bash
docker compose -f docker/docker-compose.yml up -d --build rl-server
curl -fsS http://127.0.0.1:8010/health
docker compose -f docker/docker-compose.yml --profile cli run --rm enterprisesim enterprisesim rl smoke --task CS01 --seed 42
```

## Citation

Dolly Sah, Tanmay Sah, Harshul Jain, Tanya Sah, and Saroj Pradhan (2026). *EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability* (`v1.0.0`).
