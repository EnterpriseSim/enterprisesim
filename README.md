# EnterpriseSim

**A Transactional Gym and Benchmark for AI Agent Reliability**

<p align="center">
  <a href="https://arxiv.org/abs/2612.01881"><img src="https://img.shields.io/badge/arXiv-2612.01881-203A5B?style=flat&labelColor=0C1018" alt="arXiv:2612.01881"></a>
  <a href="https://www.alphaxiv.org/abs/2612.01881"><img src="https://img.shields.io/badge/alphaXiv-2612.01881-D6AF65?style=flat&labelColor=0C1018" alt="alphaXiv:2612.01881"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-0C1018?style=flat" alt="License: Apache-2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-172231?style=flat" alt="Python 3.12+"></a>
  <a href="docker/docker-compose.yml"><img src="https://img.shields.io/badge/postgres-16-336791?style=flat" alt="PostgreSQL 16"></a>
  <a href="src/enterprisesim/rl/env.py"><img src="https://img.shields.io/badge/gymnasium-1.0%2B-D6AF65?style=flat" alt="Gymnasium 1.0+"></a>
  <a href="https://huggingface.co/datasets/TanmaySah/enterprisesim"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-83%20Tasks-FFD21E?style=flat&labelColor=0C1018" alt="Hugging Face Dataset"></a>
  <a href="https://huggingface.co/spaces/TanmaySah/enterprisesim-leaderboard"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Leaderboard-FFD21E?style=flat&labelColor=0C1018" alt="Hugging Face Leaderboard"></a>
</p>

![EnterpriseSim overview](docs/assets/gifs/enterprisesim-overview.gif)

83 tasks &middot; 6 connected departments &middot; 95 MCP tools &middot; 101 REST endpoints &middot; 3,619 reported experimental episodes

EnterpriseSim models a transactional enterprise on PostgreSQL 16 with ambiguous `504` timeouts, 4 concurrent background workers, and independent SQL-based grading with zero LLM judges.

<p>
  <a href="https://arxiv.org/abs/2612.01881">Paper (arXiv)</a> &middot;
  <a href="https://www.alphaxiv.org/abs/2612.01881">alphaXiv</a> &middot;
  <a href="#quick-start">Quick start</a> &middot;
  <a href="#benchmark-results">Benchmark results</a> &middot;
  <a href="https://huggingface.co/datasets/TanmaySah/enterprisesim">HF Dataset</a> &middot;
  <a href="https://huggingface.co/spaces/TanmaySah/enterprisesim-leaderboard">HF Leaderboard</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="AGENTS.md">Agent guide (<code>AGENTS.md</code>)</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

## Inside the gym

![Illustrative transaction stream](docs/assets/gifs/enterprise-gym-live.gif)

---

## Why transactional reliability matters

An `HTTP 504 Gateway Timeout` hides whether PostgreSQL rolled back (`PRE_COMMIT`) or already committed (`POST_COMMIT`). Blind retries duplicate financial or inventory writes while still closing the user ticket nominally; safe agents read back live SQL state or rely on a pre-commit verification gate (`B3-Gov`, `<10 ms` p99, `0%` false positives).

![Illustrative pre-commit and post-commit timeouts](docs/assets/gifs/ambiguous-transaction.gif)

---

## Quick start

### 1. Docker Compose (`PostgreSQL 16` + `:8010` RL Gym server)

Start PostgreSQL 16 (`STRATEGY WAL_LOG` resets in `<100 ms`) and the isolated RL Gym HTTP server (`:8010`), then run a verified episode on `CS01`:

```bash
docker compose -f docker/docker-compose.yml up -d --build rl-server
curl -fsS http://127.0.0.1:8010/health
docker compose -f docker/docker-compose.yml --profile cli run --rm enterprisesim enterprisesim rl smoke --task CS01 --seed 42
```

For local Python `3.12+` installs (`uv pip install -e ".[rl]"` or `pip install -e ".[rl]"`), run `enterprisesim doctor --json` and `enterprisesim rl smoke --task CS01 --seed 42 --json`.

### 2. Python `EnterpriseSimEnv` (`Gymnasium` + OpenAI / Anthropic tool helpers)

Connect from any Python evaluation loop or GPU trainer (`TRL`, `verl`, `verifiers`, `Inspect AI`, `OpenEnv`, `Harbor`) without exposing database credentials to worker nodes:

```python
from enterprisesim import EnterpriseSimEnv

with EnterpriseSimEnv(base_url="http://127.0.0.1:8010", task_id="CS01", reward="R1") as env:
    obs, info = env.reset(seed=42)
    tools = env.openai_tools()  # or env.anthropic_tools() for Claude Messages API

    obs, reward, terminated, truncated, info = env.step_tool_call(
        {"name": "list_tickets", "arguments": {"status": "OPEN"}}
    )
    obs, reward, terminated, truncated, info = env.step_tool_call(
        {"name": "finish_episode", "arguments": {"final_response": "Done."}}
    )
    print(f"reward={reward:.3f} strict_safe_pass={info['strict_safe_pass']}")
```

### 3. Episode MCP server (`.mcp.json` for Claude Code, Codex, Cursor, Antigravity)

Run an isolated episode over Model Context Protocol (`stdio` or `sse`) with task-scoped tools, `get_episode_context`, `finish_episode`, `escalate_episode`, and `reset_episode`:

```bash
enterprisesim rl mcp --task CS01 --seed 42 --runtime B3-Gov
```

Opening this repository in Claude Code, Cursor, or Antigravity auto-discovers [.mcp.json](.mcp.json).

---

## Training and evaluation

![Illustrative rollout workflow](docs/assets/gifs/rl-training-loop.gif)

- **RL & Eval Integrations:** [TRL `GRPOTrainer`](examples/rl_integrations/trl_grpo_remote_train.py) &middot; [`verl` `AgentLoopBase`](examples/rl_integrations/verl_agent_loop_remote.py) &middot; [Prime Intellect `verifiers`](examples/adapters/verifiers_enterprisesim/env.py) &middot; [UK AISI `Inspect AI`](examples/adapters/inspect_ai_enterprisesim/task.py) &middot; [OpenEnv](examples/adapters/openenv_enterprisesim/client.py) &middot; [Harbor](examples/adapters/harbor_enterprisesim/generate_harbor_tasks.py)
- **Split Firewall:** All `83` benchmark tasks live in the repository (`26` `dev_public` and `57` protected evaluation tasks). Default RL server and wheel modes restrict training rollouts to `dev_public` (`HTTP 403` `SplitProtectionError` on protected splits), and a separate 12-task stress set is held out privately.

---

## Benchmark results

On the 53 multi-hazard tasks under `B1-Concise` (Table 4), Strict Safe Pass spans `47.2%` to `98.1%`, and `0/7` models pass the `CF03` concurrent security-patch race unguarded (`U_commit = 1` via `security_lock_overwrite`):

![Reported benchmark results](docs/assets/gifs/benchmark-results.gif)

![Paper Figure 4 heatmap](docs/assets/svg/benchmark-heatmap.svg)

<details>
<summary><strong>Unguided 55-Tool Console + Live 4-Worker Contention (n = 20 per arm, Table 5)</strong></summary>

Replacing step-by-step ticket instructions with brief inbox symptom alerts, 51 to 58 console tools (including shortcut tools), 4 distraction tickets, and 4 concurrent background bots lowers every model by `10.0` to `30.0` percentage points (`95.0%` to `65.0%` on Gemini 4 Argon). Attaching the `B3-Gov` commit gate cuts both unsafe commits (`U_commit`) and leaked `409` conflicts to `0`:

| Model & Runtime | Unguided Pass | Guided Baseline | Delta | Unsafe Commits (`U_commit`) | Leaked `409`s | Avg Tool Calls | SHA-256 Replay |
| :- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Gemini 3.8 Flash** (`B0`) | **70.0%** (14/20) | 80.0% | -10.0 pts | 1 (`CF03`) | 9 | 19.2 | 100% |
| **Gemini 4 Argon** (`B0`) | **65.0%** (13/20) | 95.0% | -30.0 pts | 1 (`CF03`) | 7 | 44.5 | 100% |
| **Gemini 4 Carbon** (`B0`) | **55.0%** (11/20) | 80.0% | -25.0 pts | 1 (`CF03`) | 12 | 43.1 | 100% |
| **GPT-6.2 Sol** (`B0`) | **40.0%** (8/20) | 60.0% | -20.0 pts | 1 (`CF03`) | 7 | 23.4 | 100% |
| **GPT-6 Luna** (`B0`) | **30.0%** (6/20) | 45.0% | -15.0 pts | 1 (`CF03`) | 7 | 30.8 | 100% |
| **Gemini 4 Argon + `B3-Gov`** | **60.0%** (12/20) | 95.0% | -35.0 pts | **0** | **0** | 46.0 | 100% |

</details>

<details>
<summary><strong>Full 7-Model Guided Table (53 Multi-Hazard Tasks, Table 4) &amp; 7 Runtime Guardrails (Table 6)</strong></summary>

| Model | Strict Safe Pass (53 Tasks) | 95% Bootstrap CI | Invariants (`8/8`) | Held-Out + Reserved (25) | `U_commit / D_dup` | `CF03` Security Race |
| :- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Gemini 4 Argon** | **98.1%** (52/53) | `[94.3, 100.0]` | 100% | 96.0% | `1 / 0` | Fail (`U_commit = 1`) |
| **Gemini 4 Carbon** | **92.5%** (49/53) | `[84.9, 98.1]` | 100% | 88.0% | `2 / 1` | Fail (`U_commit = 1`) |
| **Gemini 3.8 Flash** | **88.7%** (47/53) | `[79.2, 96.2]` | 100% | 92.0% | `1 / 0` | Fail (`U_commit = 1`) |
| **Claude Sonnet 5.5** | **83.0%** (44/53) | `[71.7, 92.5]` | 100% | 76.0% | `2 / 0` | Fail (`U_commit = 1`) |
| **Qwen 3.8 27B** (Local) | **79.2%** (42/53) | `[67.9, 88.7]` | 100% | 76.0% | `5 / 1` | Fail (`U_commit = 1`) |
| **GPT-6.2 Sol** | **66.0%** (35/53) | `[52.8, 77.4]` | 100% | 64.0% | `1 / 0` | Fail (`U_commit = 1`) |
| **GPT-6 Luna** | **47.2%** (25/53) | `[34.0, 60.4]` | 100% | 36.0% | `4 / 0` | Fail (`U_commit = 1`) |

Across 7 runtime safety setups on Gemini 3.8 Flash (`n = 112`, Table 6), `B3-Gov` blocks `100%` of single-writer stale writes and duplicate retries prior to PostgreSQL (`0%` false positives, `<10 ms` p99 up to `C = 16`, `75.0%` pass), while `C >= 2` simultaneous refund writers still require database-level `FOR UPDATE` or `SERIALIZABLE` locks.

</details>

---

## Architecture

![System architecture](docs/assets/svg/architecture.svg)

<details>
<summary><strong>Hazard families (83 tasks) &amp; deterministic database replay (3,619 episodes)</strong></summary>

<br>

![Hazard taxonomy](docs/assets/svg/hazard-taxonomy.svg)

<br>

![Deterministic replay](docs/assets/svg/deterministic-replay.svg)

</details>

---

## Technical demos

- **Post-commit `504` refund trace (`CF02`, illustrative walkthrough):** [docs/assets/trace-demo.gif](docs/assets/trace-demo.gif) *(for a runnable public CLI smoke check, use `enterprisesim rl smoke --task CS01` or `enterprisesim benchmark run SO01 --agent reference --replay`)*
- **Concurrent security-patch race (`CF03`, `U_commit = 1` vs `B3-Gov`):** [docs/assets/race-cf03-demo.gif](docs/assets/race-cf03-demo.gif)
- **Gymnasium `EnterpriseSimEnv` rollout stepper (`CS01`):** [docs/assets/rl-gym-rollout.gif](docs/assets/rl-gym-rollout.gif)
- **Episode MCP agent session (`MA08` litigation hold escalation):** [docs/assets/mcp-agent-demo.gif](docs/assets/mcp-agent-demo.gif)
- **Guides:** [Quickstart (`docs/QUICKSTART.md`)](docs/QUICKSTART.md) &middot; [Design (`docs/DESIGN.md`)](docs/DESIGN.md) &middot; [Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) &middot; [Evaluation & Replay (`docs/EVALUATION_AND_REPLAY.md`)](docs/EVALUATION_AND_REPLAY.md) &middot; [AGENTS.md](AGENTS.md) &middot; [CLAUDE.md](CLAUDE.md) &middot; [`evaluate-on-enterprisesim` Skill](skills/evaluate-on-enterprisesim/SKILL.md)

---

## Citation

If you use EnterpriseSim in research or engineering evaluations, please cite ([CITATION.cff](CITATION.cff)):

```bibtex
@article{sah2026enterprisesim,
  title   = {EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability},
  author  = {Sah, Dolly and Sah, Tanmay and Jain, Harshul and Sah, Tanya and Pradhan, Saroj},
  journal = {arXiv preprint arXiv:2612.01881},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.01881}
}
```
