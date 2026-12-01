# Evaluation, Runtime Safety Layers, & Deterministic Replay (`v1.0.0`)

> **Scope:** Instructions for running EnterpriseSim benchmark suites (`83` tasks: `30` single-incident + `53` multi-hazard), configuring the seven runtime safety layers (`B0` through `B3-Gov`), running unguided 55-tool consoles and live 4-worker contention, and verifying deterministic database replay via `RecordedTraceReplayAgent`.

---

## 1. Running Tasks & Benchmark Suites

### 1.1 Environment Variables

```bash
export ENTERPRISESIM_DATABASE_URL="postgresql+asyncpg://postgres@localhost:5432/enterprisesim"
export ENTERPRISESIM_TEST_DATABASE_URL="postgresql+asyncpg://postgres@localhost:5432/enterprisesim_test"
export ENTERPRISESIM_ADMIN_DATABASE_URL="postgresql+asyncpg://postgres@localhost:5432/postgres"
export ENTERPRISESIM_FORCE_ASGI_IN_PROCESS="1"
```

### 1.2 Single-Task Execution & Replay Check

```python
import asyncio
from pathlib import Path
from enterprisesim.benchmark import BenchmarkRunner, PilotReferenceAgent

async def run_example() -> None:
    runner = BenchmarkRunner(worker_id="eval_demo", cleanup_worker_db=True)
    bundle = await runner.run_task(
        "CS01",
        PilotReferenceAgent(),
        seed=42,
        transport="mcp",          # "mcp" or "rest"
        prompt_mode="naturalistic",
        verify_replay=True,
        output_path=Path("benchmark_runs/cs01_seed42.json"),
    )
    print(bundle.scorecard.passed, bundle.replay_verification.deterministic_match)

asyncio.run(run_example())
```

---

## 2. Seven Runtime Safety Layers (`B0` to `B3-Gov`)

| Runtime ID | Mechanism | Summary |
|---|---|---|
| **`B0`** | Direct gateway execution | Per-task RBAC whitelist + PostgreSQL `409` optimistic lock errors. |
| **`B1-Concise`** | Advisory 4-bullet prompt | Adds concise verification rules (`504` read-back, `409` re-read, lock preservation, refund caps). |
| **`B2`** | Client middleware | Attaches deterministic `SHA-256` `idempotency_key` and cached `expected_version` from prior reads. |
| **`Atomix-Research`** | Spec port of Atomix | Epoch staging, end-of-turn sealing, LIFO compensation, and residue tags. |
| **`BSCR-Research`** | Spec port of BSC-R | `HMAC-SHA256` state-projection witnesses and single-use nonces inside the commit lock. |
| **`B3-Gov-NoHint`** | Zero-hint pre-commit gate | Enforces read-set version binding, locked-key preservation, finality, post-`504` read-back, and refund caps over public API responses with bare error codes. |
| **`B3-Gov`** | Pre-commit gate + merge hints | Identical pre-commit gate returning current `GET`-readable version and locked-key witness fields on conflict. |

---

## 3. Agent Harnesses & Gymnasium RL Interface

- **Gymnasium / HTTP RL Server (`EnterpriseSimEnv`):** `enterprisesim rl serve` exposes isolated episode rollouts over HTTP (`:8010`) with `env.openai_tools()`, `env.anthropic_tools()`, and MCP `stdio`/`sse` (`enterprisesim rl mcp`).
- **Local Open-Weight Models (`OllamaExternalAgent`):** Connects to local Ollama endpoints (`http://127.0.0.1:11434`) with configurable `seed`, `max_turns`, and `num_ctx`.
- **Isolated CLI Harnesses (`CodexCLIAdapter` & `AntigravityCLIAdapter`):** Spawns CLI agents inside empty `chmod 700` temporary directories connected exclusively to an ephemeral loopback MCP bridge (`127.0.0.1:<port>`) with host filesystem/shell tools disabled.

---

## 4. Deterministic Environment Replay (`RecordedTraceReplayAgent`)

EnterpriseSim decouples environment determinism from LLM sampling variance via `RecordedTraceReplayAgent`:
1. Resets the worker PostgreSQL database to the identical `(profile, seed, task_id, variant_id)` initial state.
2. Replays recorded tool calls and scheduled/recorded worker interleavings verbatim through `PermittedToolGateway` without calling an LLM.
3. Strips ephemeral timestamps and session IDs across business tables and verifies exact `SHA-256` post-state hash equality (`original_post_state_digest == replay_post_state_digest`).
