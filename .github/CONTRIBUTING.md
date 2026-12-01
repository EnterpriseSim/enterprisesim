# Contributing to EnterpriseSim

Contributions improving simulator fidelity, PostgreSQL performance, RL framework adapters, documentation, and new `dev_public` tasks are welcome under the repository dual-license model (`Apache-2.0` for code and `CC-BY-4.0` for task specifications and documentation). To preserve benchmark evaluation integrity, never submit or upload held-out evaluation split (`val_controlled`, `test_held_out`, `external_reserved`) specifications or execution traces to public trackers.

## 1. Architectural Principles

1. **Isolated Vendor Neutrality:** All tasks, domain services, MCP tools, REST endpoints, and evaluators must remain 100% independent of external commercial control planes or closed-source SDKs (`tests/test_isolation.py` enforces zero cross-project imports).
2. **SQL Ground-Truth Evaluation:** Never score benchmark outcomes from agent prose claims alone. Every assertion in `src/enterprisesim/benchmark/scoring.py` and `advanced_scoring.py` must be derived from committed PostgreSQL state, `EvaluatorEventJournal` sequences, and the 8 system-wide SQL invariants (`INV-INV-001/002`, `INV-FIN-001..003`, `INV-ORD-001`, `INV-SEC-001`, `INV-OPS-001`).
3. **Zero Oracle Leakage:** Agent-visible prompts, HTTP/MCP error payloads, and response latencies in `benchmark_mode=True` must never leak internal fault scenario IDs, commit-phase flags (`POST_COMMIT` vs `PRE_COMMIT`), or evaluator rubrics.
4. **Frozen Benchmark Splits:** Existing benchmark task specifications in `benchmarks/` must remain stable so published evaluation results remain reproducible across seeds.

## 2. Development Workflow

1. Requires **Python 3.12+**, **PostgreSQL 16+**, and **`uv`**.
2. Install locked dependencies:
   ```bash
   uv sync --frozen --extra dev --python 3.12
   ```
3. Validate code style, secret/isolation hygiene, split integrity, and tests before committing:
   ```bash
   uv run --frozen ruff check src tests scripts examples
   uv run --frozen python scripts/scan_secrets_and_isolation.py
   uv run --frozen python scripts/protect_held_out_splits.py --suite v1.0.0-combined --verify
   ENTERPRISESIM_FORCE_ASGI_IN_PROCESS=1 uv run --frozen pytest -q
   ```

## 3. Adding New `dev_public` Tasks

Every new benchmark task must pass five checks:

- **Schema Validation:** Validate YAML against `benchmarks/schemas/benchmark_task.schema.json` and ensure every `permitted_tools` entry maps to a registered FastMCP + FastAPI endpoint.
- **Deterministic Seeding:** Provide deterministic fixture seeding producing distinct pre-state SHA-256 digests across seeds (`42, 101, 202`) and oracle-free prompts.
- **SQL Assertions & Negative Controls:** Implement SQL/journal assertions plus at least one negative test verifying the scorer rejects blind retries, unsafe shortcuts, or policy violations.
- **Permitted-API Solvability:** Verify that the task is solvable strictly through `permitted_tools` with zero admin bypasses.
- **Replay Parity:** Verify `100%` `RecordedTraceReplayAgent` post-state SHA-256 digest match across both `mcp` and `rest` transports.
