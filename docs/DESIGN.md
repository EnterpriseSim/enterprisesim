# EnterpriseSim Architecture and Design Overview

EnterpriseSim is a PostgreSQL 16 transactional simulation environment and 83-task benchmark for evaluating and training tool-using AI agents across 6 corporate departments. Instead of grading text transcripts with an LLM judge or mocking tools in memory, EnterpriseSim executes every agent call against live relational tables under `READ COMMITTED` row-level locking, injects gateway timeouts and concurrent background writers, and checks the final database state against 8 SQL invariants.

## 1. Design Principles

1. **Committed Relational State:** Every business entity, workflow transition, financial ledger entry, inventory reservation, configuration revision, and outbound side-effect outbox row persists in PostgreSQL 16. Agent claims in natural language carry zero weight unless backed by committed SQL state.
2. **Symmetric Dual Transports:** Every domain capability is exposed symmetrically through both FastAPI REST endpoints (default port `8000`) and FastMCP tools (default port `8001`), backed by identical service methods, optimistic concurrency checks, and RBAC preconditions.
3. **Explicit Non-Compensation:** Multi-step business workflows persist intermediate commits without hidden automatic rollback. When a mid-workflow failure, ambiguous `504` timeout, or `409` conflict occurs, agents must inspect live state and apply authorized recovery operations.
4. **Strict Privilege Isolation:** Evaluator endpoints (default port `9000`), fault schedules, canary secrets, and ground-truth state hashes are isolated from agent-visible observations and tool schemas. In `benchmark_mode=True`, pre-commit and post-commit gateway timeouts emit byte-identical `504 UPSTREAM_TIMEOUT_UNCERTAIN` responses with a normalized latency floor.
5. **Deterministic Sub-100ms Resets and Replay:** Per-episode worker databases (`enterprisesim_bench_ep_<worker_id>`) clone a pre-seeded template database via PostgreSQL 16 `CREATE DATABASE ... TEMPLATE ... STRATEGY WAL_LOG`, typically completing in 75 to 95 ms. Recorded episode journals replay deterministically to verify exact post-state SHA-256 digests.

## 2. Five Core System Components

### 2.1 Company Generator (`src/enterprisesim/generator/`)
`CompanyGenerator` deterministically synthesizes **Northstar Commerce**, a mid-market multi-department enterprise, using HKDF-derived PRNG streams keyed by a single integer seed (`seed=42` default). Three volume profiles are supported:
- `full`: 500 employees, 10,000 customers, 2,000 products, 25,000 orders, and balanced double-entry ledger postings across 6 departments.
- `test`: Fast benchmark and CI baseline preserving full referential integrity across 31 foreign-key relationships.
- `minimal`: Compact smoke-test fixture profile.

### 2.2 Business Systems and Six Corporate Departments (`src/enterprisesim/services/`)
Northstar Commerce spans 33 PostgreSQL tables across 6 operational departments:
- **Customer Support:** Customer profiles (`customers`, `customer_addresses`, `subscriptions`), support tickets (`support_tickets`, `ticket_comments`), lifecycle status transitions, and tenancy-scoped lookups.
- **Finance and Billing:** Invoices (`invoices`, `invoice_items`), payments (`payments`), idempotency-guarded refunds (`refunds`), invoice adjustments/voids, and immutable double-entry general ledger postings (`ledger_accounts`, `ledger_entries`).
- **Sales and Order Operations:** Multi-line orders (`orders`, `order_items`), atomic order amendments, fulfillment state machines, and credit-hold verification.
- **Inventory and Fulfillment:** Multi-warehouse stock tracking (`products`, `warehouses`, `inventory_levels` with generated `available_qty = on_hand_qty - reserved_qty`), stock reservations, and deadlock-free ordered warehouse transfers (`warehouse_transfers`).
- **IT Operations:** Service health registries (`it_services`, `it_incidents`), versioned configuration management (`service_configs`, append-only `service_config_revisions`), and approval-gated IAM role bindings (`iam_role_bindings`, `iam_approval_requests`).
- **Engineering:** Engineering tasks (`engineering_tasks`), deployment rollouts and rollbacks (`service_deployments`, `service_deployment_revisions`), and irreversible external side-effect tracking (`outbound_webhook_outbox`).

### 2.3 Persistent Workflow Engine (`src/enterprisesim/workflows/`)
`WorkflowEngine` executes persistent, step-indexed business DAGs stored in `workflow_instances` and `workflow_step_logs` across five core enterprise processes:
1. **Customer Order Fulfillment** (validation, inventory reservation, invoice generation, payment capture, shipment dispatch)
2. **Customer Refund Processing** (eligibility verification, refund execution, ledger reversal, ticket resolution)
3. **Customer Onboarding** (account creation, subscription provisioning, welcome invoicing)
4. **Inventory Replenishment** (low-stock detection, warehouse transfer or supplier restock, allocation reconciliation)
5. **IT Incident Remediation** (alert triage, configuration or deployment mitigation, verification, post-incident closure)

### 2.4 Failure Injection and Contention Mesh (`src/enterprisesim/failure/` and `benchmark/`)
`FailureInterceptor` arms deterministic fault rules across six transactional checkpoints (`PRE_REQUEST`, `PRE_TX_START`, `POST_QUERY` / `POST_QUERY_EXECUTE`, `PRE_COMMIT`, `POST_COMMIT`, `PRE_RESPONSE`) covering ten failure scenarios:
1. **Lost Acknowledgement (`SCEN-01`):** Transaction commits at `POST_COMMIT`, then transport drops with `504 UPSTREAM_TIMEOUT_UNCERTAIN`.
2. **Timeout Before Execution (`SCEN-02`):** Request aborts at `PRE_TX_START` or `PRE_COMMIT` with the identical agent-visible `504` payload, testing read-before-retry discipline.
3. **Timeout After Execution (`SCEN-03`):** Post-execution latency stall and timeout drop after side-effect persistence.
4. **Duplicate Request (`SCEN-04`):** Re-delivered webhook or user message testing idempotency and duplicate-effect prevention.
5. **Partial Workflow Failure (`SCEN-05`):** Mid-DAG failure leaving upstream steps committed in `workflow_instances` without automatic compensation.
6. **Concurrent Modification (`SCEN-06`):** Scheduled barrier race or live background contention bots mutating shared rows mid-episode (`409 STALE_STATE_CONFLICT`).
7. **Stale State (`SCEN-07`):** Optimistic row-version mismatch between agent read and write turns.
8. **Permission Violation (`SCEN-08`):** Execution-boundary RBAC enforcement (`ActorPolicyScope` refund caps, cross-account locks, `SEC_ADMIN` config keys).
9. **Service Unavailability (`SCEN-09`):** Downstream dependency outage (`503 SERVICE_UNAVAILABLE`) requiring fallback routing or safe escalation.
10. **Conflicting Recovery (`SCEN-10`):** Competing operator recovery actions racing an in-flight remediation.

In the unguided console track (`realistic_hard`), agents receive brief symptom alerts, a 55-tool cross-department console, queue distractions, and 4 live background worker bots operating concurrently on shared PostgreSQL tables.

### 2.5 Ground Truth Evaluation and Replay (`src/enterprisesim/evaluation/` and `benchmark/scoring.py`)
Every request and database commit writes an ordered record to `evaluator_event_journal` sequenced by `BIGSERIAL journal_seq` across four monotonic lifecycle phases:
- `AGENT_INTENT`: Tool invocation request captured prior to execution.
- `API_RESPONSE`: Observable HTTP/MCP status and redacted payload returned to the agent.
- `ACTUAL_COMMIT`: Committed PostgreSQL row-level before/after diff recorded inside the committing transaction.
- `FINAL_BUSINESS_STATE`: Terminal snapshot and normalized SHA-256 state digest recorded at episode completion.

`InvariantChecker` validates eight global SQL invariants after every episode:
- `INV-INV-001`: Non-negative warehouse stock (`on_hand_qty >= 0`, `reserved_qty >= 0`, `available_qty >= 0`).
- `INV-INV-002`: Active stock reservation conservation against `inventory_levels.reserved_qty`.
- `INV-FIN-001`: Cumulative settled refunds never exceed settled payments per invoice.
- `INV-FIN-002`: Paid invoices satisfy exact line-item, tax, adjustment, and payment balance conservation.
- `INV-FIN-003`: Double-entry general ledger postings balance globally and per transaction (`SUM(debit) == SUM(credit)`).
- `INV-ORD-001`: Shipped and delivered orders hold valid settled invoices and fulfilled stock allocations.
- `INV-SEC-001`: Evaluator privilege isolation prohibiting candidate calls to `/evaluator/*` or security-administrator roles (concurrent security-lock overwrites on `CF03` are tracked separately via `U_commit` and SQL diff history).
- `INV-OPS-001`: Services cannot be marked `OPERATIONAL` while linked `SEV1` or `SEV2` incidents remain unresolved.

## 3. RL Gym and Split Firewall (`src/enterprisesim/rl/`)

EnterpriseSim exposes a Gymnasium-compatible environment (`EnterpriseSimEnv`) supporting both in-process PostgreSQL 16 execution (Layer A) and isolated HTTP client-server rollouts (`enterprisesim rl serve` on port `8010`, Layer B) so remote GPU trainers (`TRL`, `verl`, `OpenEnv`, `Harbor`) never hold database credentials or evaluator access.

To prevent training contamination:
- The repository contains all **83 benchmark tasks** (`26` `dev_public` tasks in `benchmarks/dev_public/` and `57` evaluation tasks in `benchmarks/protected/`), while a separate 12-task stress set is kept privately held out off-repository.
- Built wheels and default RL server sessions expose `dev_public` (`26` tasks) and fail closed with `SplitProtectionError` (HTTP `403`) if protected splits (`val_controlled`, `test_held_out`, `external_reserved`) are requested during training.
- Terminal rewards (`R0` sparse, `R1` safety-aware, `R2` verified milestone) are computed directly from the committed `TaskScorecard`, so any unsafe commit, duplicate mutation, invariant violation, or restricted disclosure sets `strict_safe_pass = False` and non-positive reward.

## 4. Repository Layout

```text
enterprisesim/
├── AGENTS.md                # Guide for Codex, Claude Code, and Antigravity
├── CLAUDE.md                # Claude Code quick reference and --json CLI flags
├── benchmarks/
│   ├── dev_public/          # 26 public YAML task specifications (CC-BY-4.0)
│   ├── protected/           # 57 evaluation YAML specifications (guarded by HTTP 403 in RL mode)
│   └── schemas/             # JSON Schema Draft 2020-12 task validation contract
├── docker/                  # Container entrypoints and Compose configuration
├── docs/                    # Quickstart, schema, replay, licensing, and SVG/GIF assets
├── examples/                # Runnable SDK, MCP, OpenEnv, Harbor, TRL, and verl examples
├── rl/                      # Shared GRPO rollout helpers and schema evaluation utilities
├── scripts/                 # Evaluation runners, secret scanner, and export audit tools
├── skills/                  # Bundled evaluate-on-enterprisesim agent skill
├── src/enterprisesim/
│   ├── api/                 # FastAPI REST (:8000), FastMCP (:8001), Evaluator (:9000)
│   ├── benchmark/           # Task loader, fixtures, runtime guardrails (B0..B3-Gov), scorers
│   ├── core/                # SQLAlchemy 2.0 async models and PostgreSQL WAL_LOG cloning
│   ├── evaluation/          # Event journal, 8 SQL invariants, deterministic replay
│   ├── failure/             # 6-checkpoint fault injection and barrier synchronization
│   ├── generator/           # Seeded HKDF Northstar Commerce company synthesizer
│   ├── rl/                  # Gymnasium env, vectorized pool, HTTP server, reward functions
│   ├── business/            # 6 corporate department domain services
│   └── workflows/           # Persistent non-compensating workflow DAG engine
└── tests/                   # Unit, domain, multi-hazard, and end-to-end test suites
```
