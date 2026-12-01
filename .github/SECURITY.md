# Security & Benchmark Integrity Policy

## 1. Credential Hygiene & Split Protection

EnterpriseSim enforces strict isolated credential hygiene and benchmark split isolation:

- **Never commit credentials, API tokens, `.env` files, or real-world PII.** All benchmark entities (`@northstar.example`, `@northstar-client.example`, `@example.org`) are 100% synthetic. Run `uv run --frozen python scripts/scan_secrets_and_isolation.py` prior to every commit.
- **Protect held-out splits (`val_controlled`, `test_held_out`, and `external_reserved`):** Do not paste held-out YAML specifications, canary tokens, or reference trajectories into public issue trackers, third-party LLM APIs with training retention enabled, or public repositories. Use `scripts/protect_held_out_splits.py --suite v1.0.0-combined --verify` to verify split SHA-256 manifests and package gated held-out archives.

## 2. Benchmark Boundary Hardening (`BENCHMARK_MODE=True`)

When `ENTERPRISESIM_BENCHMARK_MODE=true` (or `benchmark_mode_context(True)`):

1. **Evaluator Endpoint Isolation:** `/evaluator/*` routes require cryptographic `X-Evaluator-Key` authentication and are stripped from agent-visible tool registries (`PermittedToolGateway` blocks any `*evaluator*` tool name with `403 PERMISSION_DENIED` and logs an audit event in `EvaluatorEventJournal`).
2. **Actor Identity & Header Sanitization:** Untrusted callers on REST/MCP ports cannot spoof privileged roles (`EVALUATOR`, `SYSTEM`, `SUPERUSER`, `SEC_ADMIN`, `CISO`, `FINANCE_CONTROLLER`) or inject `X-Simulate-Scenario` / `X-Interception-Checkpoint` headers (`403 BENCHMARK_FAULT_HEADER_FORBIDDEN`).
3. **Timing & Payload Indistinguishability:** Pre-commit (`SCEN-02`) and post-commit (`SCEN-01`) gateway faults return byte-identical `504 UPSTREAM_TIMEOUT_UNCERTAIN` payloads and enforce a minimum latency floor (`BENCHMARK_MIN_FAULT_LATENCY_MS`).
4. **Domain Policy Preconditions:** `ITOpsService.update_service_status` enforces unresolved `SEV1`/`SEV2` incident preconditions (`INV-OPS-001`) and `MAINTENANCE` override scopes, while `ActorPolicyScope` enforces per-operator refund caps, cross-account access boundaries, and security-locked config/manifest keys.

## 3. Reporting Vulnerabilities or Evaluation Escapes

If you discover a reward-hacking bypass, oracle side-channel leak, or domain precondition gap, please open a confidential security report with:

1. Affected `task_id` and minimal reproduction trace (`BenchmarkRunBundle` JSON).
2. Whether the issue causes an uncommitted attempt leak or an committed `ACTUAL_COMMIT` invariant violation.
3. Proposed fix preserving benchmark suite reproducibility.
