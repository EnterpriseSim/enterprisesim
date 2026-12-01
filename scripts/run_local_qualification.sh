#!/usr/bin/env bash
# EnterpriseSim — Reproducible Local Qualification Test Runner (Zero GPU, No GitHub Actions)
# Runs each test category separately against local PostgreSQL 16 and prints exact counts.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
export PYTHONPATH="src:."

echo "=== EnterpriseSim Local Qualification Suite ==="
echo "Python: $("$PYTHON" --version)"
echo "PostgreSQL check:"
pg_isready || true

run_suite() {
  local label="$1"
  shift
  echo ""
  echo ">>> [$label]"
  "$PYTHON" -m pytest -q "$@"
}

run_suite "1. Unit & Validation Tests" \
  tests/test_server_422_and_benchmark_integrity.py \
  tests/test_rl_grpo_qualification.py

run_suite "2. PostgreSQL Database & Isolation Tests" \
  tests/test_database.py \
  tests/test_isolation.py \
  tests/test_generator.py

run_suite "3. REST API & MCP Protocol Tests" \
  tests/test_api_dual_interfaces.py \
  tests/test_cli.py

run_suite "4. Evaluator & Business Systems Tests" \
  tests/test_business_systems.py \
  tests/test_workflows.py \
  tests/test_evaluation_engine.py

run_suite "5. RL Environment & Split-Protection Tests" \
  tests/test_rl_environment.py \
  tests/test_rl_framework_integrations.py

run_suite "6. Fault-Injection & Concurrency Tests" \
  tests/test_failure_scenarios.py \
  tests/test_v1_concurrency_and_runtimes.py \
  tests/test_b3gov_degraded_metadata.py

run_suite "7. End-to-End 83-Task Benchmark Qualification" \
  tests/test_v1_advanced_83_tasks.py \
  tests/test_v1_realistic_hard_mode.py

echo ""
echo "=== ALL LOCAL QUALIFICATION SUITES COMPLETED ==="
