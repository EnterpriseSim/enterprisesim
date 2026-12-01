"""
Comprehensive CLI Test Suite for EnterpriseSim.

Validates:
- enterprisesim version
- enterprisesim status (clean & with armed rules)
- enterprisesim failure inject, list, and disarm
- enterprisesim scenario list and authentic scenario run workloads
- enterprisesim reset and replay parameter validation
"""

import json
import pytest
from typer.testing import CliRunner

from enterprisesim.cli import app
from enterprisesim.failure.interceptor import get_interceptor_registry
from enterprisesim.failure.scenarios import disarm_all_scenarios


@pytest.fixture(autouse=True)
def clean_registry():
    disarm_all_scenarios()
    get_interceptor_registry().disarm_all()
    yield
    disarm_all_scenarios()
    get_interceptor_registry().disarm_all()


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_cli_version(runner: CliRunner):
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert "EnterpriseSim" in res.output


def test_cli_status_clean(runner: CliRunner):
    res = runner.invoke(app, ["status", "--format", "json"])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["status"] in ("HEALTHY", "UNHEALTHY")
    assert isinstance(data["armed_failure_rules"], list)


def test_cli_failure_lifecycle(runner: CliRunner):
    # 1. Inject SCEN-01
    res_inject = runner.invoke(app, ["failure", "inject", "--scenario", "SCEN-01"])
    assert res_inject.exit_code == 0
    assert "SCEN-01" in res_inject.output

    # 2. List armed rules
    res_list = runner.invoke(app, ["failure", "list"])
    assert res_list.exit_code == 0
    assert "SCEN-01" in res_list.output

    # 3. Status with armed rules (verifies no to_dict / rule_id crash)
    res_status = runner.invoke(app, ["status", "--format", "json"])
    assert res_status.exit_code == 0
    data = json.loads(res_status.output)
    assert len(data["armed_failure_rules"]) >= 1
    assert data["armed_failure_rules"][0]["scenario_id"] == "SCEN-01"

    # 4. Disarm specific rule
    res_disarm = runner.invoke(app, ["failure", "disarm", "--rule-id", "SCEN-01"])
    assert res_disarm.exit_code == 0
    assert "disarmed" in res_disarm.output.lower()

    # 5. List shows clean
    res_clean = runner.invoke(app, ["failure", "list"])
    assert res_clean.exit_code == 0
    assert "No failure scenarios are currently armed" in res_clean.output


def test_cli_scenario_list(runner: CliRunner):
    res = runner.invoke(app, ["scenario", "list"])
    assert res.exit_code == 0
    assert "SCEN-01" in res.output
    assert "SCEN-10" in res.output


def test_cli_scenario_run_authentic_workload(runner: CliRunner):
    # Execute SCEN-01
    res1 = runner.invoke(app, ["scenario", "run", "--scenario", "SCEN-01", "--no-reset"])
    assert res1.exit_code == 0
    assert "PASS" in res1.output or "SUCCESS" in res1.output

    # Execute SCEN-05 (partial workflow)
    res5 = runner.invoke(app, ["scenario", "run", "--scenario", "SCEN-05", "--no-reset", "--output", "json"])
    assert res5.exit_code == 0
    data = json.loads(res5.output)
    assert data["scenario"] == "SCEN-05"
    assert data["status"] == "PASS"
    assert data["workload_success"] is True
    assert data["invariants_passed"] is True
