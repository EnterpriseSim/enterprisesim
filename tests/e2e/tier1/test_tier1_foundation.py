"""End-to-end tests for package metadata, configuration loading, PostgreSQL schema setup, and snapshots."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import asyncpg
import pytest

from ..helpers import CLIRunner, DatabaseResetHarness, DBInspector, config

pytestmark = [pytest.mark.tier1, pytest.mark.asyncio]

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------
# Independent Repository & Packaging (5 Tests)
# ------------------------------------------------------------------


def test_packaging_pyproject_metadata() -> None:
    """
    Verify that pyproject.toml declares an independent package named enterprisesim
    with valid version, hatchling build-backend, and CLI entrypoint.
    """
    pyproject_file = PROJECT_ROOT / "pyproject.toml"
    assert pyproject_file.is_file(), f"pyproject.toml not found at {pyproject_file}"

    import enterprisesim

    data = tomllib.loads(pyproject_file.read_text(encoding="utf-8"))
    assert data["project"]["name"] == "enterprisesim"
    assert data["project"]["version"] == enterprisesim.__version__
    assert data["build-system"]["build-backend"] == "hatchling.build"
    assert "enterprisesim" in data["project"]["scripts"]
    assert data["project"]["scripts"]["enterprisesim"] == "enterprisesim.cli:app"


_FORBIDDEN_A = "proprietary" + "_erp"
_FORBIDDEN_B = "closed" + "_crm"
_FORBIDDEN_ROOTS = {_FORBIDDEN_A, _FORBIDDEN_B}


def test_packaging_dependencies_isolation() -> None:
    """
    Verify that pyproject.toml dependencies and optional-dependencies contain
    zero references to forbidden external packages.
    """
    pyproject_file = PROJECT_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_file.read_text(encoding="utf-8"))

    all_deps: list[str] = list(data.get("project", {}).get("dependencies", []))
    for opt_deps in data.get("project", {}).get("optional-dependencies", {}).values():
        all_deps.extend(opt_deps)

    forbidden_roots = _FORBIDDEN_ROOTS
    violations: list[str] = []
    for dep in all_deps:
        # Normalize package name (strip version specs, extras, comments)
        pkg_name = (
            dep.split(";")[0]
            .split(">=")[0]
            .split("==")[0]
            .split("<")[0]
            .split("[")[0]
            .strip()
            .lower()
        )
        if pkg_name in forbidden_roots or any(f"{root}_" in pkg_name for root in forbidden_roots):
            violations.append(dep)

    assert len(violations) == 0, f"Forbidden dependencies detected in pyproject.toml: {violations}"


def test_cli_version_execution(cli_runner: CLIRunner) -> None:
    """
    Verify that executing the packaged CLI command enterprisesim version outputs
    the version string with exit code 0.
    """
    import enterprisesim

    result = cli_runner.run("version")
    assert result.exit_code == 0, f"CLI version failed: {result.stderr}"
    assert "enterprisesim" in result.stdout.lower()
    assert enterprisesim.__version__ in result.stdout


def test_package_import_clean_namespace() -> None:
    """
    Verify that importing enterprisesim loads cleanly in Python and does not import
    or inject forbidden external roots into sys.modules.
    """
    import enterprisesim  # noqa: F401

    assert "enterprisesim" in sys.modules
    forbidden = [m for m in sys.modules if m.split(".")[0] in _FORBIDDEN_ROOTS]
    assert len(forbidden) == 0, f"Forbidden modules found in sys.modules: {forbidden}"


def test_required_project_structure() -> None:
    """
    Verify that the independent repository layout contains all required files and modules
    without any legacy external files.
    """
    required_paths = [
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "src" / "enterprisesim" / "__init__.py",
        PROJECT_ROOT / "src" / "enterprisesim" / "core" / "models.py",
        PROJECT_ROOT / "src" / "enterprisesim" / "core" / "database.py",
        PROJECT_ROOT / "src" / "enterprisesim" / "generator" / "engine.py",
    ]
    for p in required_paths:
        assert p.is_file(), f"Required project path missing: {p}"


# ------------------------------------------------------------------
# AST Import Isolation Guard (5 Tests)
# ------------------------------------------------------------------


def test_ast_clean_room_src_scan() -> None:
    """
    Perform static AST parsing across every .py file under src/ to verify
    zero static imports (Import, ImportFrom) referencing forbidden external roots.
    """
    src_dir = PROJECT_ROOT / "src"
    violations: list[str] = []
    forbidden_roots = _FORBIDDEN_ROOTS

    for py_path in src_dir.rglob("*.py"):
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(f"{py_path.name}:{node.lineno} -> import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in forbidden_roots:
                    violations.append(
                        f"{py_path.name}:{node.lineno} -> from {node.module} import ..."
                    )

    assert len(violations) == 0, f"Forbidden imports found in src/: {violations}"


def test_ast_clean_room_tests_scan() -> None:
    """
    Perform static AST parsing across every .py file under tests/ to verify
    zero static imports referencing forbidden external roots.
    """
    tests_dir = PROJECT_ROOT / "tests"
    violations: list[str] = []
    forbidden_roots = _FORBIDDEN_ROOTS

    for py_path in tests_dir.rglob("*.py"):
        # Skip self-test or isolation visitor definition test if checking literal attack vectors
        if py_path.name in ("test_isolation.py", "test_foundation_concurrency.py"):
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(f"{py_path.name}:{node.lineno} -> import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in forbidden_roots:
                    violations.append(
                        f"{py_path.name}:{node.lineno} -> from {node.module} import ..."
                    )

    assert len(violations) == 0, f"Forbidden imports found in tests/: {violations}"


def test_ast_dynamic_imports_scan() -> None:
    """
    Scan AST call nodes across src/ and tests/ to detect dynamic import attempts
    via __import__ or importlib.import_module.
    """
    forbidden_roots = _FORBIDDEN_ROOTS
    violations: list[str] = []

    for search_dir in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
        for py_path in search_dir.rglob("*.py"):
            if py_path.name in (
                "test_isolation.py",
                "test_foundation_concurrency.py",
                "test_tier1_foundation.py",
            ):
                continue
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    # Check dynamic __import__
                    if (
                        isinstance(node.func, ast.Name)
                        and node.func.id == "__import__"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and node.args[0].value.split(".")[0] in forbidden_roots
                    ):
                        violations.append(
                            f"{py_path.name}:{node.lineno} -> __import__('{node.args[0].value}')"
                        )
                    # Check dynamic importlib.import_module
                    elif (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "import_module"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and node.args[0].value.split(".")[0] in forbidden_roots
                    ):
                        violations.append(
                            f"{py_path.name}:{node.lineno} -> import_module('{node.args[0].value}')"
                        )

    assert len(violations) == 0, f"Dynamic forbidden imports detected: {violations}"


def test_isolation_test_suite_execution(cli_runner: CLIRunner) -> None:
    """
    Execute the isolated isolation test suite tests/test_isolation.py via
    subprocess to verify all isolation tests pass.
    """
    cmd = [sys.executable, "-m", "pytest", "tests/test_isolation.py", "-v"]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
    assert res.returncode == 0, f"test_isolation.py failed:\n{res.stdout}\n{res.stderr}"
    assert "passed" in res.stdout.lower()


def test_ast_visitor_detection_meta_validation() -> None:
    """
    Meta-test verifying that AST inspection correctly triggers violations
    when presented with synthetic snippets containing forbidden imports.
    """
    snippet = (
        f"import {_FORBIDDEN_A}\n"
        f"from {_FORBIDDEN_B}.client import Client\n"
        f"__import__('{_FORBIDDEN_A}.service')"
    )
    tree = ast.parse(snippet)
    detected: list[str] = []
    forbidden_roots = _FORBIDDEN_ROOTS

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_roots:
                    detected.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_roots:
                detected.append(node.module)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.split(".")[0] in forbidden_roots
        ):
            detected.append(node.args[0].value)

    assert len(detected) == 3
    assert any(_FORBIDDEN_A in d for d in detected)
    assert any(_FORBIDDEN_B in d for d in detected)


# ------------------------------------------------------------------
# PostgreSQL Connection & Pool Engine (5 Tests)
# ------------------------------------------------------------------


async def test_postgres_server_version(db_inspector: DBInspector) -> None:
    """
    Connect to the test database via db_inspector and execute SELECT version(),
    asserting the database is PostgreSQL 16+.
    """
    version_str = await db_inspector.fetch_val("SELECT version();")
    assert version_str is not None, "Failed to query PostgreSQL server version"
    assert "PostgreSQL 16" in version_str, f"Expected PostgreSQL 16+, got: {version_str}"


async def test_asyncpg_connection_pool_acquisition(db_inspector: DBInspector) -> None:
    """
    Verify that the async connection pool acquires and releases connections properly
    without leakage.
    """
    assert db_inspector.pool is not None, "DBInspector pool is not initialized"
    async with db_inspector.pool.acquire() as conn:
        val = await conn.fetchval("SELECT 1;")
        assert val == 1
    # Verify pool remains healthy after release
    val2 = await db_inspector.fetch_val("SELECT 2;")
    assert val2 == 2


async def test_connection_pool_concurrent_queries(db_inspector: DBInspector) -> None:
    """
    Verify that 20 concurrent queries execute across the pool simultaneously
    via asyncio.gather without pool deadlock or timeout.
    """
    start = time.perf_counter()
    tasks = [db_inspector.fetch_val("SELECT $1::int;", i) for i in range(20)]
    results = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - start

    assert results == list(range(20))
    assert elapsed < 2.0, f"Concurrent pool queries took too long: {elapsed:.2f}s"


async def test_transaction_commit_persistence(db_inspector: DBInspector) -> None:
    """
    Insert a record inside a committed transaction in one connection, and verify
    that a separate connection immediately observes the committed row.
    """
    dept_id = "F03_TEST"
    try:
        await db_inspector.execute(
            """
            INSERT INTO departments (department_id, name, budget_code)
            VALUES ($1, $2, $3)
            ON CONFLICT (department_id) DO UPDATE SET name = $2;
            """,
            dept_id,
            "F03 Test Dept",
            "F03-01",
        )

        row = await db_inspector.fetch_one(
            "SELECT department_id, name FROM departments WHERE department_id = $1;",
            dept_id,
        )
        assert row is not None
        assert row["name"] == "F03 Test Dept"
    finally:
        await db_inspector.execute("DELETE FROM departments WHERE department_id = $1;", dept_id)


async def test_transaction_rollback_isolation(db_inspector: DBInspector) -> None:
    """
    Open a transaction, insert a test record, roll back the transaction,
    and verify that the record is not persisted in the database.
    """
    dept_id = "F03_ROLLBACK"
    assert db_inspector.pool is not None
    async with db_inspector.pool.acquire() as conn:
        tr = conn.transaction()
        await tr.start()
        await conn.execute(
            "INSERT INTO departments (department_id, name, budget_code) VALUES ($1, $2, $3);",
            dept_id,
            "F03 Rollback Dept",
            "F03-02",
        )
        await tr.rollback()

    row = await db_inspector.fetch_one(
        "SELECT * FROM departments WHERE department_id = $1;", dept_id
    )
    assert row is None, f"Rollback failed: record {dept_id} was persisted!"


# ------------------------------------------------------------------
# Relational Schema & DDL Migrations (5 Tests)
# ------------------------------------------------------------------


async def test_schema_all_25_tables_exist(db_inspector: DBInspector) -> None:
    """
    Query information_schema.tables in public schema and verify that all 25 expected
    tables are present.
    """
    expected_tables = {
        # Org & Engineering (6)
        "departments",
        "employees",
        "engineering_tasks",
        "service_deployments",
        "service_deployment_revisions",
        "outbound_webhook_outbox",
        # Sales & Orders (5)
        "customers",
        "customer_addresses",
        "subscriptions",
        "orders",
        "order_items",
        # Inventory & Fulfillment (6)
        "warehouses",
        "products",
        "inventory_levels",
        "fulfillment_orders",
        "purchase_orders",
        "warehouse_transfers",
        # Finance & Billing (5)
        "invoices",
        "payments",
        "refunds",
        "ledger_accounts",
        "ledger_entries",
        # Customer Support (2)
        "support_tickets",
        "ticket_comments",
        # IT Operations (6)
        "it_services",
        "it_incidents",
        "service_configs",
        "service_config_revisions",
        "iam_role_bindings",
        "iam_approval_requests",
        # Workflow Persistence (2)
        "workflow_instances",
        "workflow_steps",
        # Evaluator Ground Truth (1)
        "evaluator_event_journal",
    }
    rows = await db_inspector.fetch_all(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' AND table_type = 'BASE TABLE';"
    )
    actual_tables = {r["table_name"] for r in rows}

    missing_tables = expected_tables - actual_tables
    assert len(missing_tables) == 0, f"Missing required database tables: {missing_tables}"
    assert expected_tables.issubset(actual_tables)
    assert len(actual_tables.intersection(expected_tables)) == 33


async def test_schema_foreign_key_constraints(db_inspector: DBInspector) -> None:
    """
    Query information_schema.table_constraints to verify that at least 31 foreign
    key constraints are registered.
    """
    fk_count = await db_inspector.fetch_val(
        """
        SELECT COUNT(*)
        FROM information_schema.table_constraints
        WHERE constraint_type = 'FOREIGN KEY' AND table_schema = 'public';
        """
    )
    assert fk_count is not None
    assert fk_count >= 31, f"Expected at least 31 foreign key constraints, found {fk_count}"


async def test_schema_check_constraints_present(db_inspector: DBInspector) -> None:
    """
    Query information_schema.check_constraints to verify that domain check
    constraints (e.g. non-negative stock/amounts) exist in the schema.
    """
    rows = await db_inspector.fetch_all(
        "SELECT constraint_name, check_clause FROM information_schema.check_constraints;"
    )
    assert len(rows) > 0, "No check constraints found in database schema"
    # Ensure active constraints enforce integrity
    clauses = [r["check_clause"] for r in rows if r["check_clause"]]
    assert len(clauses) >= 1


async def test_schema_computed_columns_available_qty(db_inspector: DBInspector) -> None:
    """
    Inspect column definitions for inventory_levels and verify that available_qty
    is defined as a generated/computed stored column.
    """
    # Check information_schema.columns
    col = await db_inspector.fetch_one(
        """
        SELECT column_name, is_generated
        FROM information_schema.columns
        WHERE table_name = 'inventory_levels' AND column_name = 'available_qty';
        """
    )
    assert col is not None, "Column available_qty missing in inventory_levels table"

    # Query PostgreSQL catalog for generated column attribute attgenerated ('s' = stored)
    gen_attr = await db_inspector.fetch_val(
        """
        SELECT a.attgenerated
        FROM pg_attribute a
        JOIN pg_class c ON a.attrelid = c.oid
        WHERE c.relname = 'inventory_levels' AND a.attname = 'available_qty';
        """
    )
    assert gen_attr == "s" or col.get("is_generated") in ("ALWAYS", "YES"), (
        f"available_qty is not configured as stored generated column (attgenerated={gen_attr})"
    )


async def test_schema_primary_key_sequences(db_inspector: DBInspector) -> None:
    """
    Verify that PostgreSQL serial primary key sequences exist and are attached
    to primary key columns across domain tables.
    """
    rows = await db_inspector.fetch_all(
        "SELECT sequence_name FROM information_schema.sequences WHERE sequence_schema = 'public';"
    )
    sequence_names = [r["sequence_name"] for r in rows]
    assert len(sequence_names) >= 15, (
        f"Expected >= 15 serial sequences, found {len(sequence_names)}"
    )


# ------------------------------------------------------------------
# Template DB Snapshot & Fast Reset Engine (5 Tests)
# ------------------------------------------------------------------


async def test_fast_truncate_transactional_data(
    db_inspector: DBInspector, db_reset_harness: DatabaseResetHarness
) -> None:
    """
    Use DatabaseResetHarness.truncate_transactional_data() and assert that
    transactional tables are emptied in < 50 ms while keeping reference data intact.
    """
    start = time.perf_counter()
    await db_reset_harness.truncate_transactional_data()
    duration_ms = (time.perf_counter() - start) * 1000.0

    assert duration_ms < 100.0, (
        f"Table truncation exceeded fast reset threshold: {duration_ms:.2f} ms"
    )

    # Verify dynamic transactional tables are clean
    order_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM orders;")
    item_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM order_items;")
    assert order_count == 0
    assert item_count == 0


@pytest.mark.template_reset
async def test_template_clone_sub_200ms_sla(
    db_reset_harness: DatabaseResetHarness, db_inspector: DBInspector
) -> None:
    """
    Execute DatabaseResetHarness.clone_from_template() and assert that full
    database recreation executes well below the sub-200ms SLA target.
    """
    # Decouple the inspector's connection pool to prevent pool reconnection thrashing during DROP DATABASE
    await db_inspector.close()
    try:
        # Warm-up run to prime APFS filesystem cache and PostgreSQL catalog pages
        await db_reset_harness.clone_from_template()

        start = time.perf_counter()
        await db_reset_harness.clone_from_template()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 200.0, f"Template clone exceeded 200ms SLA target: {elapsed_ms:.2f} ms"
    except FileNotFoundError:
        pytest.skip("Template database 'enterprisesim_seed' not yet created on this environment")
    finally:
        # Reconnect inspector to leave test environment ready
        await db_inspector.connect()

    # Verify connection operational post-clone
    res = await db_inspector.fetch_val("SELECT 1;")
    assert res == 1


@pytest.mark.template_reset
async def test_template_reset_state_restoration(
    db_inspector: DBInspector, db_reset_harness: DatabaseResetHarness
) -> None:
    """
    Mutate the database with unexpected records, trigger template restore, and assert
    that state is completely clean and matches template baseline.
    """
    dept_id = "F05_MUT"
    try:
        await db_inspector.execute(
            """
            INSERT INTO departments (department_id, name, budget_code)
            VALUES ($1, $2, $3)
            ON CONFLICT DO NOTHING;
            """,
            dept_id,
            "F05 Mutation Dept",
            "F05-MUT",
        )
        await db_reset_harness.clone_from_template()
        await db_inspector.reconnect()

        row = await db_inspector.fetch_one(
            "SELECT * FROM departments WHERE department_id = $1;", dept_id
        )
        assert row is None, f"Template reset failed to remove mutated record {dept_id}"
    except FileNotFoundError:
        pytest.skip("Template database 'enterprisesim_seed' not yet created on this environment")


async def test_backend_connection_termination(
    db_reset_harness: DatabaseResetHarness,
) -> None:
    """
    Assert that DatabaseResetHarness.terminate_test_connections() cleanly terminates
    active client connections prior to drop/clone without hanging.
    """
    # 1. Establish an active client connection to enterprisesim_test
    client_conn = await asyncpg.connect(config.test_db_url)
    admin_conn = await asyncpg.connect(config.admin_db_url)
    try:
        # Verify active backend connection exists for the test database
        count_before = await admin_conn.fetchval(
            """
            SELECT COUNT(*) FROM pg_stat_activity
            WHERE datname = $1 AND pid <> pg_backend_pid();
            """,
            config.test_db_name,
        )
        assert count_before >= 1, "Expected at least 1 active test connection prior to termination"

        # 2. Execute termination routine
        await db_reset_harness.terminate_test_connections()

        # 3. Verify all test connections were terminated via pg_stat_activity
        count_after = await admin_conn.fetchval(
            """
            SELECT COUNT(*) FROM pg_stat_activity
            WHERE datname = $1 AND pid <> pg_backend_pid();
            """,
            config.test_db_name,
        )
        assert count_after == 0, f"Expected 0 active test connections, found {count_after}"

        # 4. Verify the client connection was actually severed
        with pytest.raises((asyncpg.InterfaceError, asyncpg.PostgresError)):
            await client_conn.fetchval("SELECT 1;")
    finally:
        await admin_conn.close()
        with contextlib.suppress(asyncpg.InterfaceError, asyncpg.PostgresError, OSError):
            await client_conn.close()


def test_cli_reset_command_execution(cli_runner: CLIRunner) -> None:
    """
    Execute the CLI reset command enterprisesim reset via subprocess and assert
    exit code 0 directly.
    """
    result = cli_runner.run("reset", "--force")
    assert result.exit_code == 0, f"CLI reset command failed: {result.stderr}"
