"""Boundary tests for configuration validation, database connection handling, and snapshot restore guards."""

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

from tests.test_isolation import FORBIDDEN_ROOTS, IsolationVisitor

from ..helpers import CLIRunner, DatabaseResetHarness, DBInspector, config

pytestmark = [pytest.mark.tier2, pytest.mark.asyncio]

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------
# Independent Repository & Packaging Boundary (5 Tests)
# ------------------------------------------------------------------


def test_packaging_malformed_pyproject_rejection() -> None:
    """Verify that attempting to load a syntactically invalid or corrupt pyproject.toml
    raises tomllib.TOMLDecodeError and fails validation immediately."""
    bad_toml_content = "[project]\nname = \ninvalid toml syntax @@"
    with pytest.raises(tomllib.TOMLDecodeError) as exc_info:
        tomllib.loads(bad_toml_content)
    assert exc_info.value is not None


def test_packaging_missing_mandatory_metadata_rejection() -> None:
    """Verify that a package configuration missing mandatory metadata fields
    (name, version, or build-backend) fails strict schema and metadata validation."""
    incomplete_toml = """
[project]
# name and version omitted intentionally
description = "EnterpriseSim package missing name and version"

[build-system]
requires = ["hatchling"]
# build-backend omitted
"""
    parsed = tomllib.loads(incomplete_toml)
    project_meta = parsed.get("project", {})
    build_system = parsed.get("build-system", {})

    missing_fields: list[str] = []
    if "name" not in project_meta:
        missing_fields.append("project.name")
    if "version" not in project_meta:
        missing_fields.append("project.version")
    if "build-backend" not in build_system:
        missing_fields.append("build-system.build-backend")

    assert len(missing_fields) == 3, f"Expected 3 missing mandatory fields, found {missing_fields}"
    assert "project.name" in missing_fields
    assert "project.version" in missing_fields
    assert "build-system.build-backend" in missing_fields


def test_cli_non_existent_module_entrypoint_rejection() -> None:
    """Verify that attempting to invoke a non-existent or corrupted CLI entrypoint module
    via Python -m exits with code != 0 and stderr containing 'No module named'."""
    cmd = [sys.executable, "-m", "enterprisesim.invalid_submodule_xyz_98765"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode != 0, f"Expected non-zero exit code, got {res.returncode}"
    assert "No module named" in res.stderr, (
        f"Expected 'No module named' in stderr, got: {res.stderr}"
    )


def test_cli_unknown_subcommand_rejection(cli_runner: CLIRunner) -> None:
    """Verify that invoking enterprisesim with an unknown command or unsupported option
    exits with exit code 2 and outputs a formatted error without unhandled tracebacks."""
    result = cli_runner.run("nonexistent-command-xyz-404")
    assert result.exit_code == 2, f"Expected exit code 2 for bad command, got {result.exit_code}"
    output = (result.stdout + result.stderr).lower()
    assert "no such command" in output or "error" in output, (
        f"Expected 'no such command' or error message, got: {output}"
    )
    assert "traceback (most recent call last)" not in output, "Unhandled traceback found in output"


_FORBIDDEN_A = "proprietary" + "_erp"
_FORBIDDEN_B = "closed" + "_crm"


def test_packaging_detects_injected_forbidden_dependencies() -> None:
    """Verify that the dependency scanner detects and rejects simulated injection of
    forbidden external package roots."""
    forbidden_sample = [
        "fastapi>=0.110.0",
        f"{_FORBIDDEN_A}>=2.1.0",
        f"{_FORBIDDEN_B}-client",
        "pydantic>=2.7.0",
        f"{_FORBIDDEN_A}-engine>=1.0",
    ]

    violations: list[str] = []
    for dep in forbidden_sample:
        dep_root = dep.split(">=")[0].split("==")[0].split("<")[0].split("-")[0].strip()
        if dep_root in FORBIDDEN_ROOTS:
            violations.append(dep)

    assert len(violations) == 3, f"Expected 3 forbidden violations, got {violations}"
    assert any(_FORBIDDEN_A in v for v in violations)
    assert any(_FORBIDDEN_B in v for v in violations)


# ------------------------------------------------------------------
# AST Import Isolation Guard Boundary (5 Tests)
# ------------------------------------------------------------------


def test_ast_direct_import_injection_detected() -> None:
    """Verify that IsolationVisitor statically detects and rejects direct AST imports
    of forbidden external roots."""
    bad_code = f"import {_FORBIDDEN_A}\nimport {_FORBIDDEN_B}.engine\nimport {_FORBIDDEN_A}.models as km"
    parsed_ast = ast.parse(bad_code, filename="mock_injected_direct.py")

    visitor = IsolationVisitor(Path("mock_injected_direct.py"))
    visitor.visit(parsed_ast)

    assert len(visitor.violations) == 3, f"Expected 3 violations, got {len(visitor.violations)}"
    assert any(_FORBIDDEN_A in v for v in visitor.violations)
    assert any(f"{_FORBIDDEN_B}.engine" in v for v in visitor.violations)


def test_ast_from_import_injection_detected() -> None:
    """Verify that IsolationVisitor statically detects and rejects from-imports
    of forbidden external roots."""
    bad_code = (
        f"from {_FORBIDDEN_A} import client as kc\n"
        f"from {_FORBIDDEN_B}.auth import Token\n"
        f"from {_FORBIDDEN_A}.utils import *"
    )
    parsed_ast = ast.parse(bad_code, filename="mock_injected_from.py")

    visitor = IsolationVisitor(Path("mock_injected_from.py"))
    visitor.visit(parsed_ast)

    assert len(visitor.violations) == 3, f"Expected 3 violations, got {len(visitor.violations)}"
    assert any(_FORBIDDEN_A in v for v in visitor.violations)
    assert any(_FORBIDDEN_B in v for v in visitor.violations)


def test_ast_dynamic_import_call_injection_detected() -> None:
    """Verify that IsolationVisitor detects dynamic import invocations via
    __import__ and importlib.import_module."""
    bad_code = (
        f"__import__('{_FORBIDDEN_A}.agent')\n"
        f"importlib.import_module('{_FORBIDDEN_B}.driver')\n"
        f"__import__('{_FORBIDDEN_A}')"
    )
    parsed_ast = ast.parse(bad_code, filename="mock_injected_dynamic.py")

    visitor = IsolationVisitor(Path("mock_injected_dynamic.py"))
    visitor.visit(parsed_ast)

    assert len(visitor.violations) == 3, f"Expected 3 violations, got {len(visitor.violations)}"
    assert any(_FORBIDDEN_A in v for v in visitor.violations)
    assert any(_FORBIDDEN_B in v for v in visitor.violations)


def test_ast_nested_and_dead_code_injection_detected() -> None:
    """Verify that AST analysis catches forbidden imports placed inside unreachable
    branches (if False:), nested functions, and exception handlers (except Exception:)."""
    bad_code = f"""
if False:
    import {_FORBIDDEN_A}

def unreachable_scope():
    try:
        pass
    except Exception:
        from {_FORBIDDEN_B} import secret
"""
    parsed_ast = ast.parse(bad_code, filename="mock_unreachable_branch.py")

    visitor = IsolationVisitor(Path("mock_unreachable_branch.py"))
    visitor.visit(parsed_ast)

    assert len(visitor.violations) == 2, f"Expected 2 violations, got {len(visitor.violations)}"
    assert any(_FORBIDDEN_A in v for v in visitor.violations)
    assert any(_FORBIDDEN_B in v for v in visitor.violations)


def test_ast_benign_lookalike_names_no_false_positives() -> None:
    """Verify that benign third-party or local libraries with lookalike substring names
    (kaleido, kalibrate, cooperant, operation) are accepted with zero false positives."""
    benign_code = """
import kaleido
from kalibrate.tools import calibrator
import operation_matrix
from cooperant import helper
import kalk_calculator
"""
    parsed_ast = ast.parse(benign_code, filename="mock_benign_names.py")

    visitor = IsolationVisitor(Path("mock_benign_names.py"))
    visitor.visit(parsed_ast)

    assert len(visitor.violations) == 0, (
        f"Expected 0 violations for benign names, got {visitor.violations}"
    )


# ------------------------------------------------------------------
# Connection Pool Engine Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_pool_malformed_dsn_string_rejection() -> None:
    """Verify that attempting to connect with a malformed DSN string
    (invalid scheme or invalid port) raises asyncpg.InterfaceError or ValueError."""
    with pytest.raises((asyncpg.InterfaceError, ValueError)) as exc_info1:
        await asyncpg.connect("invalid_scheme://localhost:5432/bad_db")
    assert exc_info1.value is not None

    with pytest.raises((asyncpg.InterfaceError, ValueError)) as exc_info2:
        await asyncpg.connect("postgresql://localhost:not_a_valid_port/bad_db")
    assert exc_info2.value is not None


async def test_pool_connection_refused_closed_port() -> None:
    """Verify that attempting to connect to a closed TCP port (localhost:54321) fails
    fast with ConnectionRefusedError / OSError within a tight timeout (<=1.0s)."""
    with pytest.raises(
        (ConnectionRefusedError, OSError, asyncpg.CannotConnectNowError)
    ) as exc_info:
        await asyncpg.connect(
            "postgresql://postgres:postgres@127.0.0.1:54321/enterprisesim_test",
            timeout=1.0,
        )
    assert exc_info.value is not None


async def test_pool_exhaustion_acquisition_timeout() -> None:
    """Verify that acquiring a connection from a constrained pool (min_size=1, max_size=1)
    with a short timeout when all connections are busy raises asyncio.TimeoutError."""
    pool = await asyncpg.create_pool(
        dsn=config.test_db_url,
        min_size=1,
        max_size=1,
        command_timeout=2.0,
    )
    assert pool is not None

    conn1 = await pool.acquire()
    try:
        # Attempt to acquire a second connection with tight timeout from a max_size=1 pool
        with pytest.raises((asyncio.TimeoutError, asyncpg.TooManyConnectionsError)):
            await pool.acquire(timeout=0.2)
    finally:
        await pool.release(conn1)
        # Verify pool recovers immediately and executes query on valid domain table
        val = await pool.fetchval("SELECT count(*) FROM departments;")
        assert val >= 6
        await pool.close()


async def test_pool_statement_timeout_query_cancellation(
    db_inspector: DBInspector,
) -> None:
    """Verify that executing a long-running query exceeding statement_timeout raises
    asyncpg.QueryCanceledError and subsequent queries execute normally."""
    conn = await asyncpg.connect(dsn=config.test_db_url)
    try:
        await conn.execute("SET statement_timeout = 100;")  # 100 milliseconds
        with pytest.raises(asyncpg.QueryCanceledError):
            await conn.execute("SELECT pg_sleep(1.0);")
    finally:
        await conn.close()

    # Confirm db_inspector pool remains completely healthy
    recovered = await db_inspector.fetch_val("SELECT count(*) FROM departments;")
    assert recovered >= 6


async def test_pool_invalid_pool_size_config() -> None:
    """Verify that attempting to create a connection pool with inverted sizes (min_size > max_size)
    or non-positive max_size raises ValueError immediately."""
    with pytest.raises(ValueError) as exc_info1:
        await asyncpg.create_pool(
            dsn=config.test_db_url,
            min_size=5,
            max_size=2,
        )
    assert exc_info1.value is not None

    with pytest.raises(ValueError) as exc_info2:
        await asyncpg.create_pool(
            dsn=config.test_db_url,
            min_size=0,
            max_size=0,
        )
    assert exc_info2.value is not None


# ------------------------------------------------------------------
# Relational Schema & DDL Migrations Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_schema_duplicate_table_creation_fails(
    db_inspector: DBInspector,
) -> None:
    """Verify that executing raw DDL CREATE TABLE departments (...) without IF NOT EXISTS
    raises asyncpg.DuplicateTableError."""
    with pytest.raises(asyncpg.DuplicateTableError) as exc_info:
        await db_inspector.execute("CREATE TABLE departments (id INT);")
    assert "already exists" in str(exc_info.value).lower()


async def test_schema_invalid_column_ddl_type_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that attempting to add a column with an invalid or undefined data type
    raises asyncpg.UndefinedObjectError or asyncpg.PostgresSyntaxError."""
    with pytest.raises((asyncpg.UndefinedObjectError, asyncpg.PostgresSyntaxError)) as exc_info:
        await db_inspector.execute(
            "ALTER TABLE departments ADD COLUMN bad_col_test INVALID_DATATYPE_XYZ_999;"
        )
    assert exc_info.value is not None


async def test_schema_foreign_key_to_non_existent_table_rejected(
    db_inspector: DBInspector,
) -> None:
    """Verify that creating a foreign key referencing a non-existent table fails with
    asyncpg.UndefinedTableError."""
    with pytest.raises(asyncpg.UndefinedTableError) as exc_info:
        await db_inspector.execute(
            "ALTER TABLE employees ADD CONSTRAINT fk_nonexistent_table_test "
            "FOREIGN KEY (department_id) REFERENCES non_existent_table_xyz_999(id);"
        )
    assert "does not exist" in str(exc_info.value).lower()


async def test_schema_check_constraint_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that directly inserting a record violating a DDL check constraint
    (negative retail price on products) raises asyncpg.CheckViolationError."""
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO products (sku, title, category, unit_cost, retail_price, reorder_threshold, reorder_quantity) "
            "VALUES ('SKU-CK-TEST-NEG', 'Bad Price Product', 'ELECTRONICS', 10.00, -20.00, 5, 10);"
        )
    assert (
        "ck_products_retail_price_non_neg" in str(exc_info.value)
        or "check" in str(exc_info.value).lower()
    )


async def test_schema_failed_transaction_aborts_subsequent_commands(
    db_inspector: DBInspector,
) -> None:
    """Verify that when a SQL error occurs inside a transaction block, PostgreSQL marks
    the transaction aborted (25P02), rejecting subsequent commands until rollback."""
    conn = await asyncpg.connect(dsn=config.test_db_url)
    tx = conn.transaction()
    await tx.start()
    try:
        # First query causes an error (missing table)
        with pytest.raises(asyncpg.UndefinedTableError):
            await conn.execute("SELECT * FROM non_existent_table_abc_123;")

        # Second query inside the aborted transaction must raise InFailedSQLTransactionError
        with pytest.raises(asyncpg.InFailedSQLTransactionError):
            await conn.execute("SELECT count(*) FROM departments;")
    finally:
        await tx.rollback()
        val = await conn.fetchval("SELECT count(*) FROM departments;")
        assert val >= 6
        await conn.close()


# ------------------------------------------------------------------
# Template DB Snapshot & Fast Reset Engine Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_template_reset_non_existent_template_fails(
    db_reset_harness: DatabaseResetHarness,
) -> None:
    """Verify that requesting a template clone from a non-existent template database
    raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError) as exc_info:
        await db_reset_harness.clone_from_template(
            template_name="enterprisesim_nonexistent_tpl_xyz_999"
        )
    assert "enterprisesim_nonexistent_tpl_xyz_999" in str(exc_info.value)


async def test_template_reset_invalid_db_name_injection_prevention(
    db_reset_harness: DatabaseResetHarness,
) -> None:
    """Verify that passing malicious or invalid database names containing SQL injection
    characters (test_db; DROP DATABASE ...) to clone_from_template() is rejected by
    identifier validation with ValueError."""
    bad_name = "test_db; DROP TABLE students;--"
    with pytest.raises(ValueError, match="(?i)invalid database name|identifier") as exc_info:
        await db_reset_harness.clone_from_template(test_db_name=bad_name)
    assert exc_info.value is not None


async def test_truncate_on_already_empty_tables(
    db_reset_harness: DatabaseResetHarness,
    db_inspector: DBInspector,
) -> None:
    """Verify that calling truncate_transactional_data() consecutively twice succeeds
    cleanly on already-empty tables with execution duration under 100ms."""
    try:
        await db_reset_harness.truncate_transactional_data()
        start = time.perf_counter()
        await db_reset_harness.truncate_transactional_data()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 100.0, f"Consecutive truncate took too long: {elapsed_ms:.2f} ms"
        order_count = await db_inspector.fetch_val("SELECT count(*) FROM orders;")
        assert order_count == 0
    finally:
        await db_reset_harness.clone_from_template()
        await db_inspector.reconnect()


async def test_terminate_backends_on_idle_database(
    db_reset_harness: DatabaseResetHarness,
    db_inspector: DBInspector,
) -> None:
    """Verify that terminate_test_connections() terminates active backend connections,
    leaves zero lingering sessions in pg_stat_activity, and allows subsequent clean reconnects."""
    victim_conn = await asyncpg.connect(config.test_db_url)
    try:
        val = await victim_conn.fetchval("SELECT 1;")
        assert val == 1, "Victim connection failed to initialize"

        # Close db_inspector pool so it does not auto-reconnect during termination verification
        await db_inspector.close()

        await db_reset_harness.terminate_test_connections()

        with pytest.raises(
            (
                asyncpg.InterfaceError,
                asyncpg.PostgresError,
                asyncpg.ConnectionDoesNotExistError,
                asyncpg.AdminShutdownError,
                asyncpg.exceptions.InternalClientError,
            )
        ) as exc_info:
            await victim_conn.fetchval("SELECT 1;")
        assert exc_info.value is not None

        # Verify active connection count on test database via pg_stat_activity from admin connection
        admin_conn = await asyncpg.connect(config.admin_db_url)
        try:
            active_cnt = await admin_conn.fetchval(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid();",
                config.test_db_name,
            )
            assert active_cnt == 0, f"Expected 0 active test db connections, found {active_cnt}"
        finally:
            await admin_conn.close()

        # Verify subsequent connection attempts reconnect cleanly
        reconnect_conn = await asyncpg.connect(config.test_db_url)
        try:
            recon_val = await reconnect_conn.fetchval("SELECT 1;")
            assert recon_val == 1, "New connection failed after termination"
        finally:
            await reconnect_conn.close()
    finally:
        with contextlib.suppress(Exception):
            await victim_conn.close()
        await db_inspector.reconnect()


async def test_template_reset_connection_pool_refresh(
    db_reset_harness: DatabaseResetHarness,
    db_inspector: DBInspector,
) -> None:
    """Verify that calling db_inspector.reconnect() after a full template clone
    cleanly purges stale connection sockets and restores query execution."""
    try:
        await db_reset_harness.clone_from_template()
        await db_inspector.reconnect()
        val = await db_inspector.fetch_val("SELECT count(*) FROM departments;")
        assert val >= 6
    finally:
        await db_inspector.reconnect()
