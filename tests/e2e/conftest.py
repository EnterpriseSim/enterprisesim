"""
Root Pytest Conftest for EnterpriseSim E2E Test Suite.

Provides modular fixtures for opaque-box testing across REST, MCP, CLI, and direct
PostgreSQL database inspection, with function-scoped event loop isolation, automated
invariant assertions, and rich diagnostic dumps on test failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncGenerator, Generator

import asyncpg
import pytest
import pytest_asyncio

from .helpers import (
    CLIRunner,
    DatabaseResetHarness,
    DBInspector,
    E2EConfig,
    E2ERestClient,
    EvaluatorClient,
    FailureScenarioHarness,
    FastMCPClientHelper,
    config,
)


@pytest.fixture(scope="session")
def e2e_config() -> E2EConfig:
    """Session-level E2E configuration."""
    return config


@pytest.fixture
def trace_id() -> str:
    """Generate a unique correlation trace ID for each test case."""
    return str(uuid.uuid4())


@pytest_asyncio.fixture
async def db_inspector() -> AsyncGenerator[DBInspector, None]:
    """Async database inspector connecting directly to enterprisesim_test via asyncpg."""
    inspector = DBInspector()
    await inspector.connect()
    yield inspector
    await inspector.close()


@pytest_asyncio.fixture
async def rest_client(trace_id: str) -> AsyncGenerator[E2ERestClient, None]:
    """Async REST client targeting Port 8000 with standard agent identity."""
    client = E2ERestClient(
        base_url=config.rest_base_url,
        trace_id=trace_id,
        actor_id=config.default_actor_id,
        actor_role=config.default_actor_role,
        timeout=config.default_http_timeout,
    )
    yield client
    await client.aclose()


@pytest_asyncio.fixture
async def evaluator_client(trace_id: str) -> AsyncGenerator[EvaluatorClient, None]:
    """Async REST client targeting Port 9000 with privileged evaluator identity."""
    client = EvaluatorClient(
        base_url=config.evaluator_base_url,
        api_key=config.evaluator_api_key,
        trace_id=trace_id,
        timeout=config.default_http_timeout,
    )
    yield client
    await client.aclose()


@pytest_asyncio.fixture
async def mcp_client() -> AsyncGenerator[FastMCPClientHelper, None]:
    """FastMCP client helper defaulting to high-speed in-process mode."""
    helper = FastMCPClientHelper(mode="in_process")
    await helper.__aenter__()
    yield helper
    await helper.aclose()


@pytest.fixture
def cli_runner() -> CLIRunner:
    """Subprocess runner for testing enterprisesim CLI commands."""
    return CLIRunner(default_timeout=config.default_cli_timeout)


@pytest.fixture
def failure_harness(db_inspector: DBInspector) -> FailureScenarioHarness:
    """Failure scenario injection harness linked to evaluator API and db_inspector."""
    return FailureScenarioHarness(
        evaluator_base_url=config.evaluator_base_url,
        api_key=config.evaluator_api_key,
        db_inspector=db_inspector,
    )


@pytest.fixture
def db_reset_harness() -> DatabaseResetHarness:
    """Database reset and template cloning harness."""
    return DatabaseResetHarness()


@pytest_asyncio.fixture
async def assert_invariants_on_teardown(
    db_inspector: DBInspector,
) -> AsyncGenerator[None, None]:
    """Opt-in fixture that automatically asserts all 7 business invariants pass at test teardown."""
    yield
    try:
        await db_inspector.assert_all_invariants_pass()
    except (asyncpg.PostgresError, OSError):
        await db_inspector.reconnect()
        await db_inspector.assert_all_invariants_pass()


@pytest_asyncio.fixture(autouse=True)
async def auto_assert_invariants(
    request: pytest.FixtureRequest,
    db_inspector: DBInspector,
) -> AsyncGenerator[None, None]:
    """If --assert-invariants is enabled on the CLI, automatically assert all 7 invariants pass at test teardown."""
    yield
    if request.config.getoption("--assert-invariants", default=False):
        try:
            await db_inspector.assert_all_invariants_pass()
        except (asyncpg.PostgresError, OSError):
            await db_inspector.reconnect()
            await db_inspector.assert_all_invariants_pass()


@pytest.fixture(scope="module", autouse=True)
def module_db_reset() -> Generator[None, None, None]:
    """Ensure a clean database state before each test module."""
    try:
        asyncio.run(DatabaseResetHarness.clone_from_template())
    except Exception:
        # If template database does not exist yet (e.g. before initial seed), fallback to table truncation
        with contextlib.suppress(Exception):
            asyncio.run(DatabaseResetHarness.truncate_transactional_data())
    yield


@pytest_asyncio.fixture(autouse=False)
async def db_fast_reset(request: pytest.FixtureRequest) -> AsyncGenerator[None, None]:
    """Per-test isolation fixture: fast truncate by default, full template clone if marked."""
    yield
    try:
        if "template_reset" in request.keywords:
            await DatabaseResetHarness.clone_from_template()
        else:
            await DatabaseResetHarness.truncate_transactional_data()
    except Exception:
        pass


# Pytest Hooks for Enhanced Observability
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> None:
    """Dump recorded HTTP exchanges upon test failure for immediate diagnostics."""
    if call.when == "call" and call.excinfo is not None:
        client = item.funcargs.get("rest_client")
        if client and isinstance(client, E2ERestClient) and client.recorded_exchanges:
            print("\n" + "=" * 60)
            print(f"FAILED TEST OBSERVABILITY DUMP (REST): {item.nodeid}")
            print("=" * 60)
            print(client.dump_history())
            print("=" * 60 + "\n")

        eval_client = item.funcargs.get("evaluator_client")
        if (
            eval_client
            and isinstance(eval_client, E2ERestClient)
            and eval_client.recorded_exchanges
        ):
            print("\n" + "=" * 60)
            print(f"FAILED TEST OBSERVABILITY DUMP (EVALUATOR): {item.nodeid}")
            print("=" * 60)
            print(eval_client.dump_history())
            print("=" * 60 + "\n")
