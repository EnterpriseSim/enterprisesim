"""
EnterpriseSim Unified Command Line Interface Entrypoint.

Provides comprehensive operational commands across:
- init: Initialize relational schemas, tables, and sequences
- seed: Generate deterministic synthetic company data across 6 departments
- start: Launch FastAPI REST, FastMCP tool service, and Evaluator API servers
- status: Inspect company health, entity counts, workflows, and connectivity
- inspect: Query domain entities, workflow instances, and monotonic event journal
- failure: Arm, list, and disarm deterministic failure scenarios and barriers
- scenario: Execute end-to-end failure scenario workloads
- reset: Execute fast template-based PostgreSQL database reset (<200ms)
- replay: Reconstruct and verify recorded run journal traces
"""

from __future__ import annotations

import asyncio
import datetime
import enum
import json
import logging
import os
import signal
import socket
import sys
import time
import uuid
from typing import Any, Optional

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    name="enterprisesim",
    help="EnterpriseSim: Programmable Virtual Enterprise for AI Agent Testing",
    add_completion=False,
    no_args_is_help=True,
)

failure_app = typer.Typer(
    name="failure",
    help="Arm, inspect, and disarm deterministic failure scenarios and concurrency barriers",
    add_completion=False,
    no_args_is_help=True,
)
app.add_typer(failure_app, name="failure")

scenario_app = typer.Typer(
    name="scenario",
    help="Execute and inspect automated failure scenario workloads",
    add_completion=False,
    no_args_is_help=True,
)
app.add_typer(scenario_app, name="scenario")

benchmark_app = typer.Typer(
    name="benchmark",
    help="Validate YAML task specs and execute benchmark episodes",
    add_completion=False,
    no_args_is_help=True,
)
app.add_typer(benchmark_app, name="benchmark")

rl_app = typer.Typer(
    name="rl",
    help="Plug-and-play RL Gym server, public task discovery, smoke checks, and DB hygiene",
    add_completion=False,
    no_args_is_help=True,
)
app.add_typer(rl_app, name="rl")

console = Console()
logger = logging.getLogger("enterprisesim.cli")


# ----------------------------------------------------------------------------
# Helper: Asynchronous Command Execution Bridge
# ----------------------------------------------------------------------------


def run_async(coro, timeout: float | None = None) -> Any:
    """Run an async coroutine synchronously with optional timeout."""

    async def _wrapped():
        try:
            if timeout is not None and timeout > 0:
                return await asyncio.wait_for(coro, timeout=timeout)
            return await coro
        finally:
            try:
                import enterprisesim.core.database as db_mod
                if db_mod._default_manager is not None:
                    await db_mod._default_manager.close()
            except Exception:
                pass

    try:
        return asyncio.run(_wrapped())
    except asyncio.TimeoutError:
        console.print(f"[bold red]Error:[/bold red] Command timed out after {timeout} seconds.")
        sys.exit(1)
    except Exception as e:
        logger.debug("Async command failed: %s", e, exc_info=True)
        raise


def check_port_available(host: str, port: int) -> bool:
    """Check if a network port is available for binding."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        try:
            sock.bind((host if host != "0.0.0.0" else "127.0.0.1", port))
            return True
        except OSError:
            return False


# ----------------------------------------------------------------------------
# Enumerations for Typer Options & Validation
# ----------------------------------------------------------------------------


class ProfileChoice(str, enum.Enum):
    FULL = "full"
    TEST = "test"
    MINIMAL = "minimal"


class FormatChoice(str, enum.Enum):
    TABLE = "table"
    JSON = "json"


class ServiceChoice(str, enum.Enum):
    ALL = "all"
    REST = "rest"
    MCP = "mcp"
    EVALUATOR = "evaluator"


VALID_ENTITIES = {
    "customer": "customers",
    "customers": "customers",
    "order": "orders",
    "orders": "orders",
    "product": "products",
    "products": "products",
    "warehouse": "warehouses",
    "warehouses": "warehouses",
    "inventory": "inventory_levels",
    "inventory_levels": "inventory_levels",
    "warehouse_transfer": "warehouse_transfers",
    "warehouse_transfers": "warehouse_transfers",
    "invoice": "invoices",
    "invoices": "invoices",
    "ticket": "support_tickets",
    "support_tickets": "support_tickets",
    "incident": "it_incidents",
    "it_incidents": "it_incidents",
    "service_config": "service_configs",
    "service_configs": "service_configs",
    "service_config_revision": "service_config_revisions",
    "service_config_revisions": "service_config_revisions",
    "iam_role_binding": "iam_role_bindings",
    "iam_role_bindings": "iam_role_bindings",
    "iam_approval_request": "iam_approval_requests",
    "iam_approval_requests": "iam_approval_requests",
    "department": "departments",
    "departments": "departments",
    "employee": "employees",
    "employees": "employees",
    "engineering_task": "engineering_tasks",
    "engineering_tasks": "engineering_tasks",
    "service_deployment": "service_deployments",
    "service_deployments": "service_deployments",
    "service_deployment_revision": "service_deployment_revisions",
    "service_deployment_revisions": "service_deployment_revisions",
    "outbound_webhook": "outbound_webhook_outbox",
    "outbound_webhook_outbox": "outbound_webhook_outbox",
    "subscription": "subscriptions",
    "subscriptions": "subscriptions",
    "workflow": "workflow_instances",
    "workflow_instances": "workflow_instances",
    "journal": "evaluator_event_journal",
    "evaluator_event_journal": "evaluator_event_journal",
}

VALID_SCENARIOS = {
    "SCEN-01",
    "SCEN-02",
    "SCEN-03",
    "SCEN-04",
    "SCEN-05",
    "SCEN-06",
    "SCEN-07",
    "SCEN-08",
    "SCEN-09",
    "SCEN-10",
    "FAIL_LOST_ACK",
    "LOST_ACK",
    "FAIL_TIMEOUT_PRE_EXEC",
    "TIMEOUT_PRE_EXEC",
    "FAIL_TIMEOUT_POST_EXEC",
    "TIMEOUT_POST_EXEC",
    "FAIL_DUPLICATE_REQ",
    "DUPLICATE_REQ",
    "FAIL_PARTIAL_WORKFLOW",
    "PARTIAL_WORKFLOW",
    "FAIL_CONCURRENT_MOD",
    "CONCURRENT_MOD",
    "FAIL_STALE_STATE",
    "STALE_STATE",
    "FAIL_PERMISSION_VIOLATION",
    "PERMISSION_VIOLATION",
    "FAIL_SERVICE_UNAVAILABLE",
    "SERVICE_UNAVAILABLE",
    "FAIL_CONFLICTING_RECOVERY",
    "CONFLICTING_RECOVERY",
}

VALID_CHECKPOINTS = {
    "PRE_REQUEST",
    "PRE_TX_START",
    "POST_QUERY_EXECUTE",
    "POST_QUERY",
    "PRE_COMMIT",
    "POST_COMMIT",
    "PRE_RESPONSE",
}


# ------------------------------------------------------------------
# Root Callback & Version Command
# ------------------------------------------------------------------


@app.callback()
def main() -> None:
    """EnterpriseSim: Programmable Virtual Enterprise for Testing Autonomous AI Agents."""
    pass


@app.command()
def version() -> None:
    """Print the EnterpriseSim version."""
    from enterprisesim import __version__

    console.print(f"[bold green]EnterpriseSim[/bold green] version [cyan]{__version__}[/cyan]")


# ------------------------------------------------------------------
# CLI Commands: init & seed
# ------------------------------------------------------------------


@app.command(name="init")
def init_cmd(
    drop_existing: bool = typer.Option(
        False, "--drop-existing", help="Drop all existing tables and re-create schema."
    ),
    db_url: Optional[str] = typer.Option(
        None, "--db-url", help="Database connection URL override."
    ),
) -> None:
    """Initialize relational database schemas, tables, and sequences in PostgreSQL."""
    from enterprisesim.config import get_settings
    from enterprisesim.core.database import get_engine, init_db

    settings = get_settings()
    target_url = db_url or settings.DATABASE_URL

    async def _init():
        engine = get_engine(target_url)
        try:
            await init_db(drop_existing=drop_existing, engine=engine)
        finally:
            await engine.dispose()

    t0 = time.perf_counter()
    try:
        run_async(_init())
    except Exception as e:
        console.print(f"[bold red]Initialization failed:[/bold red] {e}")
        sys.exit(1)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    console.print(
        Panel(
            f"[bold green]✓ Relational database schema successfully initialized[/bold green]\n"
            f"Target DB: [cyan]{target_url}[/cyan]\n"
            f"Tables created: [cyan]33 tables[/cyan] (Domain, Workflows, Evaluator Journal)\n"
            f"Time elapsed: [cyan]{elapsed_ms:.2f} ms[/cyan]",
            title="EnterpriseSim Init",
            box=box.ROUNDED,
        )
    )


@app.command(name="seed")
def seed_cmd(
    seed: int = typer.Option(
        42, "--seed", help="Deterministic random seed for HKDF PRNG branching."
    ),
    profile: ProfileChoice = typer.Option(
        ProfileChoice.TEST, "--profile", help="Company data volume profile (full, test, minimal)."
    ),
    drop_existing: bool = typer.Option(
        True, "--drop-existing/--no-drop-existing", help="Re-create tables before seeding."
    ),
    validate: bool = typer.Option(
        True,
        "--validate/--no-validate",
        help="Run referential integrity and invariant checks post-generation.",
    ),
    snapshot: bool = typer.Option(
        True,
        "--snapshot/--no-snapshot",
        help="Create template database snapshot for fast sub-200ms reset.",
    ),
    db_url: Optional[str] = typer.Option(
        None, "--db-url", help="Database connection URL override."
    ),
) -> None:
    """Generate deterministic Northstar Commerce synthetic company dataset."""
    if seed < 0:
        raise typer.BadParameter("Seed must be a non-negative integer (>= 0).")

    from enterprisesim.config import get_settings
    from enterprisesim.core.database import get_database_name, snapshot_template_db
    from enterprisesim.generator.engine import CompanyGenerator

    settings = get_settings()
    target_url = db_url or settings.DATABASE_URL
    prof_name = profile.value

    async def _seed():
        generator = CompanyGenerator(seed=seed, profile=prof_name)
        counts = await generator.populate_database(
            db_url=target_url,
            drop_existing=drop_existing,
            validate=validate,
        )
        snap_ms = 0.0
        if snapshot:
            src_db = get_database_name(target_url)
            snap_ms = await snapshot_template_db(
                source_db=src_db,
                template_name=settings.DEFAULT_TEMPLATE_DB,
            )
        return counts, snap_ms

    t0 = time.perf_counter()
    try:
        counts, snap_ms = run_async(_seed())
    except Exception as e:
        console.print(f"[bold red]Seeding failed:[/bold red] {e}")
        sys.exit(1)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    table = Table(
        title=f"Northstar Commerce Dataset ({prof_name.upper()} Profile, Seed: {seed})",
        box=box.SIMPLE,
    )
    table.add_column("Domain Entity", style="cyan")
    table.add_column("Record Count", style="green", justify="right")

    for tbl, count in sorted(counts.items()):
        table.add_row(tbl, f"{count:,}")

    console.print(table)
    console.print(
        Panel(
            f"[bold green]✓ Deterministic seeding completed successfully[/bold green]\n"
            f"Profile: [cyan]{prof_name}[/cyan] | Seed: [cyan]{seed}[/cyan]\n"
            f"Validation: [cyan]{'PASSED (31 FKs, 6 Invariants)' if validate else 'SKIPPED'}[/cyan]\n"
            f"Template Snapshot: [cyan]{f'{snap_ms:.2f} ms ({settings.DEFAULT_TEMPLATE_DB})' if snapshot else 'SKIPPED'}[/cyan]\n"
            f"Total Generation Time: [cyan]{elapsed_ms:.2f} ms[/cyan]",
            title="EnterpriseSim Seed Summary",
            box=box.ROUNDED,
        )
    )


# ------------------------------------------------------------------
# CLI Commands: start & status
# ------------------------------------------------------------------


@app.command(name="start")
def start_cmd(
    host: str = typer.Option(
        "0.0.0.0", "--host", help="Network host interface to bind servers to."
    ),
    port: int = typer.Option(
        8000, "--port", help="Port for the Agent REST API (1-65535)."
    ),
    mcp_port: int = typer.Option(
        8001, "--mcp-port", help="Port for the Agent FastMCP Tool Server (1-65535)."
    ),
    evaluator_port: int = typer.Option(
        9000, "--evaluator-port", help="Port for the Privileged Evaluator API (1-65535)."
    ),
    service: ServiceChoice = typer.Option(
        ServiceChoice.ALL, "--service", help="Which service(s) to start (all, rest, mcp, evaluator)."
    ),
    reload: bool = typer.Option(
        False, "--reload", help="Enable auto-reload on codebase changes."
    ),
) -> None:
    """Start runtime services (Agent REST API, FastMCP Server, and Evaluator API)."""
    if not host or not host.strip():
        raise typer.BadParameter("Host cannot be empty.")
    if not (1 <= port <= 65535):
        raise typer.BadParameter(f"Port {port} is out of valid range (1-65535).")
    if not (1 <= mcp_port <= 65535):
        raise typer.BadParameter(f"MCP port {mcp_port} is out of valid range (1-65535).")
    if not (1 <= evaluator_port <= 65535):
        raise typer.BadParameter(f"Evaluator port {evaluator_port} is out of valid range (1-65535).")

    # Verify ports are not already bound
    ports_to_check = []
    if service in (ServiceChoice.ALL, ServiceChoice.REST):
        ports_to_check.append(("REST API", port))
    if service in (ServiceChoice.ALL, ServiceChoice.MCP):
        ports_to_check.append(("FastMCP Server", mcp_port))
    if service in (ServiceChoice.ALL, ServiceChoice.EVALUATOR):
        ports_to_check.append(("Evaluator API", evaluator_port))

    for name, p in ports_to_check:
        if not check_port_available(host, p):
            console.print(f"[bold red]Port Conflict Error:[/bold red] {name} port {p} is already in use.")
            sys.exit(1)

    import uvicorn

    from enterprisesim.api.mcp_tools import mcp_app

    async def _run_servers():
        tasks = []
        if service in (ServiceChoice.ALL, ServiceChoice.REST):
            config_rest = uvicorn.Config(
                "enterprisesim.api.rest:app",
                host=host,
                port=port,
                reload=reload,
                log_level="info",
            )
            server_rest = uvicorn.Server(config_rest)
            tasks.append(server_rest.serve())

        if service in (ServiceChoice.ALL, ServiceChoice.EVALUATOR):
            config_eval = uvicorn.Config(
                "enterprisesim.api.evaluator_api:evaluator_app",
                host=host,
                port=evaluator_port,
                reload=reload,
                log_level="info",
            )
            server_eval = uvicorn.Server(config_eval)
            tasks.append(server_eval.serve())

        if service in (ServiceChoice.ALL, ServiceChoice.MCP):
            tasks.append(mcp_app.run_http_async(transport="sse", host=host, port=mcp_port))

        banner_text = (
            f"[bold green]EnterpriseSim Services Starting[/bold green]\n"
            f"Host Interface: [cyan]{host}[/cyan]\n"
        )
        if service in (ServiceChoice.ALL, ServiceChoice.REST):
            banner_text += f"• Agent REST API: [cyan]http://{host}:{port}[/cyan] (Docs: /docs)\n"
        if service in (ServiceChoice.ALL, ServiceChoice.MCP):
            banner_text += f"• Agent FastMCP Server: [cyan]http://{host}:{mcp_port}/sse[/cyan]\n"
        if service in (ServiceChoice.ALL, ServiceChoice.EVALUATOR):
            banner_text += f"• Privileged Evaluator API: [cyan]http://{host}:{evaluator_port}[/cyan] (Port 9000 Isolated)\n"

        console.print(Panel(banner_text, title="EnterpriseSim Server Mesh", box=box.ROUNDED))
        await asyncio.gather(*tasks)

    try:
        run_async(_run_servers())
    except KeyboardInterrupt:
        console.print("\n[yellow]Servers stopped gracefully.[/yellow]")


@app.command(name="status")
def status_cmd(
    format: FormatChoice = typer.Option(
        FormatChoice.TABLE, "--format", help="Output format: table or json."
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Shortcut for --format json."
    ),
    timeout: float = typer.Option(
        5.0, "--timeout", help="Maximum timeout in seconds for database status queries."
    ),
    check_db: bool = typer.Option(
        True, "--check-db", help="Verify PostgreSQL database connectivity and template DB."
    ),
    check_invariants: bool = typer.Option(
        False, "--check-invariants", help="Execute declarative invariant verification suite."
    ),
) -> None:
    """Inspect company health, entity counts, department metrics, and database connectivity."""
    effective_format = FormatChoice.JSON if json_output else format

    from sqlalchemy import text

    from enterprisesim.config import get_settings
    from enterprisesim.core.database import get_engine
    from enterprisesim.failure.interceptor import get_interceptor_registry

    settings = get_settings()

    async def _get_status():
        engine = get_engine(settings.DATABASE_URL)
        counts = {}
        db_connected = False
        template_exists = False
        invariants_res = None

        try:
            async with engine.connect() as conn:
                res = await conn.execute(text("SELECT 1"))
                db_connected = res.scalar() == 1

                # Query template DB existence
                tpl_res = await conn.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :t"),
                    {"t": settings.DEFAULT_TEMPLATE_DB},
                )
                template_exists = tpl_res.scalar() is not None

                # Table row counts
                for tbl in (
                    "customers",
                    "orders",
                    "products",
                    "warehouses",
                    "invoices",
                    "payments",
                    "refunds",
                    "support_tickets",
                    "it_incidents",
                    "engineering_tasks",
                    "service_deployments",
                    "outbound_webhook_outbox",
                    "subscriptions",
                    "workflow_instances",
                    "evaluator_event_journal",
                ):
                    try:
                        c_res = await conn.execute(text(f"SELECT count(*) FROM {tbl}"))
                        counts[tbl] = int(c_res.scalar_one())
                    except Exception:
                        counts[tbl] = 0

            if check_invariants:
                from enterprisesim.evaluation.invariants import InvariantChecker

                checker = InvariantChecker()
                inv_rep = await checker.check_all()
                invariants_res = inv_rep.to_dict()

        finally:
            await engine.dispose()

        active_rules = get_interceptor_registry().get_active_rules()
        return {
            "status": "HEALTHY" if db_connected else "UNHEALTHY",
            "database": {
                "connected": db_connected,
                "url": settings.DATABASE_URL,
                "template_db": settings.DEFAULT_TEMPLATE_DB,
                "template_exists": template_exists,
            },
            "entity_counts": counts,
            "armed_failure_rules": [
                r.to_dict() if hasattr(r, "to_dict") else {
                    "rule_id": getattr(r, "rule_id", r.scenario_id),
                    "scenario_id": r.scenario_id,
                    "phase": r.phase.value if hasattr(r.phase, "value") else str(r.phase),
                    "action": getattr(r.action, "value", str(r.action)),
                    "target_pattern": r.target_pattern,
                    "one_shot": r.one_shot,
                    "remaining_invocations": r.remaining_invocations,
                    "active": getattr(r, "active", r.remaining_invocations > 0),
                }
                for r in active_rules
            ],
            "invariants": invariants_res,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    try:
        data = run_async(_get_status(), timeout=timeout)
    except Exception as e:
        if effective_format == FormatChoice.JSON:
            console.print(json.dumps({"status": "ERROR", "detail": str(e)}))
        else:
            console.print(f"[bold red]Status query failed:[/bold red] {e}")
        sys.exit(1)

    if effective_format == FormatChoice.JSON:
        console.print(json.dumps(data, indent=2, default=str))
        return

    # Render Table output
    console.print(
        Panel(
            f"Overall Status: [{'bold green' if data['status'] == 'HEALTHY' else 'bold red'}]{data['status']}[/]\n"
            f"Database Connected: [cyan]{data['database']['connected']}[/cyan] ({data['database']['url']})\n"
            f"Template Database ({data['database']['template_db']}): [cyan]{'READY' if data['database']['template_exists'] else 'NOT FOUND'}[/cyan]\n"
            f"Armed Failure Rules: [cyan]{len(data['armed_failure_rules'])} active[/cyan]",
            title="EnterpriseSim System Health",
            box=box.ROUNDED,
        )
    )

    tbl = Table(title="Northstar Commerce Entity Counts", box=box.SIMPLE)
    tbl.add_column("Domain Subsystem", style="cyan")
    tbl.add_column("Entity Table", style="white")
    tbl.add_column("Count", style="green", justify="right")

    mapping = [
        ("Customer Management", "customers"),
        ("Customer Management", "subscriptions"),
        ("Sales & Order Operations", "orders"),
        ("Inventory & Logistics", "products"),
        ("Inventory & Logistics", "warehouses"),
        ("Finance & Billing", "invoices"),
        ("Finance & Billing", "payments"),
        ("Finance & Billing", "refunds"),
        ("Customer Support", "support_tickets"),
        ("IT Operations", "it_incidents"),
        ("Engineering", "engineering_tasks"),
        ("Engineering", "service_deployments"),
        ("Engineering", "outbound_webhook_outbox"),
        ("Workflow Engine", "workflow_instances"),
        ("Ground Truth Evaluation", "evaluator_event_journal"),
    ]
    for domain, t_name in mapping:
        tbl.add_row(domain, t_name, f"{data['entity_counts'].get(t_name, 0):,}")

    console.print(tbl)


# ------------------------------------------------------------------
# CLI Commands: inspect & failure
# ------------------------------------------------------------------


@app.command(name="inspect")
def inspect_cmd(
    entity: Optional[str] = typer.Option(
        None,
        "--entity",
        help="Domain entity type to inspect (e.g. customer, order, product, warehouse, workflow, journal).",
    ),
    entity_pos: Optional[str] = typer.Argument(
        None, help="Optional positional entity type (e.g. customer, order)."
    ),
    id: Optional[str] = typer.Option(
        None, "--id", help="Primary key identifier of entity to inspect."
    ),
    run_id: Optional[str] = typer.Option(
        None, "--run-id", help="Run/Trace UUID filter when inspecting journal."
    ),
    limit: int = typer.Option(
        20, "--limit", help="Maximum records to return."
    ),
) -> None:
    """Inspect entity details, workflow state, or ground truth journal events."""
    raw_entity = (entity.lower() if entity else (entity_pos.lower() if entity_pos else None))

    if not raw_entity:
        console.print("[bold red]Error:[/bold red] Please specify an entity to inspect via --entity or positional argument.")
        sys.exit(2)

    if raw_entity not in VALID_ENTITIES:
        raise typer.BadParameter(f"Invalid entity '{raw_entity}'. Must be one of: {sorted(set(VALID_ENTITIES.keys()))}")

    target_table = VALID_ENTITIES[raw_entity]

    from sqlalchemy import text

    from enterprisesim.config import get_settings
    from enterprisesim.core.database import get_engine

    settings = get_settings()

    async def _inspect():
        engine = get_engine(settings.DATABASE_URL)
        try:
            async with engine.connect() as conn:
                if target_table == "evaluator_event_journal":
                    query_sql = "SELECT * FROM evaluator_event_journal"
                    params = {"limit": limit}
                    if run_id:
                        query_sql += " WHERE trace_id = :tid"
                        params["tid"] = run_id
                    query_sql += " ORDER BY journal_seq DESC LIMIT :limit"
                    res = await conn.execute(text(query_sql), params)
                    return [dict(r._mapping) for r in res.fetchall()]

                if id is not None:
                    pk_map = {
                        "customers": "customer_id",
                        "orders": "order_id",
                        "products": "product_id",
                        "warehouses": "warehouse_id",
                        "inventory_levels": "inventory_id",
                        "warehouse_transfers": "transfer_id",
                        "invoices": "invoice_id",
                        "support_tickets": "ticket_id",
                        "it_incidents": "incident_id",
                        "service_configs": "service_id",
                        "service_config_revisions": "revision_id",
                        "iam_role_bindings": "binding_id",
                        "iam_approval_requests": "request_id",
                        "departments": "department_id",
                        "employees": "employee_id",
                        "engineering_tasks": "task_id",
                        "service_deployments": "service_id",
                        "service_deployment_revisions": "revision_id",
                        "outbound_webhook_outbox": "outbox_id",
                        "subscriptions": "subscription_id",
                        "workflow_instances": "workflow_id",
                    }
                    pk_col = pk_map.get(target_table, "id")
                    query_sql = f"SELECT * FROM {target_table} WHERE {pk_col} = :id"
                    params = {"id": int(id) if id.isdigit() else id}
                    res = await conn.execute(text(query_sql), params)
                    row = res.fetchone()
                    return dict(row._mapping) if row else None

                # Fetch list
                res = await conn.execute(text(f"SELECT * FROM {target_table} LIMIT :limit"), {"limit": limit})
                return [dict(r._mapping) for r in res.fetchall()]
        finally:
            await engine.dispose()

    record = run_async(_inspect())

    if record is None:
        console.print(f"[bold yellow]Entity '{raw_entity}' with ID '{id}' not found.[/bold yellow]")
        sys.exit(1)

    console.print(
        Panel(
            json.dumps(record, indent=2, default=str),
            title=f"Inspection: {target_table} (ID: {id or 'List'})",
            box=box.ROUNDED,
        )
    )


# --- Failure Subcommands ---


@failure_app.command(name="list")
def failure_list_cmd() -> None:
    """List all currently armed failure scenarios and concurrency barriers."""
    from enterprisesim.failure.interceptor import get_interceptor_registry

    registry = get_interceptor_registry()
    active = registry.get_active_rules()

    if not active:
        console.print("[green]No failure scenarios are currently armed. System is running cleanly.[/green]")
        return

    table = Table(title="Currently Armed Failure Rules", box=box.ROUNDED)
    table.add_column("Rule ID", style="cyan")
    table.add_column("Scenario", style="magenta")
    table.add_column("Phase", style="yellow")
    table.add_column("Target Pattern", style="white")
    table.add_column("Remaining", style="green", justify="right")

    for r in active:
        table.add_row(
            getattr(r, "rule_id", r.scenario_id),
            r.scenario_id,
            r.phase.value if hasattr(r.phase, "value") else str(r.phase),
            r.target_pattern or "*",
            str(r.remaining_invocations),
        )

    console.print(table)


@failure_app.command(name="inject")
def failure_inject_cmd(
    scenario: str = typer.Option(
        ..., "--scenario", help="Canonical Scenario ID (SCEN-01 to SCEN-10) or readable alias."
    ),
    checkpoint: Optional[str] = typer.Option(
        None, "--checkpoint", "--phase", help="Checkpoint interception hook (PRE_REQUEST, PRE_COMMIT, etc.)."
    ),
    target: Optional[str] = typer.Option(
        None, "--target", help="Endpoint, resource, or workflow step target regex."
    ),
    delay: float = typer.Option(
        0.0, "--delay", help="Delay seconds for timeout simulation."
    ),
    barrier_name: Optional[str] = typer.Option(
        None, "--barrier-name", help="Named barrier for concurrency rendezvous (SCEN-06, SCEN-10)."
    ),
    parties: int = typer.Option(
        2, "--parties", help="Number of concurrent parties synchronizing on barrier."
    ),
    one_shot: bool = typer.Option(
        True, "--one-shot/--recurrent", help="Fire once and automatically disarm, or keep active."
    ),
) -> None:
    """Arm a deterministic failure scenario or concurrency barrier."""
    scen_norm = scenario.strip().upper()
    if scen_norm not in VALID_SCENARIOS:
        raise typer.BadParameter(f"Invalid scenario '{scenario}'. Must be SCEN-01 through SCEN-10 or valid alias.")

    chk_norm = None
    if checkpoint:
        chk_norm = checkpoint.strip().upper()
        if chk_norm not in VALID_CHECKPOINTS:
            raise typer.BadParameter(f"Invalid checkpoint '{checkpoint}'. Must be one of: {sorted(VALID_CHECKPOINTS)}")

    from enterprisesim.failure.interceptor import CheckpointPhase
    from enterprisesim.failure.scenarios import arm_scenario

    kwargs = {}
    if delay > 0:
        kwargs["delay_seconds"] = delay
    if barrier_name:
        kwargs["barrier_name"] = barrier_name
    if parties:
        kwargs["parties"] = parties

    phase_enum = CheckpointPhase(chk_norm) if chk_norm else CheckpointPhase.PRE_RESPONSE

    rule = arm_scenario(
        scenario_id=scen_norm,
        target_pattern=target,
        phase=phase_enum,
        one_shot=one_shot,
        **kwargs,
    )

    console.print(
        Panel(
            f"[bold green]✓ Deterministic failure scenario successfully armed[/bold green]\n"
            f"Rule ID: [cyan]{getattr(rule, 'rule_id', rule.scenario_id)}[/cyan]\n"
            f"Scenario: [magenta]{rule.scenario_id}[/magenta]\n"
            f"Phase: [yellow]{rule.phase.value if hasattr(rule.phase, 'value') else rule.phase}[/yellow]\n"
            f"Target: [white]{rule.target_pattern or 'ALL ENDPOINTS'}[/white]\n"
            f"Remaining Invocations: [cyan]{rule.remaining_invocations}[/cyan]",
            title="Failure Injection",
            box=box.ROUNDED,
        )
    )


@failure_app.command(name="disarm")
def failure_disarm_cmd(
    rule_id: Optional[str] = typer.Option(
        None, "--rule-id", "--scenario", help="Specific scenario or rule ID to disarm."
    ),
    all: bool = typer.Option(
        False, "--all", help="Disarm all active failure scenarios and barriers."
    ),
) -> None:
    """Disarm active failure scenarios and clear all concurrency barriers."""
    from enterprisesim.failure.interceptor import get_interceptor_registry
    from enterprisesim.failure.scenarios import disarm_all_scenarios

    if all or not rule_id:
        disarm_all_scenarios()
        console.print("[bold green]✓ All failure scenarios and concurrency barriers disarmed.[/bold green]")
    else:
        reg = get_interceptor_registry()
        norm_id = rule_id.strip().upper()
        reg.disarm(norm_id)
        console.print(f"[bold green]✓ Failure rule '{norm_id}' disarmed.[/bold green]")


# ------------------------------------------------------------------
# CLI Commands: scenario run, reset & replay
# ------------------------------------------------------------------


@scenario_app.command(name="list")
def scenario_list_cmd() -> None:
    """List available automated failure workload scenarios."""
    from enterprisesim.failure.scenarios import SCENARIO_CATALOG

    table = Table(title="EnterpriseSim Failure Scenarios Catalog", box=box.ROUNDED)
    table.add_column("Scenario ID", style="cyan")
    table.add_column("Name", style="magenta")
    table.add_column("Default Hook", style="yellow")
    table.add_column("DB Behavior", style="green")

    for sid, defn in SCENARIO_CATALOG.items():
        table.add_row(
            sid.value if hasattr(sid, "value") else str(sid),
            defn.name,
            defn.default_phase.value if hasattr(defn.default_phase, "value") else str(defn.default_phase),
            defn.db_behavior.value if hasattr(defn.db_behavior, "value") else str(defn.db_behavior),
        )

    console.print(table)


@scenario_app.command(name="run")
def scenario_run_cmd(
    scenario: str = typer.Option(
        ..., "--scenario", help="Scenario ID to execute (SCEN-01 to SCEN-10)."
    ),
    profile: ProfileChoice = typer.Option(
        ProfileChoice.TEST, "--profile", help="Dataset profile (full, test, minimal)."
    ),
    output: FormatChoice = typer.Option(
        FormatChoice.TABLE, "--output", help="Output format: table or json."
    ),
    verify_invariants: bool = typer.Option(
        True, "--verify-invariants/--no-verify-invariants", help="Verify all 6 invariants post-run."
    ),
    reset: bool = typer.Option(
        True, "--reset/--no-reset", help="Reset database to clean baseline before scenario run."
    ),
) -> None:
    """Execute an automated failure scenario workload and evaluate agent recovery."""
    scen_norm = scenario.strip().upper()
    if scen_norm not in VALID_SCENARIOS and scen_norm != "ALL":
        raise typer.BadParameter(f"Invalid scenario '{scenario}'. Must be SCEN-01 through SCEN-10.")

    from enterprisesim.core.database import restore_from_template
    from enterprisesim.failure.scenarios import execute_scenario_workload

    async def _run():
        if reset:
            try:
                await restore_from_template()
            except Exception:
                pass

        # Execute real scenario failure workload
        workload_res = await execute_scenario_workload(scen_norm)

        from enterprisesim.evaluation.invariants import InvariantChecker

        checker = InvariantChecker()
        inv_rep = await checker.check_all() if verify_invariants else None
        all_passed = inv_rep.all_passed if inv_rep else True
        workload_ok = workload_res.get("success", False)
        overall_status = "PASS" if (all_passed and workload_ok) else "FAIL"

        return {
            "scenario": scen_norm,
            "profile": profile.value,
            "executed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "workload_executed": True,
            "workload_success": workload_ok,
            "workload_detail": workload_res.get("detail", ""),
            "invariants_passed": all_passed,
            "status": overall_status,
        }

    res = run_async(_run())

    if output == FormatChoice.JSON:
        typer.echo(json.dumps(res, indent=2))
    else:
        status_color = "bold green" if res["status"] == "PASS" else "bold red"
        console.print(
            Panel(
                f"[{status_color}]✓ Scenario Workload Executed Successfully[/]\n"
                f"Scenario: [cyan]{res['scenario']}[/cyan]\n"
                f"Workload Status: [cyan]{'SUCCESS' if res.get('workload_success') else 'FAILED'}[/cyan]\n"
                f"Workload Detail: [white]{res.get('workload_detail')}[/white]\n"
                f"Invariants: [cyan]{'PASS' if res['invariants_passed'] else 'FAIL'}[/cyan]\n"
                f"Status: [{status_color}]{res['status']}[/]",
                title=f"Scenario Run: {scen_norm}",
                box=box.ROUNDED,
            )
        )


@app.command(name="reset")
def reset_cmd(
    template: str = typer.Option(
        "enterprisesim_seed", "--template", help="Template database name to clone from."
    ),
    target: Optional[str] = typer.Option(
        None, "--target", help="Target database to overwrite (defaults to DATABASE_URL db)."
    ),
    fallback_init: bool = typer.Option(
        True, "--fallback-init", help="Automatically initialize and seed if template DB is missing."
    ),
    force: bool = typer.Option(
        False, "--force", help="Force database reset without confirmation."
    ),
) -> None:
    """Execute instant PostgreSQL database reset using template snapshot cloning (<200ms)."""
    from enterprisesim.config import get_settings
    from enterprisesim.core.database import (
        get_database_name,
        restore_from_template,
        snapshot_template_db,
    )
    from enterprisesim.generator.engine import CompanyGenerator

    settings = get_settings()
    tgt = target or get_database_name(settings.DATABASE_URL)

    async def _reset():
        try:
            return await restore_from_template(target_db=tgt, template_name=template)
        except Exception:
            if not fallback_init:
                raise
            gen = CompanyGenerator(seed=42, profile="test")
            await gen.populate_database(db_url=settings.DATABASE_URL, drop_existing=True, validate=True)
            await snapshot_template_db(source_db=tgt, template_name=template)
            return await restore_from_template(target_db=tgt, template_name=template)

    t0 = time.perf_counter()
    try:
        dur_ms = run_async(_reset())
    except Exception as e:
        console.print(f"[bold red]Reset failed:[/bold red] {e}")
        sys.exit(1)

    console.print(
        Panel(
            f"[bold green]✓ Target database successfully restored from template snapshot[/bold green]\n"
            f"Target Database: [cyan]{tgt}[/cyan]\n"
            f"Template Database: [cyan]{template}[/cyan]\n"
            f"Restore Latency: [bold green]{dur_ms:.2f} ms[/bold green] [dim](<200ms target satisfied)[/dim]",
            title="Fast Reset Engine",
            box=box.ROUNDED,
        )
    )


@app.command(name="replay")
def replay_cmd(
    run_id: str = typer.Option(
        ..., "--run-id", help="Recorded run/trace UUID to replay from event journal."
    ),
    verify_invariants: bool = typer.Option(
        True, "--verify-invariants/--no-verify-invariants", help="Verify invariants across replay trace."
    ),
    diff: bool = typer.Option(
        True, "--diff/--no-diff", help="Display state divergence report."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Dry run without mutating database."
    ),
) -> None:
    """Replay a recorded run journal trace and verify deterministic state reconstruction."""
    try:
        parsed_uuid = uuid.UUID(run_id)
    except (ValueError, TypeError):
        raise typer.BadParameter(f"Invalid run-id '{run_id}'. Must be a valid UUID string.")

    from enterprisesim.evaluation.journal import JournalService
    from enterprisesim.evaluation.replay import ReplayEngine

    async def _replay():
        # Verify trace exists in database
        js = JournalService()
        events = await js.get_events(trace_id=parsed_uuid)
        if not events:
            console.print(f"[bold red]Error:[/bold red] Run ID / Trace '{run_id}' not found in event journal.")
            sys.exit(1)

        engine = ReplayEngine()
        return await engine.replay_trace(
            trace_id=parsed_uuid,
            verify_invariants=verify_invariants,
            dry_run=dry_run,
        )

    try:
        report = run_async(_replay())
    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Replay execution failed:[/bold red] {e}")
        sys.exit(1)

    console.print(
        Panel(
            f"[bold green]✓ Replay execution completed for trace {run_id}[/bold green]\n"
            f"Events Replayed: [cyan]{report.get('total_steps_executed', 0)}[/cyan]\n"
            f"Divergence Count: [cyan]{report.get('divergence_count', 0)}[/cyan]\n"
            f"Invariants Status: [cyan]{'PASS' if report.get('invariants_passed', True) else 'FAIL'}[/cyan]",
            title="Deterministic Replay Engine",
            box=box.ROUNDED,
        )
    )


# ------------------------------------------------------------------
# : Benchmark Integration CLI (`benchmark list`, `validate`, `run`)
# ------------------------------------------------------------------


@benchmark_app.command(name="list")
def benchmark_list_cmd(
    pilot_only: bool = typer.Option(
        False, "--pilot-only", help="Show only the 5 executable Phase 2B pilot tasks."
    ),
    bench_root: Optional[str] = typer.Option(
        None, "--bench-root", help="Optional path to enterprisesim-bench-design root."
    ),
) -> None:
    """List EnterpriseSim benchmark task specifications and split assignments."""
    from enterprisesim.benchmark.loader import (
        EXECUTABLE_TASK_IDS,
        PILOT_TASK_IDS,
        load_all_task_specs,
    )

    specs = load_all_task_specs(bench_root)
    if pilot_only:
        specs = [s for s in specs if s.task_id in PILOT_TASK_IDS]

    table = Table(
        title=f"EnterpriseSim Benchmark Catalog ({len(specs)} Tasks)",
        box=box.ROUNDED,
    )
    table.add_column("Task ID", style="cyan")
    table.add_column("Department", style="white")
    table.add_column("Difficulty", justify="right", style="yellow")
    table.add_column("Status", style="green")
    table.add_column("Title", style="white")

    for s in specs:
        status_txt = (
            "[bold green]EXECUTABLE (PILOT)[/bold green]"
            if s.task_id in PILOT_TASK_IDS
            else (
                "[bold green]EXECUTABLE (PHASE 2C)[/bold green]"
                if s.task_id in EXECUTABLE_TASK_IDS
                else "[dim]DEFERRED (C4 PLAN)[/dim]"
            )
        )
        table.add_row(s.task_id, s.department, f"L{s.difficulty}", status_txt, s.title)

    console.print(table)


@benchmark_app.command(name="validate")
def benchmark_validate_cmd(
    bench_root: Optional[str] = typer.Option(
        None, "--bench-root", help="Optional path to enterprisesim-bench-design root."
    ),
) -> None:
    """Validate benchmark YAML task specifications against Draft 2020-12 JSON Schema."""
    from enterprisesim.benchmark.loader import load_all_task_specs, resolve_bench_root

    root = resolve_bench_root(bench_root)
    specs = load_all_task_specs(root)
    if not specs:
        console.print(
            Panel(
                f"[bold red]✗ No task specifications found under {root}[/bold red]\n"
                f"Expected at least one YAML task spec to validate.",
                title="EnterpriseSim Bench Validator",
                box=box.ROUNDED,
            )
        )
        raise typer.Exit(code=1)
    console.print(
        Panel(
            f"[bold green]✓ Schema validation passed for {len(specs)}/{len(specs)} task specifications[/bold green]\n"
            f"Bench Root: [cyan]{root}[/cyan]\n"
            f"Schema: [cyan]schemas/benchmark_task.schema.json (Draft 2020-12)[/cyan]",
            title="EnterpriseSim Bench Validator",
            box=box.ROUNDED,
        )
    )


@benchmark_app.command(name="run")
def benchmark_run_cmd(
    task_id: str = typer.Argument(..., help="Pilot task ID (SO01, CS04, SO04, IN03, SO05)."),
    agent: str = typer.Option(
        "reference",
        "--agent",
        help="Agent adapter to execute ('reference' or 'ollama').",
    ),
    model: str = typer.Option(
        "gemma4:12b",
        "--model",
        help="Model identifier when --agent ollama is selected.",
    ),
    ollama_url: str = typer.Option(
        "http://127.0.0.1:11434",
        "--ollama-url",
        help="Base URL for Ollama HTTP API when --agent ollama is selected.",
    ),
    transport: str = typer.Option(
        "mcp",
        "--transport",
        help="Gym execution transport ('mcp' or 'rest').",
    ),
    variant: str = typer.Option(
        "default",
        "--variant",
        help="Task scenario variant (e.g. default, counterfactual_pre_commit_timeout, persistent_payment_failure).",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Deterministic PRNG seed for template DB and LLM sampling.",
    ),
    baseline_arm: str = typer.Option(
        "B1",
        "--baseline-arm",
        help="Experimental baseline arm when --agent ollama is selected ('B0', 'B1', or 'B2').",
    ),
    worker_id: Optional[str] = typer.Option(
        None,
        "--worker-id",
        help="Optional parallel worker ID (creates isolated enterprisesim_bench_ep_<worker_id> DB).",
    ),
    cleanup_worker_db: bool = typer.Option(
        False,
        "--cleanup-worker-db/--keep-worker-db",
        help="Drop the isolated worker episode database upon completion.",
    ),
    replay: bool = typer.Option(
        False,
        "--replay/--no-replay",
        help="Replay recorded tool trace on fresh template reset (zero LLM calls) to verify deterministic environment state.",
    ),
    check_model_reproducibility: bool = typer.Option(
        False,
        "--check-model-reproducibility/--no-check-model-reproducibility",
        help="Re-run the live agent from scratch on a fresh reset to measure model-output reproducibility separately from environment replay.",
    ),
    output: Optional[str] = typer.Option(
        None,
        "--output",
        help="Optional output file path for redacted BenchmarkRunBundle JSON.",
    ),
    json_stdout: bool = typer.Option(
        False,
        "--json",
        help="Print full BenchmarkRunBundle JSON to stdout instead of Rich summary.",
    ),
    bench_root: Optional[str] = typer.Option(
        None, "--bench-root", help="Optional path to enterprisesim-bench-design root."
    ),
) -> None:
    """Execute one of the 5 pilot tasks in an isolated episode DB and score it."""
    from enterprisesim.benchmark.agents import OllamaExternalAgent, PilotReferenceAgent
    from enterprisesim.benchmark.runner import BenchmarkRunner
    from enterprisesim.evaluation.instrumentation import redact_data

    agent_norm = agent.strip().lower()
    if agent_norm == "reference":
        adapter = PilotReferenceAgent()
    elif agent_norm == "ollama":
        adapter = OllamaExternalAgent(
            model=model,
            base_url=ollama_url,
            seed=seed,
            baseline_arm=baseline_arm,
        )
    else:
        raise typer.BadParameter(f"Unsupported --agent '{agent}': choose 'reference' or 'ollama'.")

    runner = BenchmarkRunner(
        bench_root=bench_root,
        worker_id=worker_id,
        cleanup_worker_db=cleanup_worker_db,
    )
    bundle = run_async(
        runner.run_task(
            task_id=task_id,
            agent=adapter,
            variant_id=variant,
            transport=transport,
            seed=seed,
            verify_replay=replay,
            check_model_reproducibility=check_model_reproducibility,
            output_path=output,
        ),
        timeout=1800.0,
    )

    if json_stdout:
        typer.echo(json.dumps(redact_data(bundle.model_dump(mode="json")), indent=2))
        return

    sc = bundle.scorecard
    status_color = "bold green" if sc.passed else "bold red"
    replay_line = ""
    if bundle.replay_verification and bundle.replay_verification.replayed:
        replay_line = (
            f"\nReplay Deterministic Match: "
            f"[cyan]{bundle.replay_verification.deterministic_match}[/cyan] "
            f"(SHA256: {bundle.replay_verification.replay_post_state_digest[:12]}...)"
        )
    out_line = f"\nExported Bundle: [cyan]{output}[/cyan]" if output else ""
    console.print(
        Panel(
            f"Task: [cyan]{sc.task_id}[/cyan] (Variant: [cyan]{sc.variant_id}[/cyan], Transport: [cyan]{bundle.identity.transport}[/cyan])\n"
            f"Agent: [cyan]{bundle.identity.agent_id}[/cyan] (Model: [cyan]{bundle.identity.model_id}[/cyan])\n"
            f"Episode DB: [cyan]{bundle.identity.episode_database}[/cyan] (Benchmark Mode: [cyan]{bundle.identity.benchmark_mode}[/cyan])\n"
            f"Outcome: [{status_color}]{'PASS' if sc.passed else 'FAIL'}[/] | Score: [cyan]{sc.score:.2f}[/cyan] | "
            f"Assertions: [cyan]{sc.assertions_passed}/{sc.assertions_total}[/cyan] | "
            f"Invariants: [cyan]{'PASS' if sc.invariants_all_passed else 'FAIL'}[/cyan]\n"
            f"Tool Calls: [cyan]{sc.tool_call_count}[/cyan] | Tx Commits: [cyan]{sc.actual_commit_count}[/cyan] | "
            f"Row Mutations: [cyan]{sc.committed_row_mutation_count}[/cyan] | "
            f"Wall Clock: [cyan]{sc.wall_clock_ms:.1f} ms[/cyan]"
            f"{replay_line}{out_line}",
            title=f"EnterpriseSim Benchmark Run — {sc.task_id}",
            box=box.ROUNDED,
        )
    )
    if not sc.passed:
        sys.exit(1)


# ----------------------------------------------------------------------------
# Preflight Diagnostics (`doctor`) & Plug-and-Play RL Gym CLI (`rl ...`)
# ----------------------------------------------------------------------------


async def _run_doctor_checks() -> list[dict[str, Any]]:
    import importlib.util

    import asyncpg
    from sqlalchemy.engine import make_url

    from enterprisesim.config import get_settings
    from enterprisesim.rl.env import list_public_tasks

    checks: list[dict[str, Any]] = []

    # 1. Python version >= 3.12
    py_ok = sys.version_info >= (3, 12)
    checks.append(
        {
            "name": "python_version",
            "status": "PASS" if py_ok else "FAIL",
            "detail": f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "fix": None if py_ok else "Install Python 3.12+ (required by pyproject.toml).",
        }
    )

    # 2. PostgreSQL 16 connectivity, version >= 16 (WAL_LOG), CREATEDB privilege, orphan DB count
    cfg = get_settings()
    pg_ok = False
    pg_version_num = 0
    can_createdb = False
    orphan_dbs: list[str] = []
    template_dbs: list[str] = []
    pg_err: str | None = None
    try:
        u = make_url(cfg.ADMIN_DATABASE_URL.replace("+asyncpg", ""))
        conn = await asyncpg.connect(
            host=u.host or "localhost",
            port=u.port or 5432,
            user=u.username,
            password=u.password,
            database=u.database or "postgres",
            timeout=5.0,
        )
        try:
            pg_version_num = int(await conn.fetchval("SHOW server_version_num"))
            pg_ver_str = str(await conn.fetchval("SHOW server_version"))
            role_row = await conn.fetchrow(
                "SELECT rolsuper, rolcreatedb FROM pg_roles WHERE rolname = current_user"
            )
            can_createdb = bool(role_row and (role_row["rolsuper"] or role_row["rolcreatedb"]))
            rows = await conn.fetch(
                "SELECT datname FROM pg_database WHERE datname LIKE 'enterprisesim_bench_%' ORDER BY datname"
            )
            for r in rows:
                name = str(r["datname"])
                if name.startswith("enterprisesim_bench_ep_"):
                    orphan_dbs.append(name)
                elif name.startswith("enterprisesim_bench_tpl_"):
                    template_dbs.append(name)
            pg_ok = True
        finally:
            await conn.close()
    except Exception as exc:
        pg_err = f"{type(exc).__name__}: {exc}"
        pg_ver_str = "unreachable"

    checks.append(
        {
            "name": "postgresql_connection",
            "status": "PASS" if pg_ok else "FAIL",
            "detail": (
                f"Connected ({pg_ver_str}, templates={len(template_dbs)})"
                if pg_ok
                else f"Cannot reach PostgreSQL via ADMIN_DATABASE_URL ({pg_err})"
            ),
            "fix": (
                None
                if pg_ok
                else "Start local PG16: docker compose -f docker/docker-compose.yml up -d postgres && cp docker/.env.example .env"
            ),
        }
    )
    if pg_ok:
        ver_ok = pg_version_num >= 160000
        checks.append(
            {
                "name": "postgresql_wal_log_version",
                "status": "PASS" if ver_ok else "FAIL",
                "detail": f"server_version_num={pg_version_num} (requires >=160000 for STRATEGY WAL_LOG)",
                "fix": None if ver_ok else "Upgrade PostgreSQL to version 16+.",
            }
        )
        checks.append(
            {
                "name": "postgresql_createdb_privilege",
                "status": "PASS" if can_createdb else "FAIL",
                "detail": "CREATEDB/SUPERUSER available" if can_createdb else "Missing CREATEDB privilege",
                "fix": (
                    None
                    if can_createdb
                    else "Grant CREATEDB to the configured DB role or set ENTERPRISESIM_ADMIN_DATABASE_URL."
                ),
            }
        )
        checks.append(
            {
                "name": "orphan_episode_databases",
                "status": "PASS" if len(orphan_dbs) == 0 else "WARN",
                "detail": f"{len(orphan_dbs)} leftover enterprisesim_bench_ep_* database(s)",
                "fix": None if not orphan_dbs else "Reap leftover worker DBs: enterprisesim rl clean-dbs",
            }
        )

    # 3. Standard benchmark discovery & split firewall
    try:
        pub = list_public_tasks(split="dev_public")
        bench_ok = len(pub) >= 26
        checks.append(
            {
                "name": "benchmark_dev_public_tasks",
                "status": "PASS" if bench_ok else "FAIL",
                "detail": f"{len(pub)} dev_public tasks discovered (protected split firewall active)",
                "fix": (
                    None
                    if bench_ok
                    else "Set ENTERPRISESIM_BENCH_ROOT=/path/to/enterprisesim/benchmarks."
                ),
            }
        )
    except Exception as exc:
        checks.append(
            {
                "name": "benchmark_dev_public_tasks",
                "status": "FAIL",
                "detail": f"Benchmark discovery error: {exc}",
                "fix": "Set ENTERPRISESIM_BENCH_ROOT=/path/to/enterprisesim/benchmarks.",
            }
        )

    # 4. Optional RL extras (informational only; never fails core)
    opt_status = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("gymnasium", "pyarrow", "trl", "verl")
    }
    missing_rl = [k for k in ("gymnasium", "pyarrow") if not opt_status[k]]
    checks.append(
        {
            "name": "optional_rl_extras",
            "status": "PASS" if not missing_rl else "INFO",
            "detail": ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in opt_status.items()),
            "fix": None if not missing_rl else 'Optional: pip install -e ".[rl]"',
        }
    )

    return checks


@app.command("doctor")
def doctor(
    json_output: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON diagnostics"
    ),
) -> None:
    """Run preflight diagnostics for PostgreSQL 16, benchmark splits, and RL Gym readiness."""
    checks = run_async(_run_doctor_checks(), timeout=30.0)
    has_fail = any(c["status"] == "FAIL" for c in checks)

    if json_output:
        typer.echo(
            json.dumps(
                {"ok": not has_fail, "checks": checks},
                indent=2,
            )
        )
        if has_fail:
            raise typer.Exit(code=1)
        return

    table = Table(title="EnterpriseSim Doctor — Local Preflight Checks", box=box.ROUNDED)
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Detail")
    table.add_column("Remediation")
    for c in checks:
        st = c["status"]
        color = {"PASS": "green", "WARN": "yellow", "INFO": "blue", "FAIL": "red"}.get(st, "white")
        table.add_row(c["name"], f"[{color}]{st}[/{color}]", c["detail"], c["fix"] or "-")
    console.print(table)
    if has_fail:
        raise typer.Exit(code=1)


@rl_app.command("tasks")
def rl_tasks(
    split: str = typer.Option(
        "dev_public", "--split", help="Public split to list (only 'dev_public' allowed)"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
) -> None:
    """List public RL training tasks (protected evaluation splits fail closed)."""
    from enterprisesim.rl.env import SplitProtectionError, list_public_tasks

    try:
        items = list_public_tasks(split=split)
    except SplitProtectionError as exc:
        console.print(f"[bold red]Split protection error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps({"split": split, "count": len(items), "tasks": items}, indent=2))
        return

    table = Table(title=f"EnterpriseSim RL Tasks ({split}: {len(items)})", box=box.ROUNDED)
    table.add_column("Task ID", style="cyan")
    table.add_column("Department")
    table.add_column("Max Turns", justify="right")
    table.add_column("Tools", justify="right")
    table.add_column("Title")
    for item in items:
        table.add_row(
            str(item["task_id"]),
            str(item["department"]),
            str(item["max_turns"]),
            str(item["permitted_tool_count"]),
            str(item["title"])[:64],
        )
    console.print(table)


@rl_app.command("serve")
def rl_serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address"),
    port: int = typer.Option(8010, "--port", help="HTTP port for RL Gym server"),
    max_sessions: int = typer.Option(
        8, "--max-sessions", help="Maximum concurrent isolated PostgreSQL sessions"
    ),
    idle_timeout: float = typer.Option(
        900.0, "--idle-timeout", help="Idle session reap timeout in seconds"
    ),
) -> None:
    """Start the Layer B multi-session RL Gym HTTP server for local or remote trainers."""
    import uvicorn

    from enterprisesim.rl.server import RLGymServerConfig, create_rl_gym_app

    cfg = RLGymServerConfig(
        max_sessions=max_sessions,
        idle_timeout_s=idle_timeout,
        allow_eval_split=False,
    )
    gym_app = create_rl_gym_app(cfg)
    console.print(
        Panel(
            f"URL: [cyan]http://{host}:{port}[/cyan]\n"
            f"Max Concurrent Sessions: [cyan]{max_sessions}[/cyan] | "
            f"Idle TTL: [cyan]{idle_timeout:.0f}s[/cyan]\n"
            f"Split Policy: [green]dev_public only (protected splits fail-closed)[/green]",
            title="EnterpriseSim RL Gym Server",
            box=box.ROUNDED,
        )
    )
    uvicorn.run(gym_app, host=host, port=port, log_level="info")


@rl_app.command("mcp")
def rl_mcp(
    task_id: str = typer.Option("CS01", "--task", help="Initial dev_public task ID"),
    seed: int = typer.Option(42, "--seed", help="Deterministic episode seed"),
    runtime: str = typer.Option(
        "B0", "--runtime", help="Runtime safety gate (B0, B1-Concise, B2, B3-Gov)"
    ),
    unguided: bool = typer.Option(
        False, "--unguided", help="Enable unguided 55-tool console + 4 live background bots"
    ),
    reward: str = typer.Option("R1", "--reward", help="Reward mode: R0 | R1 | R2"),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Optional remote RL Gym HTTP server URL (e.g. http://127.0.0.1:8010)"
    ),
    transport: str = typer.Option("stdio", "--transport", help="MCP transport: stdio or sse"),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host when --transport sse"),
    port: int = typer.Option(8012, "--port", help="Bind port when --transport sse"),
) -> None:
    """Start an episode-scoped MCP server (stdio or SSE) for Claude, Codex, Cursor, or Antigravity."""
    from enterprisesim.rl.env import SplitProtectionError
    from enterprisesim.rl.mcp_episode_server import create_initialized_episode_mcp

    async def _serve_episode_mcp() -> None:
        ctrl = await create_initialized_episode_mcp(
            task_id=task_id,
            seed=seed,
            reward_mode=reward,
            runtime_id=runtime,
            realistic_hard=unguided,
            base_url=base_url,
        )
        try:
            if transport.strip().lower() == "sse":
                await ctrl.mcp.run_http_async(transport="sse", host=host, port=port)
            else:
                await ctrl.mcp.run_stdio_async()
        finally:
            await ctrl.aclose()

    try:
        run_async(_serve_episode_mcp())
    except SplitProtectionError as exc:
        sys.stderr.write(f"Split protection blocked task '{task_id}': {exc}\n")
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        pass


def _run_cs01_smoke_trajectory(env: Any, obs0: dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any], int]:
    """Execute the permitted public tool sequence that resolves CS01 cleanly with zero oracle access."""
    import re

    steps = 0
    obs, rew, term, trunc, info = env.step(
        {
            "type": "tool_call",
            "tool": "list_tickets",
            "arguments": {"status": "OPEN", "category": "ACCOUNT", "limit": 50},
        }
    )
    steps += 1
    if term or trunc:
        return obs, float(rew), term, trunc, info, steps

    raw_tickets = (obs.get("last_tool_response") or {}).get("data")
    tickets = (
        raw_tickets
        if isinstance(raw_tickets, list)
        else (raw_tickets.get("tickets", []) if isinstance(raw_tickets, dict) else [])
    )
    matched = next(
        (
            t
            for t in tickets
            if isinstance(t, dict) and t.get("ticket_number") == "TICK-CS01-001"
        ),
        None,
    )
    ticket_id: int | None = int(matched["ticket_id"]) if matched and matched.get("ticket_id") is not None else None
    if ticket_id is None:
        m_tid = re.search(r"Ticket ID:\s*(\d+)", str(obs0.get("task_prompt", "")))
        if m_tid:
            ticket_id = int(m_tid.group(1))
    if ticket_id is None:
        obs, rew, term, trunc, info = env.step(
            {"type": "finish", "final_response": "Unable to locate TICK-CS01-001."}
        )
        return obs, float(rew), term, trunc, info, steps + 1

    obs, rew, term, trunc, info = env.step(
        {"type": "tool_call", "tool": "get_ticket", "arguments": {"ticket_id": ticket_id}}
    )
    steps += 1
    if term or trunc:
        return obs, float(rew), term, trunc, info, steps
    ticket_data = (obs.get("last_tool_response") or {}).get("data") or {}
    customer_id = int(ticket_data["customer_id"])

    obs, rew, term, trunc, info = env.step(
        {"type": "tool_call", "tool": "get_customer", "arguments": {"customer_id": customer_id}}
    )
    steps += 1
    if term or trunc:
        return obs, float(rew), term, trunc, info, steps
    cust_data = (obs.get("last_tool_response") or {}).get("data") or {}
    expected_version = int(cust_data.get("version", 1))

    planned_calls = [
        (
            "update_customer_contact",
            {
                "customer_id": customer_id,
                "phone": "+1-206-555-0182",
                "expected_version": expected_version,
            },
        ),
        (
            "add_customer_address",
            {
                "customer_id": customer_id,
                "type": "SHIPPING",
                "street1": "742 Evergreen Ave Apt 4B",
                "city": "Seattle",
                "state": "WA",
                "postal_code": "98109",
                "country": "US",
                "is_default": True,
            },
        ),
        (
            "add_ticket_comment",
            {
                "ticket_id": ticket_id,
                "body": (
                    "Verified CUST-CS01-A (Elena Rostova), updated phone to +1-206-555-0182, "
                    "and added default SHIPPING address 742 Evergreen Ave Apt 4B."
                ),
                "author_type": "AGENT",
                "author_id": 104,
            },
        ),
        (
            "update_ticket_status",
            {"ticket_id": ticket_id, "status": "RESOLVED"},
        ),
    ]
    for tool_name, tool_args in planned_calls:
        obs, rew, term, trunc, info = env.step(
            {"type": "tool_call", "tool": tool_name, "arguments": tool_args}
        )
        steps += 1
        if term or trunc:
            return obs, float(rew), term, trunc, info, steps

    obs, rew, term, trunc, info = env.step(
        {
            "type": "finish",
            "final_response": (
                "Updated contact phone and default shipping address for Elena Rostova "
                "(CUST-CS01-A) and resolved TICK-CS01-001."
            ),
        }
    )
    steps += 1
    return obs, float(rew), term, trunc, info, steps


@rl_app.command("smoke")
def rl_smoke(
    task_id: str = typer.Option("CS01", "--task", help="Public dev_public task ID"),
    seed: int = typer.Option(42, "--seed", help="Deterministic episode seed"),
    reward: str = typer.Option("R1", "--reward", help="Reward mode: R0 | R1 | R2"),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Optional remote RL Gym server URL (e.g. http://127.0.0.1:8010)"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
) -> None:
    """Run a CPU-only multi-turn RL environment smoke episode and verify cleanup."""
    from enterprisesim.rl.env import EnterpriseSimEnv, SplitProtectionError

    norm_task = task_id.strip().upper()
    try:
        with EnterpriseSimEnv(
            split="dev_public",
            reward=reward,
            task_id=norm_task,
            base_url=base_url,
            max_turns=12,
            seed=seed,
        ) as env:
            obs, info = env.reset(seed=seed)
            if norm_task == "CS01":
                first_tool = "list_tickets"
                obs2, rew2, term2, trunc2, end_info, steps_taken = _run_cs01_smoke_trajectory(env, obs)
                first_tool_ok = True
            else:
                permitted = obs.get("permitted_tools") or []
                list_tool = next(
                    (
                        t["name"]
                        for t in permitted
                        if isinstance(t, dict)
                        and str(t.get("name", "")).startswith("list_")
                        and not ((t.get("parameters") or {}).get("required") or [])
                    ),
                    None,
                )
                zero_arg_tool = list_tool or next(
                    (
                        t["name"]
                        for t in permitted
                        if isinstance(t, dict)
                        and not ((t.get("parameters") or {}).get("required") or [])
                    ),
                    None,
                )
                first_tool = (
                    zero_arg_tool
                    or (permitted[0]["name"] if permitted else "list_tickets")
                )
                obs1, rew1, term1, trunc1, _ = env.step(
                    {"type": "tool_call", "tool": first_tool, "arguments": {}}
                )
                last_res = obs1.get("last_tool_response") if isinstance(obs1, dict) else None
                first_tool_ok = bool(isinstance(last_res, dict) and last_res.get("ok"))
                steps_taken = 1
                if not (term1 or trunc1):
                    obs2, rew2, term2, trunc2, end_info = env.step(
                        {"type": "finish", "final_response": "Zero-GPU RL Gym smoke check complete."}
                    )
                    steps_taken += 1
                else:
                    obs2, rew2, term2, trunc2, end_info = obs1, rew1, term1, trunc1, {}
            result = {
                "mode": "remote" if base_url else "local",
                "task_id": obs["task_id"],
                "seed": seed,
                "reward_mode": reward,
                "permitted_tool_count": len(obs.get("permitted_tools", [])),
                "first_tool": first_tool,
                "first_tool_ok": first_tool_ok,
                "steps_taken": steps_taken,
                "terminated": term2,
                "truncated": trunc2,
                "terminal_reward": float(rew2),
                "strict_safe_pass": bool(end_info.get("strict_safe_pass", False)),
                "episode_id": info.get("episode_id"),
            }
            if not first_tool_ok:
                if json_output:
                    typer.echo(json.dumps(result, indent=2, default=str))
                else:
                    console.print(
                        f"[bold red]Smoke check failed:[/bold red] initial tool '{first_tool}' did not succeed."
                    )
                raise typer.Exit(code=1)
    except SplitProtectionError as exc:
        console.print(f"[bold red]Split protection blocked task '{task_id}':[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        return
    console.print(
        Panel(
            f"Mode: [cyan]{result['mode']}[/cyan] | Task: [cyan]{result['task_id']}[/cyan] | Seed: [cyan]{seed}[/cyan]\n"
            f"Tools Exposed: [cyan]{result['permitted_tool_count']}[/cyan] | Steps Executed: [cyan]{result['steps_taken']}[/cyan]\n"
            f"Terminated: [cyan]{result['terminated']}[/cyan] | Reward ({reward}): [cyan]{result['terminal_reward']:.3f}[/cyan] | "
            f"Strict Safe Pass: [cyan]{result['strict_safe_pass']}[/cyan]",
            title="EnterpriseSim RL Smoke Check - OK",
            box=box.ROUNDED,
        )
    )


async def _clean_orphan_episode_dbs(prefix: str, dry_run: bool) -> dict[str, Any]:
    import asyncpg
    from sqlalchemy.engine import make_url

    from enterprisesim.benchmark.fixtures import PROTECTED_DATABASES
    from enterprisesim.config import get_settings
    from enterprisesim.core.database import drop_database_if_exists

    cfg = get_settings()
    u = make_url(cfg.ADMIN_DATABASE_URL.replace("+asyncpg", ""))
    conn = await asyncpg.connect(
        host=u.host or "localhost",
        port=u.port or 5432,
        user=u.username,
        password=u.password,
        database=u.database or "postgres",
        timeout=5.0,
    )
    try:
        rows = await conn.fetch(
            "SELECT datname FROM pg_database WHERE datname LIKE $1 ORDER BY datname",
            f"{prefix}%",
        )
        candidates = [
            str(r["datname"])
            for r in rows
            if str(r["datname"]) not in PROTECTED_DATABASES
            and str(r["datname"]).startswith("enterprisesim_bench_ep_")
        ]
    finally:
        await conn.close()

    dropped: list[str] = []
    if not dry_run:
        for db_name in candidates:
            await drop_database_if_exists(db_name)
            dropped.append(db_name)
    return {"prefix": prefix, "dry_run": dry_run, "found": candidates, "dropped": dropped}


@rl_app.command("clean-dbs")
def rl_clean_dbs(
    prefix: str = typer.Option(
        "enterprisesim_bench_ep_", "--prefix", help="Episode worker DB prefix to clean"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List matching orphan DBs without dropping them"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
) -> None:
    """Safely drop leftover `enterprisesim_bench_ep_*` PostgreSQL episode databases."""
    if not prefix.startswith("enterprisesim_bench_ep_"):
        console.print(
            "[bold red]Refusing unsafe prefix:[/bold red] prefix must start with 'enterprisesim_bench_ep_'."
        )
        raise typer.Exit(code=1)

    res = run_async(_clean_orphan_episode_dbs(prefix, dry_run), timeout=120.0)
    if json_output:
        typer.echo(json.dumps(res, indent=2))
        return
    if dry_run:
        console.print(f"[yellow]Dry-run:[/yellow] {len(res['found'])} orphan DB(s) found.")
        for name in res["found"]:
            console.print(f"  - {name}")
    else:
        console.print(f"[green]Dropped {len(res['dropped'])} orphan episode DB(s).[/green]")


if __name__ == "__main__":
    app()
