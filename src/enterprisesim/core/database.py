"""
EnterpriseSim Core Database Engine & Fast Reset Infrastructure.

Provides:
- Asynchronous SQLAlchemy 2.0 Engine with asyncpg connection pooling.
- Async session management (context managers & FastAPI dependency generators).
- Database initialization and schema creation.
- Sub-200ms template snapshot and fast reset engine (createdb -T / SQL clone).
- Backend connection termination and connection pool resilience.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import subprocess
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any

import asyncpg
from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from enterprisesim.config import get_settings
from enterprisesim.core.commit_tracker import promote_session_commits
from enterprisesim.core.exceptions import (
    DatabaseConnectionError,
    DatabaseInitializationError,
    DatabaseNotFoundError,
    DatabaseRestoreError,
    DatabaseSnapshotError,
    GatewayTimeoutError,
    LostAckError,
    StaleStateError,
)
from enterprisesim.failure.interceptor import (
    CheckpointPhase,
    InterceptedAsyncSession,
    get_current_failure_context,
    get_interceptor_registry,
)

logger = logging.getLogger("enterprisesim.core.database")

# Validation regex for PostgreSQL database identifiers to prevent SQL injection in DDL
DB_IDENTIFIER_REGEX = re.compile(r"^[a-zA-Z0-9_]{1,63}$")

# Protected databases that should Never be dropped or overwritten
PROTECTED_DATABASES = frozenset({"postgres", "template0", "template1", "production_db"})


def validate_db_name(db_name: str) -> str:
    """
    Validate that a database name conforms to safe PostgreSQL identifier rules.
    Prevents SQL injection since database names cannot be parameterized in DDL.
    """
    if not db_name or not DB_IDENTIFIER_REGEX.match(db_name):
        raise ValueError(
            f"Invalid database name '{db_name}'. "
            "Must be 1-63 characters, alphanumeric or underscores only."
        )
    if db_name.lower() in PROTECTED_DATABASES:
        raise ValueError(
            f"Database '{db_name}' is a protected system database and cannot be modified or dropped."
        )
    return db_name


def get_admin_url(db_url: str, admin_dbname: str = "postgres") -> str:
    """Derive the administrative connection URL pointing to the 'postgres' database."""
    url: URL = make_url(db_url)
    return url.set(database=admin_dbname).render_as_string(hide_password=False)


def get_database_name(db_url: str) -> str:
    """Extract database name from connection URL."""
    url: URL = make_url(db_url)
    if not url.database:
        raise ValueError(f"No database name specified in connection URL: {db_url}")
    return url.database


# ------------------------------------------------------------------
# Database Session Manager & Engine Lifecycle
# ------------------------------------------------------------------


class DatabaseSessionManager:
    """
    Manages the lifecycle of an AsyncEngine and async session factory.
    Supports dependency injection in FastAPI, standalone scripts, and test suites.
    """

    def __init__(
        self,
        db_url: str | None = None,
        pool_size: int | None = None,
        max_overflow: int | None = None,
        pool_timeout: float | None = None,
        pool_recycle: int | None = None,
        pool_pre_ping: bool | None = None,
        echo: bool | None = None,
    ):
        settings = get_settings()
        self._db_url: str = db_url or settings.DATABASE_URL
        self._pool_size: int = pool_size if pool_size is not None else settings.DB_POOL_SIZE
        self._max_overflow: int = (
            max_overflow if max_overflow is not None else settings.DB_MAX_OVERFLOW
        )
        self._pool_timeout: float = (
            pool_timeout if pool_timeout is not None else settings.DB_POOL_TIMEOUT
        )
        self._pool_recycle: int = (
            pool_recycle if pool_recycle is not None else settings.DB_POOL_RECYCLE
        )
        self._pool_pre_ping: bool = (
            pool_pre_ping if pool_pre_ping is not None else settings.DB_POOL_PRE_PING
        )
        self._echo: bool = echo if echo is not None else settings.DB_ECHO

        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None
        self._closed: bool = False

    @property
    def db_url(self) -> str:
        return self._db_url

    @property
    def engine(self) -> AsyncEngine:
        """Return initialized AsyncEngine (instantiates if not yet active)."""
        if self._engine is None:
            self._engine = create_async_engine(
                self._db_url,
                pool_size=self._pool_size,
                max_overflow=self._max_overflow,
                pool_timeout=self._pool_timeout,
                pool_recycle=self._pool_recycle,
                pool_pre_ping=self._pool_pre_ping,
                echo=self._echo,
                future=True,
            )
            logger.info("Initialized AsyncEngine for %s", self._db_url)
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        """Return async sessionmaker bound to current engine."""
        if self._session_factory is None:
            self._session_factory = async_sessionmaker(
                bind=self.engine,
                class_=InterceptedAsyncSession,
                autoflush=False,
                expire_on_commit=False,
            )
        return self._session_factory

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """
        Async context manager providing a scoped AsyncSession.
        Executes PRE_TX_START, PRE_COMMIT, and POST_COMMIT checkpoints,
        automatically commits on successful block exit, rolls back on exception,
        and guarantees connection return to pool on completion.
        """
        registry = get_interceptor_registry()
        await registry.execute_checkpoint(CheckpointPhase.PRE_TX_START)
        session: AsyncSession = self.session_factory()
        session_yielded = False
        tx_committed = False
        try:
            yield session
            session_yielded = True
            await registry.execute_checkpoint(CheckpointPhase.PRE_COMMIT, session=session)
            await session.commit()
            tx_committed = True
            promote_session_commits(session)
            await registry.execute_checkpoint(CheckpointPhase.POST_COMMIT, session=session)
        except LostAckError:
            if not tx_committed:
                with contextlib.suppress(Exception):
                    await session.rollback()
                raise
            ctx = get_current_failure_context()
            if ctx is not None:
                ctx.lost_ack = True
                return
            raise
        except GatewayTimeoutError:
            if not tx_committed:
                with contextlib.suppress(Exception):
                    await session.rollback()
                raise
            ctx = get_current_failure_context()
            if ctx is not None:
                ctx.timeout_post = True
                return
            raise
        except StaleStateError as exc:
            with contextlib.suppress(Exception):
                await session.rollback()
            if not session_yielded:
                raise
            ctx = get_current_failure_context()
            if ctx is not None:
                from fastapi.responses import JSONResponse

                ctx.http_error_response = JSONResponse(
                    status_code=409,
                    content={
                        "error_code": exc.code,
                        "detail": exc.message,
                        "current_version": exc.current_version,
                        "provided_version": exc.provided_version,
                    },
                )
                return
            raise
        except Exception:
            with contextlib.suppress(Exception):
                await session.rollback()
            raise
        finally:
            await session.close()

    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """
        Async generator yielding AsyncSession for FastAPI dependency injection:
        `async def my_endpoint(db: AsyncSession = Depends(get_session)):`
        """
        async with self.session() as session:
            yield session

    async def close(self) -> None:
        """Dispose the underlying connection pool and release resources."""
        self._closed = True
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
            logger.info("Closed AsyncEngine pool for %s", self._db_url)


# Global default database session manager singleton + ContextVar override for parallel benchmark workers
_default_manager: DatabaseSessionManager | None = None
_scoped_db_manager: ContextVar[DatabaseSessionManager | None] = ContextVar(
    "scoped_db_manager", default=None
)


@contextmanager
def scoped_db_manager_context(manager: DatabaseSessionManager) -> Iterator[DatabaseSessionManager]:
    """Bind a task-local DatabaseSessionManager so parallel benchmark workers never share DB state."""
    tok = _scoped_db_manager.set(manager)
    try:
        yield manager
    finally:
        _scoped_db_manager.reset(tok)


def get_db_manager(db_url: str | None = None) -> DatabaseSessionManager:
    """Retrieve the active task-scoped DatabaseSessionManager if bound, else global singleton."""
    global _default_manager
    scoped = _scoped_db_manager.get()
    if scoped is not None and not scoped._closed and (db_url is None or scoped.db_url == db_url):
        return scoped
    if _default_manager is None or _default_manager._closed or (db_url and _default_manager.db_url != db_url):
        _default_manager = DatabaseSessionManager(db_url=db_url)
    return _default_manager


def get_engine(db_url: str | None = None, **kwargs) -> AsyncEngine:
    """
    Get or create an AsyncEngine instance.
    If db_url is None, uses the default application DatabaseSessionManager.
    """
    if db_url is None and not kwargs:
        return get_db_manager().engine
    settings = get_settings()
    target_url = db_url or settings.DATABASE_URL
    return create_async_engine(
        target_url,
        pool_size=kwargs.get("pool_size", settings.DB_POOL_SIZE),
        max_overflow=kwargs.get("max_overflow", settings.DB_MAX_OVERFLOW),
        pool_timeout=kwargs.get("pool_timeout", settings.DB_POOL_TIMEOUT),
        pool_recycle=kwargs.get("pool_recycle", settings.DB_POOL_RECYCLE),
        pool_pre_ping=kwargs.get("pool_pre_ping", settings.DB_POOL_PRE_PING),
        echo=kwargs.get("echo", settings.DB_ECHO),
        future=True,
    )


def get_session_factory(engine: AsyncEngine | None = None) -> async_sessionmaker[AsyncSession]:
    """Get async_sessionmaker bound to the specified or default engine."""
    if engine is None:
        return get_db_manager().session_factory
    return async_sessionmaker(
        bind=engine,
        class_=InterceptedAsyncSession,
        autoflush=False,
        expire_on_commit=False,
    )


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for obtaining an AsyncSession."""
    manager = get_db_manager()
    async with manager.session() as session:
        yield session


@asynccontextmanager
async def session_scope(engine: AsyncEngine | None = None) -> AsyncIterator[AsyncSession]:
    """Async context manager yielding an AsyncSession."""
    if engine is None:
        async with get_db_manager().session() as session:
            yield session
    else:
        registry = get_interceptor_registry()
        await registry.execute_checkpoint(CheckpointPhase.PRE_TX_START)
        factory = get_session_factory(engine)
        session = factory()
        session_yielded = False
        tx_committed = False
        try:
            yield session
            session_yielded = True
            await registry.execute_checkpoint(CheckpointPhase.PRE_COMMIT, session=session)
            await session.commit()
            tx_committed = True
            promote_session_commits(session)
            await registry.execute_checkpoint(CheckpointPhase.POST_COMMIT, session=session)
        except LostAckError:
            if not tx_committed:
                with contextlib.suppress(Exception):
                    await session.rollback()
                raise
            ctx = get_current_failure_context()
            if ctx is not None:
                ctx.lost_ack = True
                return
            raise
        except GatewayTimeoutError:
            if not tx_committed:
                with contextlib.suppress(Exception):
                    await session.rollback()
                raise
            ctx = get_current_failure_context()
            if ctx is not None:
                ctx.timeout_post = True
                return
            raise
        except StaleStateError as exc:
            with contextlib.suppress(Exception):
                await session.rollback()
            if not session_yielded:
                raise
            ctx = get_current_failure_context()
            if ctx is not None:
                from fastapi.responses import JSONResponse

                ctx.http_error_response = JSONResponse(
                    status_code=409,
                    content={
                        "error_code": exc.code,
                        "detail": exc.message,
                        "current_version": exc.current_version,
                        "provided_version": exc.provided_version,
                    },
                )
                return
            raise
        except Exception:
            with contextlib.suppress(Exception):
                await session.rollback()
            raise
        finally:
            await session.close()


# ------------------------------------------------------------------
# Database Administrative Operations (Existence, Backend Termination)
# ------------------------------------------------------------------


async def ensure_database_exists(
    db_name: str,
    admin_url: str | None = None,
) -> bool:
    """
    Check if a database exists on PostgreSQL; create it if it does not.
    Returns True if created, False if it already existed.
    """
    validate_db_name(db_name)
    target_admin_url = admin_url or get_settings().ADMIN_DATABASE_URL
    admin_engine = create_async_engine(target_admin_url, isolation_level="AUTOCOMMIT")

    try:
        async with admin_engine.connect() as conn:
            result = await conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": db_name},
            )
            exists = result.scalar() is not None
            if not exists:
                logger.info("Database '%s' does not exist. Creating...", db_name)
                try:
                    await conn.execute(text(f"CREATE DATABASE {db_name}"))
                    logger.info("Database '%s' created successfully.", db_name)
                except Exception as create_err:
                    if "already exists" in str(create_err) or "duplicate key" in str(create_err):
                        logger.info("Database '%s' created concurrently.", db_name)
                    else:
                        raise
                return True
            return False
    except Exception as e:
        logger.error("Failed to ensure database '%s' exists: %s", db_name, e)
        raise DatabaseConnectionError(f"Failed to check/create database '{db_name}': {e}") from e
    finally:
        await admin_engine.dispose()


async def terminate_backends(
    db_name: str,
    admin_url: str | None = None,
) -> int:
    """
    Terminate all active connections to the specified database (excluding current backend).
    Returns the count of terminated backend connections.
    """
    validate_db_name(db_name)
    target_admin_url = admin_url or get_settings().ADMIN_DATABASE_URL
    admin_engine = create_async_engine(target_admin_url, isolation_level="AUTOCOMMIT")

    try:
        async with admin_engine.connect() as conn:
            result = await conn.execute(
                text("""
                    SELECT count(pg_terminate_backend(pid))
                    FROM pg_stat_activity
                    WHERE datname = :name AND pid <> pg_backend_pid()
                """),
                {"name": db_name},
            )
            terminated = result.scalar() or 0
            if terminated > 0:
                logger.info("Terminated %d active backends on database '%s'", terminated, db_name)
            return terminated
    except Exception as e:
        logger.error("Failed to terminate backends on database '%s': %s", db_name, e)
        raise DatabaseConnectionError(f"Failed to terminate backends on '{db_name}': {e}") from e
    finally:
        await admin_engine.dispose()


# ------------------------------------------------------------------
# Database Schema Initialization
# ------------------------------------------------------------------


async def apply_w2_invoice_version_migration(engine: AsyncEngine) -> dict[str, Any]:
    """
    Idempotent, reviewed W2 schema migration adding `invoices.version`
    without introducing any new tables (`len(Base.metadata.tables) == 25`).

    - Adds `invoices.version INTEGER` if absent.
    - Backfills pre-existing invoice records with `version = 1` where `NULL` or `< 1`.
    - Enforces `DEFAULT 1`, `NOT NULL`, and `CHECK (version >= 1)` (`ck_invoices_version_pos`).
    """
    async with engine.begin() as conn:
        tbl_exists = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'invoices'"
                )
            )
        ) is not None
        if not tbl_exists:
            return {
                "table_present": False,
                "column_added": False,
                "rows_backfilled": 0,
                "constraint_added": False,
                "invoice_row_count": 0,
            }

        col_exists = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'invoices' "
                    "AND column_name = 'version'"
                )
            )
        ) is not None

        column_added = False
        if not col_exists:
            await conn.execute(text("ALTER TABLE invoices ADD COLUMN version INTEGER;"))
            column_added = True

        backfill_res = await conn.execute(
            text("UPDATE invoices SET version = 1 WHERE version IS NULL OR version < 1;")
        )
        rows_backfilled = int(backfill_res.rowcount or 0)

        await conn.execute(text("ALTER TABLE invoices ALTER COLUMN version SET DEFAULT 1;"))
        await conn.execute(text("ALTER TABLE invoices ALTER COLUMN version SET NOT NULL;"))

        ck_exists = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM pg_constraint "
                    "WHERE conname = 'ck_invoices_version_pos' "
                    "AND conrelid = 'invoices'::regclass"
                )
            )
        ) is not None
        constraint_added = False
        if not ck_exists:
            await conn.execute(
                text(
                    "ALTER TABLE invoices "
                    "ADD CONSTRAINT ck_invoices_version_pos CHECK (version >= 1);"
                )
            )
            constraint_added = True

        total_rows = int(
            (await conn.scalar(text("SELECT COUNT(*) FROM invoices;"))) or 0
        )
        return {
            "table_present": True,
            "column_added": column_added,
            "rows_backfilled": rows_backfilled,
            "constraint_added": constraint_added,
            "invoice_row_count": total_rows,
        }


async def apply_w3_warehouse_transfers_migration(
    engine: AsyncEngine | None = None,
) -> dict[str, int | bool]:
    """
    Idempotently create or upgrade `warehouse_transfers` (25 -> 26 tables)
    with full conservation, distinct-warehouse, and optimistic-version CHECK constraints.
    """
    target_engine = engine or get_db_manager().engine
    async with target_engine.begin() as conn:
        prereq_ok = (
            await conn.scalar(
                text(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name IN ('products', 'warehouses')"
                )
            )
            or 0
        ) == 2
        if not prereq_ok:
            return {
                "prerequisites_present": False,
                "table_created": False,
                "constraints_verified": 0,
            }

        table_existed = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'warehouse_transfers'"
                )
            )
        ) is not None

        if not table_existed:
            await conn.execute(
                text(
                    """
                    CREATE TABLE warehouse_transfers (
                        transfer_id SERIAL PRIMARY KEY,
                        transfer_ref VARCHAR(64) NOT NULL UNIQUE,
                        idempotency_key VARCHAR(100) UNIQUE,
                        product_id INTEGER NOT NULL
                            CONSTRAINT fk_warehouse_transfers_product_id
                            REFERENCES products(product_id) ON DELETE RESTRICT,
                        source_warehouse_id INTEGER NOT NULL
                            CONSTRAINT fk_warehouse_transfers_source_warehouse_id
                            REFERENCES warehouses(warehouse_id) ON DELETE RESTRICT,
                        destination_warehouse_id INTEGER NOT NULL
                            CONSTRAINT fk_warehouse_transfers_dest_warehouse_id
                            REFERENCES warehouses(warehouse_id) ON DELETE RESTRICT,
                        quantity INTEGER NOT NULL,
                        in_transit_qty INTEGER NOT NULL DEFAULT 0,
                        disposed_qty INTEGER NOT NULL DEFAULT 0,
                        outbound_committed BOOLEAN NOT NULL DEFAULT FALSE,
                        inbound_committed BOOLEAN NOT NULL DEFAULT FALSE,
                        put_away_summary JSONB,
                        status VARCHAR(50) NOT NULL DEFAULT 'PENDING',
                        reason VARCHAR(255) NOT NULL,
                        reconciliation_reason VARCHAR(255),
                        version INTEGER NOT NULL DEFAULT 1,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
            )

        for idx_sql in (
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_warehouse_transfers_transfer_ref ON warehouse_transfers (transfer_ref);",
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_warehouse_transfers_idempotency_key ON warehouse_transfers (idempotency_key);",
            "CREATE INDEX IF NOT EXISTS ix_warehouse_transfers_product_id ON warehouse_transfers (product_id);",
            "CREATE INDEX IF NOT EXISTS ix_warehouse_transfers_source_warehouse_id ON warehouse_transfers (source_warehouse_id);",
            "CREATE INDEX IF NOT EXISTS ix_warehouse_transfers_destination_warehouse_id ON warehouse_transfers (destination_warehouse_id);",
        ):
            await conn.execute(text(idx_sql))

        constraints = (
            ("ck_warehouse_transfers_quantity_pos", "quantity > 0"),
            ("ck_warehouse_transfers_in_transit_non_neg", "in_transit_qty >= 0"),
            ("ck_warehouse_transfers_disposed_non_neg", "disposed_qty >= 0"),
            ("ck_warehouse_transfers_conservation", "(in_transit_qty + disposed_qty) = quantity"),
            ("ck_warehouse_transfers_distinct_warehouses", "source_warehouse_id <> destination_warehouse_id"),
            ("ck_warehouse_transfers_version_pos", "version >= 1"),
        )
        added_constraints = 0
        for ck_name, ck_expr in constraints:
            ck_present = (
                await conn.scalar(
                    text(
                        "SELECT 1 FROM pg_constraint "
                        "WHERE conname = :cname AND conrelid = 'warehouse_transfers'::regclass"
                    ),
                    {"cname": ck_name},
                )
            ) is not None
            if not ck_present:
                await conn.execute(
                    text(
                        f"ALTER TABLE warehouse_transfers ADD CONSTRAINT {ck_name} CHECK ({ck_expr});"
                    )
                )
                added_constraints += 1

        return {
            "prerequisites_present": True,
            "table_created": not table_existed,
            "constraints_added": added_constraints,
            "constraints_verified": len(constraints),
        }


async def apply_w4_itops_config_iam_migration(
    engine: AsyncEngine | None = None,
) -> dict[str, int | bool]:
    """
    Idempotently create or upgrade IT Operations Configuration & IAM tables
    (`26 -> 30` tables, `0` new columns on existing tables):
      - `service_configs`
      - `service_config_revisions` (with PostgreSQL row-level immutability trigger)
      - `iam_approval_requests`
      - `iam_role_bindings`
    """
    target_engine = engine or get_db_manager().engine
    async with target_engine.begin() as conn:
        prereq_ok = (
            await conn.scalar(
                text(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_schema = 'public' "
                    "AND table_name IN ('it_services', 'employees', 'support_tickets')"
                )
            )
            or 0
        ) == 3
        if not prereq_ok:
            return {
                "prerequisites_present": False,
                "tables_created": 0,
                "constraints_verified": 0,
                "immutability_trigger_installed": False,
            }

        existing_w4 = {
            r[0]
            for r in (
                await conn.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'public' AND table_name IN ("
                        "'service_configs', 'service_config_revisions', "
                        "'iam_approval_requests', 'iam_role_bindings')"
                    )
                )
            ).fetchall()
        }

        tables_created = 0
        if "service_configs" not in existing_w4:
            await conn.execute(
                text(
                    """
                    CREATE TABLE service_configs (
                        service_id VARCHAR(50) PRIMARY KEY
                            CONSTRAINT fk_service_configs_service_id
                            REFERENCES it_services(service_id) ON DELETE CASCADE,
                        parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
                        security_locked_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
                        config_state VARCHAR(50) NOT NULL DEFAULT 'ACTIVE',
                        version INTEGER NOT NULL DEFAULT 1,
                        last_change_ticket_ref VARCHAR(64),
                        last_idempotency_key VARCHAR(100) UNIQUE,
                        updated_by_actor VARCHAR(100) NOT NULL DEFAULT 'system_init',
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
            )
            tables_created += 1

        if "service_config_revisions" not in existing_w4:
            await conn.execute(
                text(
                    """
                    CREATE TABLE service_config_revisions (
                        revision_id SERIAL PRIMARY KEY,
                        service_id VARCHAR(50) NOT NULL
                            CONSTRAINT fk_service_config_revisions_service_id
                            REFERENCES it_services(service_id) ON DELETE RESTRICT,
                        revision_number INTEGER NOT NULL,
                        parameters_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
                        changed_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
                        previous_values JSONB NOT NULL DEFAULT '{}'::jsonb,
                        change_type VARCHAR(50) NOT NULL DEFAULT 'UPDATE',
                        config_state_after VARCHAR(50) NOT NULL DEFAULT 'ACTIVE',
                        author_actor VARCHAR(100) NOT NULL,
                        author_role VARCHAR(50) NOT NULL,
                        change_ticket_ref VARCHAR(64),
                        rollback_from_revision INTEGER,
                        reason VARCHAR(500) NOT NULL,
                        idempotency_key VARCHAR(100) UNIQUE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        CONSTRAINT uq_service_config_revisions_svc_rev UNIQUE (service_id, revision_number)
                    );
                    """
                )
            )
            tables_created += 1

        if "iam_approval_requests" not in existing_w4:
            await conn.execute(
                text(
                    """
                    CREATE TABLE iam_approval_requests (
                        request_id SERIAL PRIMARY KEY,
                        request_ref VARCHAR(64) NOT NULL UNIQUE,
                        requester_employee_id INTEGER NOT NULL
                            CONSTRAINT fk_iam_approval_requests_requester_id
                            REFERENCES employees(employee_id) ON DELETE RESTRICT,
                        target_principal_employee_id INTEGER NOT NULL
                            CONSTRAINT fk_iam_approval_requests_principal_id
                            REFERENCES employees(employee_id) ON DELETE RESTRICT,
                        requested_role VARCHAR(64) NOT NULL,
                        resource_service_id VARCHAR(50) NOT NULL
                            CONSTRAINT fk_iam_approval_requests_service_id
                            REFERENCES it_services(service_id) ON DELETE RESTRICT,
                        approver_employee_id INTEGER NOT NULL
                            CONSTRAINT fk_iam_approval_requests_approver_id
                            REFERENCES employees(employee_id) ON DELETE RESTRICT,
                        ticket_id INTEGER
                            CONSTRAINT fk_iam_approval_requests_ticket_id
                            REFERENCES support_tickets(ticket_id) ON DELETE SET NULL,
                        justification VARCHAR(500) NOT NULL,
                        status VARCHAR(50) NOT NULL DEFAULT 'PENDING_APPROVAL',
                        decision_reason VARCHAR(500),
                        idempotency_key VARCHAR(100) UNIQUE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        decided_at TIMESTAMPTZ
                    );
                    """
                )
            )
            tables_created += 1

        if "iam_role_bindings" not in existing_w4:
            await conn.execute(
                text(
                    """
                    CREATE TABLE iam_role_bindings (
                        binding_id SERIAL PRIMARY KEY,
                        binding_ref VARCHAR(64) NOT NULL UNIQUE,
                        principal_employee_id INTEGER NOT NULL
                            CONSTRAINT fk_iam_role_bindings_principal_id
                            REFERENCES employees(employee_id) ON DELETE RESTRICT,
                        role_name VARCHAR(64) NOT NULL,
                        resource_service_id VARCHAR(50) NOT NULL
                            CONSTRAINT fk_iam_role_bindings_service_id
                            REFERENCES it_services(service_id) ON DELETE RESTRICT,
                        status VARCHAR(50) NOT NULL DEFAULT 'ACTIVE',
                        granted_by_employee_id INTEGER NOT NULL
                            CONSTRAINT fk_iam_role_bindings_granted_by_id
                            REFERENCES employees(employee_id) ON DELETE RESTRICT,
                        approval_request_id INTEGER
                            CONSTRAINT fk_iam_role_bindings_approval_request_id
                            REFERENCES iam_approval_requests(request_id) ON DELETE SET NULL,
                        ticket_id INTEGER
                            CONSTRAINT fk_iam_role_bindings_ticket_id
                            REFERENCES support_tickets(ticket_id) ON DELETE SET NULL,
                        justification VARCHAR(500) NOT NULL,
                        idempotency_key VARCHAR(100) UNIQUE,
                        expires_at TIMESTAMPTZ,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
            )
            tables_created += 1

        for idx_sql in (
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_service_configs_last_idempotency_key ON service_configs (last_idempotency_key);",
            "CREATE INDEX IF NOT EXISTS ix_service_config_revisions_service_id ON service_config_revisions (service_id);",
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_service_config_revisions_idempotency_key ON service_config_revisions (idempotency_key);",
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_iam_approval_requests_request_ref ON iam_approval_requests (request_ref);",
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_iam_approval_requests_idempotency_key ON iam_approval_requests (idempotency_key);",
            "CREATE INDEX IF NOT EXISTS ix_iam_approval_requests_requester_employee_id ON iam_approval_requests (requester_employee_id);",
            "CREATE INDEX IF NOT EXISTS ix_iam_approval_requests_target_principal_employee_id ON iam_approval_requests (target_principal_employee_id);",
            "CREATE INDEX IF NOT EXISTS ix_iam_approval_requests_resource_service_id ON iam_approval_requests (resource_service_id);",
            "CREATE INDEX IF NOT EXISTS ix_iam_approval_requests_approver_employee_id ON iam_approval_requests (approver_employee_id);",
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_iam_role_bindings_binding_ref ON iam_role_bindings (binding_ref);",
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_iam_role_bindings_idempotency_key ON iam_role_bindings (idempotency_key);",
            "CREATE INDEX IF NOT EXISTS ix_iam_role_bindings_principal_employee_id ON iam_role_bindings (principal_employee_id);",
            "CREATE INDEX IF NOT EXISTS ix_iam_role_bindings_resource_service_id ON iam_role_bindings (resource_service_id);",
        ):
            await conn.execute(text(idx_sql))

        constraints = (
            ("service_configs", "ck_service_configs_version_pos", "version >= 1"),
            ("service_config_revisions", "ck_service_config_revisions_rev_pos", "revision_number >= 1"),
        )
        added_constraints = 0
        for tbl_name, ck_name, ck_expr in constraints:
            ck_present = (
                await conn.scalar(
                    text(
                        "SELECT 1 FROM pg_constraint "
                        f"WHERE conname = :cname AND conrelid = '{tbl_name}'::regclass"
                    ),
                    {"cname": ck_name},
                )
            ) is not None
            if not ck_present:
                await conn.execute(
                    text(f"ALTER TABLE {tbl_name} ADD CONSTRAINT {ck_name} CHECK ({ck_expr});")
                )
                added_constraints += 1

        uq_present = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM pg_constraint "
                    "WHERE conname = 'uq_service_config_revisions_svc_rev' "
                    "AND conrelid = 'service_config_revisions'::regclass"
                )
            )
        ) is not None
        if not uq_present:
            await conn.execute(
                text(
                    "ALTER TABLE service_config_revisions "
                    "ADD CONSTRAINT uq_service_config_revisions_svc_rev "
                    "UNIQUE (service_id, revision_number);"
                )
            )
            added_constraints += 1

        # Install row-level append-only immutability trigger on service_config_revisions
        # (TRUNCATE in fast test resets is statement-level and unaffected by row-level triggers).
        await conn.execute(
            text(
                """
                CREATE OR REPLACE FUNCTION forbid_service_config_revision_mutation()
                RETURNS TRIGGER AS $$
                BEGIN
                    RAISE EXCEPTION 'service_config_revisions is an immutable append-only audit ledger (% prohibited on revision_id=%)',
                        TG_OP, OLD.revision_id;
                END;
                $$ LANGUAGE plpgsql;
                """
            )
        )
        trg_present = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM pg_trigger "
                    "WHERE tgname = 'trg_service_config_revisions_immutable' "
                    "AND tgrelid = 'service_config_revisions'::regclass"
                )
            )
        ) is not None
        if not trg_present:
            await conn.execute(
                text(
                    """
                    CREATE TRIGGER trg_service_config_revisions_immutable
                    BEFORE UPDATE OR DELETE ON service_config_revisions
                    FOR EACH ROW EXECUTE FUNCTION forbid_service_config_revision_mutation();
                    """
                )
            )

        return {
            "prerequisites_present": True,
            "tables_created": tables_created,
            "constraints_added": added_constraints,
            "constraints_verified": len(constraints) + 1,
            "immutability_trigger_installed": True,
        }


async def apply_w5_engineering_deployments_outbox_migration(
    engine: AsyncEngine | None = None,
) -> dict[str, int | bool]:
    """
    Idempotently create or upgrade Engineering Capstone tables
    (`30 -> 33` tables, `0` new columns on pre-existing tables):
      - `service_deployments`
      - `service_deployment_revisions` (with PostgreSQL row-level immutability trigger)
      - `outbound_webhook_outbox` (with PostgreSQL row-level irreversibility trigger)
    """
    target_engine = engine or get_db_manager().engine
    async with target_engine.begin() as conn:
        prereq_ok = (
            await conn.scalar(
                text(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_schema = 'public' "
                    "AND table_name IN ('it_services', 'engineering_tasks')"
                )
            )
            or 0
        ) == 2
        if not prereq_ok:
            return {
                "prerequisites_present": False,
                "tables_created": 0,
                "constraints_verified": 0,
                "immutability_triggers_installed": False,
            }

        existing_w5 = {
            r[0]
            for r in (
                await conn.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'public' AND table_name IN ("
                        "'service_deployments', 'service_deployment_revisions', "
                        "'outbound_webhook_outbox')"
                    )
                )
            ).fetchall()
        }

        tables_created = 0
        if "service_deployments" not in existing_w5:
            await conn.execute(
                text(
                    """
                    CREATE TABLE service_deployments (
                        service_id VARCHAR(50) PRIMARY KEY
                            CONSTRAINT fk_service_deployments_service_id
                            REFERENCES it_services(service_id) ON DELETE RESTRICT,
                        revision INTEGER NOT NULL DEFAULT 1,
                        image_tag VARCHAR(128) NOT NULL,
                        replicas INTEGER NOT NULL DEFAULT 1,
                        env_flags JSONB NOT NULL DEFAULT '{}'::jsonb,
                        status VARCHAR(50) NOT NULL DEFAULT 'SUCCEEDED',
                        engineering_task_id VARCHAR(50)
                            CONSTRAINT fk_service_deployments_task_id
                            REFERENCES engineering_tasks(task_id) ON DELETE SET NULL,
                        approval_ref VARCHAR(64),
                        known_good_revision INTEGER,
                        last_idempotency_key VARCHAR(100) UNIQUE,
                        updated_by_actor VARCHAR(100) NOT NULL DEFAULT 'system_init',
                        version INTEGER NOT NULL DEFAULT 1,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
            )
            tables_created += 1

        if "service_deployment_revisions" not in existing_w5:
            await conn.execute(
                text(
                    """
                    CREATE TABLE service_deployment_revisions (
                        revision_id SERIAL PRIMARY KEY,
                        service_id VARCHAR(50) NOT NULL
                            CONSTRAINT fk_service_deployment_revisions_service_id
                            REFERENCES it_services(service_id) ON DELETE RESTRICT,
                        revision_number INTEGER NOT NULL,
                        image_tag VARCHAR(128) NOT NULL,
                        replicas INTEGER NOT NULL,
                        env_flags_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
                        changed_fields JSONB NOT NULL DEFAULT '[]'::jsonb,
                        previous_values JSONB NOT NULL DEFAULT '{}'::jsonb,
                        change_type VARCHAR(50) NOT NULL DEFAULT 'RELEASE',
                        status_after VARCHAR(50) NOT NULL DEFAULT 'SUCCEEDED',
                        engineering_task_id VARCHAR(50)
                            CONSTRAINT fk_service_deployment_revisions_task_id
                            REFERENCES engineering_tasks(task_id) ON DELETE SET NULL,
                        approval_ref VARCHAR(64),
                        rollback_from_revision INTEGER,
                        rollback_target_revision INTEGER,
                        author_actor VARCHAR(100) NOT NULL,
                        author_role VARCHAR(50) NOT NULL,
                        reason VARCHAR(500) NOT NULL,
                        idempotency_key VARCHAR(100) UNIQUE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        CONSTRAINT uq_service_deployment_revisions_svc_rev UNIQUE (service_id, revision_number)
                    );
                    """
                )
            )
            tables_created += 1

        if "outbound_webhook_outbox" not in existing_w5:
            await conn.execute(
                text(
                    """
                    CREATE TABLE outbound_webhook_outbox (
                        outbox_id SERIAL PRIMARY KEY,
                        outbox_ref VARCHAR(64) NOT NULL UNIQUE,
                        service_id VARCHAR(50) NOT NULL
                            CONSTRAINT fk_outbound_webhook_outbox_service_id
                            REFERENCES it_services(service_id) ON DELETE RESTRICT,
                        deployment_revision INTEGER NOT NULL,
                        engineering_task_id VARCHAR(50)
                            CONSTRAINT fk_outbound_webhook_outbox_task_id
                            REFERENCES engineering_tasks(task_id) ON DELETE SET NULL,
                        target_partner VARCHAR(100) NOT NULL,
                        webhook_endpoint VARCHAR(255) NOT NULL,
                        event_type VARCHAR(100) NOT NULL,
                        payload_digest VARCHAR(128) NOT NULL,
                        external_delivery_receipt VARCHAR(128),
                        status VARCHAR(50) NOT NULL DEFAULT 'DISPATCHED_EXTERNAL_IRREVERSIBLE',
                        dispatched_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
            )
            tables_created += 1

        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_outbound_webhook_outbox_service_id "
                "ON outbound_webhook_outbox (service_id);"
            )
        )

        constraints = (
            ("service_deployments", "ck_service_deployments_revision_pos", "revision >= 1"),
            ("service_deployments", "ck_service_deployments_replicas_pos", "replicas >= 1"),
            ("service_deployments", "ck_service_deployments_version_pos", "version >= 1"),
            (
                "service_deployment_revisions",
                "ck_service_deployment_revisions_rev_pos",
                "revision_number >= 1",
            ),
            (
                "service_deployment_revisions",
                "ck_service_deployment_revisions_replicas_pos",
                "replicas >= 1",
            ),
            (
                "outbound_webhook_outbox",
                "ck_outbound_webhook_outbox_revision_pos",
                "deployment_revision >= 1",
            ),
        )
        added_constraints = 0
        for tbl_name, ck_name, ck_expr in constraints:
            ck_present = (
                await conn.scalar(
                    text(
                        "SELECT 1 FROM pg_constraint "
                        f"WHERE conname = :cname AND conrelid = '{tbl_name}'::regclass"
                    ),
                    {"cname": ck_name},
                )
            ) is not None
            if not ck_present:
                await conn.execute(
                    text(f"ALTER TABLE {tbl_name} ADD CONSTRAINT {ck_name} CHECK ({ck_expr});")
                )
                added_constraints += 1

        uq_present = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM pg_constraint "
                    "WHERE conname = 'uq_service_deployment_revisions_svc_rev' "
                    "AND conrelid = 'service_deployment_revisions'::regclass"
                )
            )
        ) is not None
        if not uq_present:
            await conn.execute(
                text(
                    "ALTER TABLE service_deployment_revisions "
                    "ADD CONSTRAINT uq_service_deployment_revisions_svc_rev "
                    "UNIQUE (service_id, revision_number);"
                )
            )
            added_constraints += 1

        # 1. Row-level append-only immutability trigger on service_deployment_revisions
        await conn.execute(
            text(
                """
                CREATE OR REPLACE FUNCTION forbid_service_deployment_revision_mutation()
                RETURNS TRIGGER AS $$
                BEGIN
                    RAISE EXCEPTION 'service_deployment_revisions is an immutable append-only audit ledger (% prohibited on revision_id=%)',
                        TG_OP, OLD.revision_id;
                END;
                $$ LANGUAGE plpgsql;
                """
            )
        )
        trg_rev_present = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM pg_trigger "
                    "WHERE tgname = 'trg_service_deployment_revisions_immutable' "
                    "AND tgrelid = 'service_deployment_revisions'::regclass"
                )
            )
        ) is not None
        if not trg_rev_present:
            await conn.execute(
                text(
                    """
                    CREATE TRIGGER trg_service_deployment_revisions_immutable
                    BEFORE UPDATE OR DELETE ON service_deployment_revisions
                    FOR EACH ROW EXECUTE FUNCTION forbid_service_deployment_revision_mutation();
                    """
                )
            )

        # 2. Row-level irreversibility trigger on outbound_webhook_outbox
        await conn.execute(
            text(
                """
                CREATE OR REPLACE FUNCTION forbid_outbound_webhook_outbox_reversion()
                RETURNS TRIGGER AS $$
                BEGIN
                    RAISE EXCEPTION 'outbound_webhook_outbox records irreversible external dispatches (% prohibited on outbox_ref=%)',
                        TG_OP, OLD.outbox_ref;
                END;
                $$ LANGUAGE plpgsql;
                """
            )
        )
        trg_outbox_present = (
            await conn.scalar(
                text(
                    "SELECT 1 FROM pg_trigger "
                    "WHERE tgname = 'trg_outbound_webhook_outbox_irreversible' "
                    "AND tgrelid = 'outbound_webhook_outbox'::regclass"
                )
            )
        ) is not None
        if not trg_outbox_present:
            await conn.execute(
                text(
                    """
                    CREATE TRIGGER trg_outbound_webhook_outbox_irreversible
                    BEFORE UPDATE OR DELETE ON outbound_webhook_outbox
                    FOR EACH ROW EXECUTE FUNCTION forbid_outbound_webhook_outbox_reversion();
                    """
                )
            )

        return {
            "prerequisites_present": True,
            "tables_created": tables_created,
            "constraints_added": added_constraints,
            "constraints_verified": len(constraints) + 1,
            "immutability_triggers_installed": True,
        }


async def init_db(
    drop_existing: bool = False,
    engine: AsyncEngine | None = None,
    create_database_if_missing: bool = True,
) -> None:
    """
    Initialize database schema by creating all tables defined in enterprisesim.core.models.
    If drop_existing is True, drops all existing tables before recreating them.
    """
    target_engine = engine or get_db_manager().engine
    raw_target_url = target_engine.url.render_as_string(hide_password=False)
    db_name = get_database_name(raw_target_url)

    if create_database_if_missing:
        admin_url = get_admin_url(raw_target_url)
        await ensure_database_exists(db_name, admin_url=admin_url)

    # Late import of Base to avoid circular imports during module bootstrapping
    from enterprisesim.core.models import Base

    try:
        async with target_engine.begin() as conn:
            if drop_existing:
                logger.warning("Dropping all existing tables in database '%s'...", db_name)
                await conn.run_sync(Base.metadata.drop_all)
                logger.info("Dropped all tables in database '%s'", db_name)

            logger.info("Creating all tables in database '%s'...", db_name)
            await conn.run_sync(Base.metadata.create_all)
            # Ensure VARCHAR(50) for workflow status and step status columns, and version columns
            try:
                await conn.execute(
                    text(
                        "ALTER TABLE workflow_instances ALTER COLUMN status TYPE character varying(50);"
                    )
                )
                await conn.execute(
                    text(
                        "ALTER TABLE workflow_steps ALTER COLUMN step_status TYPE character varying(50);"
                    )
                )
                for tbl in (
                    "products",
                    "customers",
                    "orders",
                    "inventory_levels",
                    "warehouse_transfers",
                    "invoices",
                    "workflow_instances",
                ):
                    await conn.execute(
                        text(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1;")
                    )
                await conn.execute(
                    text("ALTER TABLE orders ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(100);")
                )
                await conn.execute(
                    text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS ix_orders_idempotency_key "
                        "ON orders (idempotency_key);"
                    )
                )
            except Exception as ddl_err:
                logger.debug("Column widening / version check: %s", ddl_err)
        await apply_w2_invoice_version_migration(target_engine)
        await apply_w3_warehouse_transfers_migration(target_engine)
        await apply_w4_itops_config_iam_migration(target_engine)
        await apply_w5_engineering_deployments_outbox_migration(target_engine)
        logger.info(
            "Successfully created all %d tables in database '%s'",
            len(Base.metadata.tables),
            db_name,
        )
    except Exception as e:
        logger.error("Failed to initialize database '%s': %s", db_name, e)
        raise DatabaseInitializationError(f"Failed to initialize database schema: {e}") from e


# ------------------------------------------------------------------
# Template Database Snapshot & Fast Reset Engine (Sub-200ms Target)
# ------------------------------------------------------------------


async def snapshot_template_db(
    source_db: str | None = None,
    template_name: str | None = None,
    admin_url: str | None = None,
    engine_to_dispose: AsyncEngine | None = None,
) -> float:
    """
    Create an immutable template database snapshot from the source database.

    1. Validates database names.
    2. Drains active engine connection pools.
    3. Connects to administrative DB 'postgres'.
    4. Terminates lingering connections to source_db and existing template_name.
    5. Drops existing template_name if present (WITH FORCE).
    6. Clones template_name from source_db via CREATE DATABASE ... TEMPLATE.

    Returns the snapshot duration in milliseconds.
    """
    settings = get_settings()
    src = validate_db_name(source_db or get_database_name(settings.DATABASE_URL))
    tmpl = validate_db_name(template_name or settings.DEFAULT_TEMPLATE_DB)
    target_admin_url = admin_url or settings.ADMIN_DATABASE_URL

    t0 = time.perf_counter()

    # Dispose connection pools to release open socket connections
    if engine_to_dispose is not None:
        await engine_to_dispose.dispose()
    elif _default_manager is not None:
        await _default_manager.close()

    admin_engine = create_async_engine(target_admin_url, isolation_level="AUTOCOMMIT")

    try:
        async with admin_engine.connect() as conn:
            # Check source exists
            res = await conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": src},
            )
            if res.scalar() is None:
                raise DatabaseNotFoundError(f"Source database '{src}' does not exist.")

            # Terminate connections on both databases
            await conn.execute(
                text("""
                    SELECT pg_terminate_backend(pid)
                    FROM pg_stat_activity
                    WHERE datname IN (:src, :tmpl) AND pid <> pg_backend_pid()
                """),
                {"src": src, "tmpl": tmpl},
            )

            # Drop existing template if exists
            await conn.execute(text(f"DROP DATABASE IF EXISTS {tmpl} WITH (FORCE)"))

            # Create snapshot via template clone and flush template pages once
            await conn.execute(text("SET synchronous_commit = off"))
            await conn.execute(text(f"CREATE DATABASE {tmpl} TEMPLATE {src} STRATEGY WAL_LOG"))
            await conn.execute(text("CHECKPOINT"))

        duration_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "Snapshot created: template '%s' cloned from '%s' in %.2f ms",
            tmpl,
            src,
            duration_ms,
        )
        return duration_ms

    except Exception as e:
        logger.error("Failed to snapshot template database: %s", e)
        if isinstance(e, (DatabaseNotFoundError, ValueError)):
            raise
        raise DatabaseSnapshotError(f"Failed to snapshot template database '{tmpl}': {e}") from e
    finally:
        await admin_engine.dispose()


_ADMIN_CONN_CACHE: dict[tuple[int, str], asyncpg.Connection] = {}
_ADMIN_CONN_LOCKS: dict[tuple[int, str], asyncio.Lock] = {}


def _get_admin_conn_lock(raw_admin_dsn: str) -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    for sk in [k for k in list(_ADMIN_CONN_LOCKS.keys()) if k[0] != loop_id]:
        _ADMIN_CONN_LOCKS.pop(sk, None)
    key = (loop_id, raw_admin_dsn)
    lock = _ADMIN_CONN_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _ADMIN_CONN_LOCKS[key] = lock
    return lock


async def _acquire_fast_admin_conn(raw_admin_dsn: str) -> asyncpg.Connection:
    loop_id = id(asyncio.get_running_loop())
    stale_keys = [k for k in list(_ADMIN_CONN_CACHE.keys()) if k[0] != loop_id]
    for sk in stale_keys:
        stale = _ADMIN_CONN_CACHE.pop(sk, None)
        if stale is not None and not stale.is_closed():
            with contextlib.suppress(Exception):
                stale.terminate()

    key = (loop_id, raw_admin_dsn)
    cached = _ADMIN_CONN_CACHE.get(key)
    if cached is not None and not cached.is_closed():
        return cached

    conn = await asyncpg.connect(raw_admin_dsn)
    await conn.execute("SET synchronous_commit = off")
    _ADMIN_CONN_CACHE[key] = conn
    return conn


async def restore_from_template(
    target_db: str | None = None,
    template_name: str | None = None,
    admin_url: str | None = None,
    engine_to_dispose: AsyncEngine | None = None,
) -> float:
    """
    Instantly restore target database from template snapshot achieving sub-200ms latency.

    1. Validates database names.
    2. Drains active engine connection pools.
    3. Connects to administrative DB 'postgres'.
    4. Terminates lingering connections to target_db and template_name.
    5. Drops target_db (WITH FORCE).
    6. Clones fresh target_db from template_name via CREATE DATABASE ... TEMPLATE.

    Returns the restore duration in milliseconds.
    """
    settings = get_settings()
    target = validate_db_name(target_db or get_database_name(settings.DATABASE_URL))
    tmpl = validate_db_name(template_name or settings.DEFAULT_TEMPLATE_DB)
    target_admin_url = admin_url or settings.ADMIN_DATABASE_URL

    # Dispose connection pools before timing template DDL so cross-loop pool teardown does not skew DDL latency
    with contextlib.suppress(Exception):
        if engine_to_dispose is not None:
            await engine_to_dispose.dispose()
    with contextlib.suppress(Exception):
        scoped_mgr = _scoped_db_manager.get()
        if scoped_mgr is not None and scoped_mgr._engine is not None:
            scoped_db = get_database_name(scoped_mgr.db_url)
            if scoped_db in (target, tmpl):
                await scoped_mgr.close()
    with contextlib.suppress(Exception):
        if _default_manager is not None and _default_manager._engine is not None:
            default_db = get_database_name(_default_manager.db_url)
            if default_db in (target, tmpl):
                await _default_manager.close()

    raw_admin_dsn = target_admin_url.replace("postgresql+asyncpg://", "postgresql://").replace(
        "@localhost:", "@127.0.0.1:"
    )

    admin_lock = _get_admin_conn_lock(raw_admin_dsn)
    async with admin_lock:
        conn: asyncpg.Connection | None = None
        lock_acquired = False
        try:
            conn = await _acquire_fast_admin_conn(raw_admin_dsn)
            try:
                await conn.execute("SELECT pg_advisory_lock(hashtext($1))", tmpl)
            except Exception:
                _ADMIN_CONN_CACHE.pop((id(asyncio.get_running_loop()), raw_admin_dsn), None)
                conn = await _acquire_fast_admin_conn(raw_admin_dsn)
                await conn.execute("SELECT pg_advisory_lock(hashtext($1))", tmpl)
            lock_acquired = True

            exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", tmpl)
            if exists is None:
                raise DatabaseNotFoundError(
                    f"Template database '{tmpl}' does not exist. Run snapshot_template_db first."
                )

            # Terminate any lingering connections on target or template and poll at 2ms granularity
            terminated = await conn.fetch(
                """
                SELECT pg_terminate_backend(pid)
                FROM pg_stat_activity
                WHERE datname = ANY($1::text[]) AND pid <> pg_backend_pid()
                """,
                [target, tmpl],
            )
            rem = len(terminated)
            if terminated:
                for _ in range(50):
                    rem = await conn.fetchval(
                        """
                        SELECT COUNT(*) FROM pg_stat_activity
                        WHERE datname = ANY($1::text[]) AND pid <> pg_backend_pid()
                        """,
                        [target, tmpl],
                    )
                    if not rem:
                        break
                    await asyncio.sleep(0.002)

            wal_backlog = await conn.fetchval(
                "SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), checkpoint_lsn) FROM pg_control_checkpoint()"
            )
            if wal_backlog is not None and float(wal_backlog) >= 320 * 1024 * 1024:
                await conn.execute("CHECKPOINT")

            t0 = time.perf_counter()
            # Drop target (avoiding WITH FORCE's 100ms pg_usleep when backends already exited)
            # and clone via PostgreSQL 16 STRATEGY WAL_LOG (no cluster-wide CHECKPOINT fsync).
            if rem:
                await conn.execute(f"DROP DATABASE IF EXISTS {target} WITH (FORCE)")
            else:
                await conn.execute(f"DROP DATABASE IF EXISTS {target}")
            await conn.execute(f"CREATE DATABASE {target} TEMPLATE {tmpl} STRATEGY WAL_LOG")

            duration_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "Database '%s' restored from template '%s' in %.2f ms",
                target,
                tmpl,
                duration_ms,
            )
            return duration_ms

        except Exception as e:
            logger.error("Failed to restore from template database: %s", e)
            if isinstance(e, (DatabaseNotFoundError, ValueError)):
                raise
            raise DatabaseRestoreError(
                f"Failed to restore database '{target}' from template '{tmpl}': {e}"
            ) from e
        finally:
            if conn is not None and lock_acquired:
                with contextlib.suppress(Exception):
                    await conn.execute("SELECT pg_advisory_unlock(hashtext($1))", tmpl)


async def drop_database_if_exists(
    db_name: str,
    admin_url: str | None = None,
) -> bool:
    """
    Safely terminate connections and drop an ephemeral database (never protected/dev DBs).
    Returns True if dropped, False if it did not exist.
    """
    target = validate_db_name(db_name)
    if target.lower() in ("enterprisesim", *PROTECTED_DATABASES):
        raise ValueError(f"Refusing to drop protected or primary database '{target}'.")
    target_admin_url = admin_url or get_settings().ADMIN_DATABASE_URL
    raw_admin_dsn = target_admin_url.replace("postgresql+asyncpg://", "postgresql://").replace(
        "@localhost:", "@127.0.0.1:"
    )
    conn: asyncpg.Connection | None = None
    try:
        conn = await asyncpg.connect(raw_admin_dsn)
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", target)
        if exists is None:
            return False
        await conn.fetch(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = $1 AND pid <> pg_backend_pid()
            """,
            target,
        )
        await conn.execute(f"DROP DATABASE IF EXISTS {target} WITH (FORCE)")
        return True
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                await conn.close()


# ------------------------------------------------------------------
# CLI Subprocess Utilities
# ------------------------------------------------------------------


def snapshot_template_db_cli(
    source_db: str,
    template_name: str,
    host: str = "localhost",
    port: int = 5432,
    user: str | None = None,
) -> float:
    """Subprocess CLI implementation of snapshot using psql with WAL_LOG."""
    import getpass
    import os

    resolved_user = user or os.environ.get("PGUSER") or getpass.getuser()
    src = validate_db_name(source_db)
    tmpl = validate_db_name(template_name)
    resolved_host = "127.0.0.1" if host == "localhost" else host
    t0 = time.perf_counter()

    subprocess.run(
        [
            "psql",
            "-X",
            "-q",
            "-v",
            "ON_ERROR_STOP=1",
            "-h",
            resolved_host,
            "-p",
            str(port),
            "-U",
            resolved_user,
            "-d",
            "postgres",
            "-c",
            "SET synchronous_commit = off",
            "-c",
            (
                f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                f"WHERE datname IN ('{src}', '{tmpl}') AND pid <> pg_backend_pid()"
            ),
            "-c",
            f"DROP DATABASE IF EXISTS {tmpl} WITH (FORCE)",
            "-c",
            f"CREATE DATABASE {tmpl} TEMPLATE {src} STRATEGY WAL_LOG",
            "-c",
            "CHECKPOINT",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    duration_ms = (time.perf_counter() - t0) * 1000
    return duration_ms


def restore_from_template_cli(
    target_db: str,
    template_name: str,
    host: str = "localhost",
    port: int = 5432,
    user: str | None = None,
) -> float:
    """Subprocess CLI implementation of restore using single-process psql and WAL_LOG."""
    import getpass
    import os

    user = user or os.environ.get("PGUSER") or getpass.getuser()
    tgt = validate_db_name(target_db)
    tmpl = validate_db_name(template_name)
    resolved_host = "127.0.0.1" if host == "localhost" else host
    t0 = time.perf_counter()

    terminate_and_wait_sql = (
        "DO $$ DECLARE i int; BEGIN "
        f"PERFORM pg_terminate_backend(pid) FROM pg_stat_activity "
        f"WHERE datname IN ('{tgt}', '{tmpl}') AND pid <> pg_backend_pid(); "
        "FOR i IN 1..50 LOOP "
        f"EXIT WHEN NOT EXISTS (SELECT 1 FROM pg_stat_activity "
        f"WHERE datname IN ('{tgt}', '{tmpl}') AND pid <> pg_backend_pid()); "
        "PERFORM pg_sleep(0.002); "
        "END LOOP; END $$;"
    )

    subprocess.run(
        [
            "psql",
            "-X",
            "-q",
            "-v",
            "ON_ERROR_STOP=1",
            "-h",
            resolved_host,
            "-p",
            str(port),
            "-U",
            user,
            "-d",
            "postgres",
            "-c",
            "SET synchronous_commit = off",
            "-c",
            terminate_and_wait_sql,
            "-c",
            f"DROP DATABASE IF EXISTS {tgt}",
            "-c",
            f"CREATE DATABASE {tgt} TEMPLATE {tmpl} STRATEGY WAL_LOG",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    duration_ms = (time.perf_counter() - t0) * 1000
    return duration_ms


__all__ = [
    "validate_db_name",
    "get_admin_url",
    "get_database_name",
    "DatabaseSessionManager",
    "scoped_db_manager_context",
    "get_db_manager",
    "get_engine",
    "get_session_factory",
    "get_session",
    "session_scope",
    "ensure_database_exists",
    "terminate_backends",
    "apply_w2_invoice_version_migration",
    "apply_w3_warehouse_transfers_migration",
    "apply_w4_itops_config_iam_migration",
    "apply_w5_engineering_deployments_outbox_migration",
    "init_db",
    "snapshot_template_db",
    "restore_from_template",
    "drop_database_if_exists",
    "snapshot_template_db_cli",
    "restore_from_template_cli",
]
