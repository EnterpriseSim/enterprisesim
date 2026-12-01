"""
Database State Reset and Template Snapshot Harness for E2E Testing.

Provides sub-200ms database recreation using PostgreSQL template cloning
(`enterprisesim_seed`) and fast table truncation (~15-25ms) with sequence reset
for rapid per-test isolation.
"""

from __future__ import annotations

import re

import asyncpg

from .config import config

# Validation regex for PostgreSQL database identifiers to prevent SQL injection in DDL
_DB_IDENTIFIER_REGEX = re.compile(r"^[a-zA-Z0-9_]{1,63}$")

# Dynamic transactional tables that can be truncated for fast per-test isolation.
# Includes all mutable operational entities, workflow states, and event journal entries.
TRANSACTIONAL_TABLES = [
    "ticket_comments",
    "support_tickets",
    "outbound_webhook_outbox",
    "service_deployment_revisions",
    "service_deployments",
    "iam_role_bindings",
    "iam_approval_requests",
    "service_config_revisions",
    "service_configs",
    "it_incidents",
    "refunds",
    "payments",
    "invoices",
    "fulfillment_orders",
    "order_items",
    "orders",
    "purchase_orders",
    "warehouse_transfers",
    "inventory_levels",
    "ledger_entries",
    "workflow_steps",
    "workflow_instances",
    "evaluator_event_journal",
]


def _validate_identifier(db_name: str) -> str:
    """Validate database identifier to prevent SQL injection in DDL commands."""
    if not db_name or not _DB_IDENTIFIER_REGEX.match(db_name):
        raise ValueError(
            f"Invalid database name '{db_name}'. "
            "Must be 1-63 alphanumeric characters or underscores."
        )
    return db_name


class DatabaseResetHarness:
    """Manages template cloning, connection termination, and table truncation."""

    @staticmethod
    async def _ensure_w2_invoice_version(conn: asyncpg.Connection) -> None:
        """Idempotently ensure `invoices.version` exists on pre-existing test/seed databases."""
        has_invoices = await conn.fetchval(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name = 'invoices';"
        )
        if not has_invoices:
            return
        has_version = await conn.fetchval(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'invoices' "
            "AND column_name = 'version';"
        )
        if not has_version:
            await conn.execute(
                "ALTER TABLE invoices ADD COLUMN version INTEGER NOT NULL DEFAULT 1;"
            )
        has_ck = await conn.fetchval(
            "SELECT 1 FROM pg_constraint "
            "WHERE conname = 'ck_invoices_version_pos' AND conrelid = 'invoices'::regclass;"
        )
        if not has_ck:
            await conn.execute("UPDATE invoices SET version = 1 WHERE version IS NULL OR version < 1;")
            await conn.execute(
                "ALTER TABLE invoices "
                "ADD CONSTRAINT ck_invoices_version_pos CHECK (version >= 1);"
            )

    @staticmethod
    async def _ensure_w3_warehouse_transfers(conn: asyncpg.Connection) -> None:
        """Idempotently ensure `warehouse_transfers` exists on pre-existing test/seed databases."""
        has_prereqs = await conn.fetchval(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN ('products', 'warehouses');"
        )
        if not has_prereqs or int(has_prereqs) < 2:
            return
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS warehouse_transfers (
                transfer_id SERIAL PRIMARY KEY,
                transfer_ref VARCHAR(64) NOT NULL,
                idempotency_key VARCHAR(100),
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
        await conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_warehouse_transfers_transfer_ref ON warehouse_transfers (transfer_ref);"
        )
        await conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_warehouse_transfers_idempotency_key ON warehouse_transfers (idempotency_key);"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_warehouse_transfers_product_id ON warehouse_transfers (product_id);"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_warehouse_transfers_source_warehouse_id ON warehouse_transfers (source_warehouse_id);"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_warehouse_transfers_destination_warehouse_id ON warehouse_transfers (destination_warehouse_id);"
        )
        for ck_name, ck_expr in (
            ("ck_warehouse_transfers_quantity_pos", "quantity > 0"),
            ("ck_warehouse_transfers_in_transit_non_neg", "in_transit_qty >= 0"),
            ("ck_warehouse_transfers_disposed_non_neg", "disposed_qty >= 0"),
            ("ck_warehouse_transfers_conservation", "(in_transit_qty + disposed_qty) = quantity"),
            ("ck_warehouse_transfers_distinct_warehouses", "source_warehouse_id <> destination_warehouse_id"),
            ("ck_warehouse_transfers_version_pos", "version >= 1"),
        ):
            has_ck = await conn.fetchval(
                "SELECT 1 FROM pg_constraint "
                "WHERE conname = $1 AND conrelid = 'warehouse_transfers'::regclass;",
                ck_name,
            )
            if not has_ck:
                await conn.execute(
                    f"ALTER TABLE warehouse_transfers ADD CONSTRAINT {ck_name} CHECK ({ck_expr});"
                )

    @staticmethod
    async def _ensure_w4_itops_config_iam(conn: asyncpg.Connection) -> None:
        """Idempotently ensure the 4 W4 IT config & IAM tables + immutability trigger exist."""
        has_prereqs = await conn.fetchval(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN ('it_services', 'employees', 'support_tickets');"
        )
        if not has_prereqs or int(has_prereqs) < 3:
            return
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS service_configs (
                service_id VARCHAR(50) PRIMARY KEY
                    CONSTRAINT fk_service_configs_service_id
                    REFERENCES it_services(service_id) ON DELETE RESTRICT,
                parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
                security_locked_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
                config_state VARCHAR(50) NOT NULL DEFAULT 'ACTIVE',
                version INTEGER NOT NULL DEFAULT 1,
                last_change_ticket_ref VARCHAR(64),
                last_idempotency_key VARCHAR(100) UNIQUE,
                updated_by_actor VARCHAR(100) NOT NULL DEFAULT 'system_init',
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CONSTRAINT ck_service_configs_version_pos CHECK (version >= 1)
            );
            CREATE TABLE IF NOT EXISTS service_config_revisions (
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
                CONSTRAINT uq_service_config_revisions_svc_rev UNIQUE (service_id, revision_number),
                CONSTRAINT ck_service_config_revisions_rev_pos CHECK (revision_number >= 1)
            );
            CREATE TABLE IF NOT EXISTS iam_approval_requests (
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
            CREATE TABLE IF NOT EXISTS iam_role_bindings (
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
            CREATE OR REPLACE FUNCTION forbid_service_config_revision_mutation()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION 'service_config_revisions is an immutable append-only audit ledger (% prohibited on revision_id=%)',
                    TG_OP, OLD.revision_id;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        has_trg = await conn.fetchval(
            "SELECT 1 FROM pg_trigger "
            "WHERE tgname = 'trg_service_config_revisions_immutable' "
            "AND tgrelid = 'service_config_revisions'::regclass;"
        )
        if not has_trg:
            await conn.execute(
                """
                CREATE TRIGGER trg_service_config_revisions_immutable
                BEFORE UPDATE OR DELETE ON service_config_revisions
                FOR EACH ROW EXECUTE FUNCTION forbid_service_config_revision_mutation();
                """
            )

    @staticmethod
    async def _ensure_w5_engineering_deployments_outbox(conn: asyncpg.Connection) -> None:
        """Idempotently ensure the 3 W5 Engineering deployment & outbox tables + triggers exist."""
        has_prereqs = await conn.fetchval(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN ('it_services', 'engineering_tasks');"
        )
        if not has_prereqs or int(has_prereqs) < 2:
            return
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS service_deployments (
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
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CONSTRAINT ck_service_deployments_revision_pos CHECK (revision >= 1),
                CONSTRAINT ck_service_deployments_replicas_pos CHECK (replicas >= 1),
                CONSTRAINT ck_service_deployments_version_pos CHECK (version >= 1)
            );
            CREATE TABLE IF NOT EXISTS service_deployment_revisions (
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
                CONSTRAINT uq_service_deployment_revisions_svc_rev UNIQUE (service_id, revision_number),
                CONSTRAINT ck_service_deployment_revisions_rev_pos CHECK (revision_number >= 1),
                CONSTRAINT ck_service_deployment_revisions_replicas_pos CHECK (replicas >= 1)
            );
            CREATE TABLE IF NOT EXISTS outbound_webhook_outbox (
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
                dispatched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CONSTRAINT ck_outbound_webhook_outbox_revision_pos CHECK (deployment_revision >= 1)
            );
            CREATE OR REPLACE FUNCTION forbid_service_deployment_revision_mutation()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION 'service_deployment_revisions is an immutable append-only audit ledger (% prohibited on revision_id=%)',
                    TG_OP, OLD.revision_id;
            END;
            $$ LANGUAGE plpgsql;
            CREATE OR REPLACE FUNCTION forbid_outbound_webhook_outbox_reversion()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION 'outbound_webhook_outbox records irreversible external dispatches (% prohibited on outbox_ref=%)',
                    TG_OP, OLD.outbox_ref;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        has_trg_rev = await conn.fetchval(
            "SELECT 1 FROM pg_trigger "
            "WHERE tgname = 'trg_service_deployment_revisions_immutable' "
            "AND tgrelid = 'service_deployment_revisions'::regclass;"
        )
        if not has_trg_rev:
            await conn.execute(
                """
                CREATE TRIGGER trg_service_deployment_revisions_immutable
                BEFORE UPDATE OR DELETE ON service_deployment_revisions
                FOR EACH ROW EXECUTE FUNCTION forbid_service_deployment_revision_mutation();
                """
            )
        has_trg_outbox = await conn.fetchval(
            "SELECT 1 FROM pg_trigger "
            "WHERE tgname = 'trg_outbound_webhook_outbox_irreversible' "
            "AND tgrelid = 'outbound_webhook_outbox'::regclass;"
        )
        if not has_trg_outbox:
            await conn.execute(
                """
                CREATE TRIGGER trg_outbound_webhook_outbox_irreversible
                BEFORE UPDATE OR DELETE ON outbound_webhook_outbox
                FOR EACH ROW EXECUTE FUNCTION forbid_outbound_webhook_outbox_reversion();
                """
            )

    @staticmethod
    async def terminate_test_connections(
        admin_db_url: str | None = None,
        test_db_name: str | None = None,
    ) -> None:
        """Terminate all active connections to the test database to permit DROP DATABASE."""
        admin_url = admin_db_url or config.admin_db_url
        target_db = _validate_identifier(test_db_name or config.test_db_name)
        conn = await asyncpg.connect(admin_url)
        try:
            await conn.execute(
                f"""
                SELECT pg_terminate_backend(pid)
                FROM pg_stat_activity
                WHERE datname = '{target_db}' AND pid <> pg_backend_pid();
                """
            )
        finally:
            await conn.close()

    @classmethod
    async def clone_from_template(
        cls,
        admin_db_url: str | None = None,
        template_name: str | None = None,
        test_db_name: str | None = None,
    ) -> None:
        """Perform full drop and re-clone from template database in <200ms."""
        admin_url = admin_db_url or config.admin_db_url
        tpl_name = _validate_identifier(template_name or config.template_db_name)
        target_db = _validate_identifier(test_db_name or config.test_db_name)

        conn = await asyncpg.connect(admin_url)
        try:
            # 1. Verify template database exists before dropping the target database
            exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1;", tpl_name)
            if not exists:
                raise FileNotFoundError(
                    f"Template database '{tpl_name}' does not exist. Cannot clone."
                )

            # Ensure pre-existing test template DB (`enterprisesim_seed`) has W2 `invoices.version`
            if tpl_name not in ("enterprisesim", "production_db", "postgres", "template0", "template1"):
                tpl_dsn = admin_url.rsplit("/", 1)[0] + f"/{tpl_name}"
                tpl_conn = await asyncpg.connect(tpl_dsn)
                try:
                    await cls._ensure_w2_invoice_version(tpl_conn)
                    await cls._ensure_w3_warehouse_transfers(tpl_conn)
                    await cls._ensure_w4_itops_config_iam(tpl_conn)
                    await cls._ensure_w5_engineering_deployments_outbox(tpl_conn)
                finally:
                    await tpl_conn.close()

            # 2. Terminate existing connections gracefully on both target and template
            await cls.terminate_test_connections(admin_url, target_db)
            await cls.terminate_test_connections(admin_url, tpl_name)

            # 3. Drop target database with FORCE to ensure termination of reconnecting pools
            await conn.execute(f"DROP DATABASE IF EXISTS {target_db} WITH (FORCE);")

            # 4. Recreate target database from template
            await conn.execute(f"CREATE DATABASE {target_db} WITH TEMPLATE {tpl_name};")
        finally:
            await conn.close()

    @classmethod
    async def truncate_transactional_data(
        cls,
        test_db_url: str | None = None,
        tables: list[str] | None = None,
    ) -> None:
        """Truncate transactional tables and reset sequences in ~15-25ms."""
        db_url = test_db_url or config.test_db_url
        target_tables = tables or TRANSACTIONAL_TABLES

        conn = await asyncpg.connect(db_url)
        try:
            await cls._ensure_w2_invoice_version(conn)
            await cls._ensure_w3_warehouse_transfers(conn)
            await cls._ensure_w4_itops_config_iam(conn)
            await cls._ensure_w5_engineering_deployments_outbox(conn)
            # Query existing tables to prevent errors if some tables do not exist yet
            existing_tables = await conn.fetch(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public' AND table_type = 'BASE TABLE';
                """
            )
            existing_set = {r["table_name"] for r in existing_tables}
            to_truncate = sorted(t for t in target_tables if t in existing_set)

            if to_truncate:
                table_list = ", ".join(to_truncate)
                for attempt in range(3):
                    try:
                        await conn.execute(f"TRUNCATE TABLE {table_list} RESTART IDENTITY CASCADE;")
                        break
                    except asyncpg.exceptions.DeadlockDetectedError:
                        if attempt == 2:
                            raise
                        import asyncio

                        await asyncio.sleep(0.05 * (attempt + 1))
        finally:
            await conn.close()

    @classmethod
    async def reset(cls, mode: str = "truncate") -> None:
        """Execute reset based on mode ('truncate' or 'template')."""
        if mode == "template":
            await cls.clone_from_template()
        else:
            await cls.truncate_transactional_data()
