"""
E2E Test Configuration and Environment Settings.

Provides centralized configuration for EnterpriseSim E2E test execution across
network endpoints, database connections, authentication credentials, and timeouts.
"""

from __future__ import annotations

import getpass
import os
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.engine import make_url


def _resolve_e2e_dsn(explicit_env: str, fallback_env: str, default_db: str) -> str:
    explicit = os.getenv(explicit_env)
    if explicit:
        return explicit.replace("postgresql+asyncpg://", "postgresql://")
    base = os.getenv(fallback_env) or os.getenv("ENTERPRISESIM_DATABASE_URL")
    if base:
        u = make_url(base.replace("postgresql+asyncpg://", "postgresql://"))
        return u.set(database=default_db).render_as_string(hide_password=False)
    pg_user = os.getenv("PGUSER") or os.getenv("ENTERPRISESIM_PG_USER") or getpass.getuser()
    return f"postgresql://{pg_user}@localhost:5432/{default_db}"


@dataclass(frozen=True)
class E2EConfig:
    """Central configuration for EnterpriseSim E2E test execution."""

    # Network Endpoints
    rest_base_url: str = os.getenv("ENTERPRISESIM_REST_URL", "http://127.0.0.1:8000")
    evaluator_base_url: str = os.getenv("ENTERPRISESIM_EVALUATOR_URL", "http://127.0.0.1:9000")
    mcp_server_url: str = os.getenv("ENTERPRISESIM_MCP_URL", "http://127.0.0.1:8001/sse")

    # Database Configuration
    test_db_url: str = _resolve_e2e_dsn(
        "ENTERPRISESIM_TEST_DB_URL",
        "ENTERPRISESIM_TEST_DATABASE_URL",
        "enterprisesim_test",
    )
    admin_db_url: str = _resolve_e2e_dsn(
        "ENTERPRISESIM_ADMIN_DB_URL",
        "ENTERPRISESIM_ADMIN_DATABASE_URL",
        "postgres",
    )
    template_db_name: str = os.getenv("ENTERPRISESIM_TEMPLATE_DB", "enterprisesim_seed")
    test_db_name: str = os.getenv("ENTERPRISESIM_DB_NAME", "enterprisesim_test")

    # Security & Identities
    evaluator_api_key: str = os.getenv("ENTERPRISESIM_EVALUATOR_KEY", "eval-super-secret-key-2026")
    default_actor_id: str = "e2e-agent-001"
    default_actor_role: str = "AGENT"
    evaluator_actor_id: str = "evaluator-system"
    evaluator_actor_role: str = "EVALUATOR"

    # Timeouts & Limits
    default_http_timeout: float = float(os.getenv("ENTERPRISESIM_HTTP_TIMEOUT", "15.0"))
    default_cli_timeout: float = float(os.getenv("ENTERPRISESIM_CLI_TIMEOUT", "30.0"))
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10

    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent.parent.parent


config = E2EConfig()
