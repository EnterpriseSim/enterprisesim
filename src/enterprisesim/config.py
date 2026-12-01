"""
EnterpriseSim Configuration Settings.
Loads environment variables and provides centralized application defaults.
"""

import getpass
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_pg_user() -> str:
    return os.environ.get("PGUSER") or os.environ.get("ENTERPRISESIM_PG_USER") or getpass.getuser()


class Settings(BaseSettings):
    """Application configuration settings."""

    # Project Information
    APP_NAME: str = "EnterpriseSim"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field(default="development", description="development | test | production")
    DEBUG: bool = False

    # PostgreSQL Database Settings
    DATABASE_URL: str = Field(
        default_factory=lambda: f"postgresql+asyncpg://{_default_pg_user()}@localhost:5432/enterprisesim",
        description="Primary async PostgreSQL connection string",
    )
    TEST_DATABASE_URL: str = Field(
        default_factory=lambda: f"postgresql+asyncpg://{_default_pg_user()}@localhost:5432/enterprisesim_test",
        description="Automated testing async PostgreSQL connection string",
    )
    ADMIN_DATABASE_URL: str = Field(
        default_factory=lambda: f"postgresql+asyncpg://{_default_pg_user()}@localhost:5432/postgres",
        description="Administrative async PostgreSQL connection string for DDL/cloning",
    )
    DEFAULT_TEMPLATE_DB: str = Field(
        default="enterprisesim_seed",
        description="Default template database name for fast reset",
    )

    # Connection Pool Settings
    DB_POOL_SIZE: int = Field(default=10, description="Base asyncpg connection pool size")
    DB_MAX_OVERFLOW: int = Field(default=20, description="Max overflow connections allowed")
    DB_POOL_TIMEOUT: float = Field(
        default=30.0, description="Seconds to wait before timing out on pool checkout"
    )
    DB_POOL_RECYCLE: int = Field(
        default=1800, description="Seconds after which connections are recycled"
    )
    DB_POOL_PRE_PING: bool = Field(
        default=True, description="Verify connection liveness before checkout"
    )
    DB_ECHO: bool = Field(default=False, description="Log generated SQL queries to stdout")

    # API and Interface Settings
    REST_HOST: str = "0.0.0.0"
    REST_PORT: int = 8000
    MCP_PORT: int = 8001
    EVALUATOR_PORT: int = 9000

    # Benchmark Mode Settings
    BENCHMARK_MODE: bool = Field(
        default=False,
        description=(
            "When True, enforces strict benchmark-mode response boundary: strips simulator "
            "ground-truth headers, normalizes ambiguous transport fault responses/latency, "
            "blocks client-supplied fault/evaluator headers, and namespaces trace identifiers."
        ),
    )
    BENCHMARK_MIN_FAULT_LATENCY_MS: float = Field(
        default=45.0,
        description="Minimum response latency floor (ms) for ambiguous transport faults in benchmark mode.",
    )
    BENCHMARK_EPISODE_ID: str = Field(
        default="default-episode",
        description="Active episode namespace used for deterministic client trace ID namespacing.",
    )
    BENCHMARK_POLICY_VERSION: str = Field(
        default="v0.9",
        description=(
            "Benchmark policy version ('v0.8' reproduces frozen v0.8.0 IT01 domain/invariant behavior; "
            "'v0.9' enforces remediated IT01 incident/maintenance preconditions and INV-OPS-001)."
        ),
    )

    # Lowercase property aliases for flexible access
    @property
    def database_url(self) -> str:
        return self.DATABASE_URL

    @property
    def test_database_url(self) -> str:
        return self.TEST_DATABASE_URL

    @property
    def admin_database_url(self) -> str:
        return self.ADMIN_DATABASE_URL

    @property
    def template_database_name(self) -> str:
        return self.DEFAULT_TEMPLATE_DB

    @property
    def app_env(self) -> str:
        return self.ENVIRONMENT

    @property
    def rest_port(self) -> int:
        return self.REST_PORT

    @property
    def mcp_port(self) -> int:
        return self.MCP_PORT

    @property
    def evaluator_port(self) -> int:
        return self.EVALUATOR_PORT

    model_config = SettingsConfigDict(
        env_prefix="ENTERPRISESIM_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton application settings."""
    return Settings()


# Singleton instance for direct import
settings: Settings = get_settings()

# Runtime benchmark-mode overrides (process-level and task-scoped ContextVar)
_benchmark_mode_override: bool | None = None
_benchmark_mode_ctx: ContextVar[bool | None] = ContextVar("benchmark_mode_ctx", default=None)
_benchmark_episode_override: str | None = None
_benchmark_episode_ctx: ContextVar[str | None] = ContextVar("benchmark_episode_ctx", default=None)
_benchmark_policy_version_override: str | None = None
_benchmark_policy_version_ctx: ContextVar[str | None] = ContextVar(
    "benchmark_policy_version_ctx", default=None
)

SUPPORTED_BENCHMARK_POLICY_VERSIONS: frozenset[str] = frozenset({"v0.8", "v0.9", "v1.0"})


def _normalize_policy_version(version: str) -> str:
    norm = str(version or "").strip().lower()
    if norm in ("0.8", "v0.8", "v0.8.0"):
        return "v0.8"
    if norm in ("0.9", "v0.9", "v0.9.0"):
        return "v0.9"
    if norm in ("1.0", "v1.0", "v1.0.0"):
        return "v1.0"
    raise ValueError(
        f"Unsupported benchmark policy version '{version}': expected one of {sorted(SUPPORTED_BENCHMARK_POLICY_VERSIONS)}"
    )


def get_benchmark_policy_version() -> str:
    """Return active benchmark policy enforcement version ('v0.8' or 'v0.9')."""
    ctx_val = _benchmark_policy_version_ctx.get()
    if ctx_val is not None:
        return ctx_val
    if _benchmark_policy_version_override is not None:
        return _benchmark_policy_version_override
    env_val = os.getenv("ENTERPRISESIM_BENCHMARK_POLICY_VERSION")
    if env_val is not None and env_val.strip():
        return _normalize_policy_version(env_val)
    return _normalize_policy_version(get_settings().BENCHMARK_POLICY_VERSION)


def set_benchmark_policy_version(version: str | None) -> None:
    """Set or clear process-wide benchmark policy version override."""
    global _benchmark_policy_version_override
    _benchmark_policy_version_override = (
        _normalize_policy_version(version) if version is not None else None
    )


@contextmanager
def benchmark_policy_version_context(version: str = "v0.9") -> Iterator[str]:
    """Context manager scoping benchmark policy enforcement version ('v0.8' | 'v0.9')."""
    norm = _normalize_policy_version(version)
    tok = _benchmark_policy_version_ctx.set(norm)
    try:
        yield norm
    finally:
        _benchmark_policy_version_ctx.reset(tok)


def is_benchmark_mode() -> bool:
    """Return True when strict benchmark-mode boundary is active."""
    ctx_val = _benchmark_mode_ctx.get()
    if ctx_val is not None:
        return ctx_val
    if _benchmark_mode_override is not None:
        return _benchmark_mode_override
    env_val = os.getenv("ENTERPRISESIM_BENCHMARK_MODE")
    if env_val is not None:
        return env_val.strip().lower() in ("1", "true", "yes", "on")
    return get_settings().BENCHMARK_MODE


def set_benchmark_mode(enabled: bool | None) -> None:
    """Set or clear process-wide benchmark mode override."""
    global _benchmark_mode_override
    _benchmark_mode_override = enabled


def get_benchmark_episode_id() -> str:
    """Return active benchmark episode identifier for trace namespacing."""
    ctx_val = _benchmark_episode_ctx.get()
    if ctx_val:
        return ctx_val
    if _benchmark_episode_override:
        return _benchmark_episode_override
    return os.getenv("ENTERPRISESIM_BENCHMARK_EPISODE_ID", get_settings().BENCHMARK_EPISODE_ID)


def set_benchmark_episode_id(episode_id: str | None) -> None:
    """Set or clear process-wide benchmark episode identifier."""
    global _benchmark_episode_override
    _benchmark_episode_override = episode_id


@contextmanager
def benchmark_mode_context(enabled: bool = True, episode_id: str | None = None) -> Iterator[None]:
    """Context manager enabling or disabling benchmark mode within an execution scope."""
    tok_mode = _benchmark_mode_ctx.set(enabled)
    tok_ep = _benchmark_episode_ctx.set(episode_id) if episode_id is not None else None
    try:
        yield
    finally:
        _benchmark_mode_ctx.reset(tok_mode)
        if tok_ep is not None:
            _benchmark_episode_ctx.reset(tok_ep)

