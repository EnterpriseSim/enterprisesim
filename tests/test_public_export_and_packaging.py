"""
Regression tests for public-safe packaging, password-authenticated PostgreSQL init,
and clean public export hygiene gating.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy.engine import make_url

from enterprisesim.core.database import init_db

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
async def test_init_db_preserves_password_when_deriving_admin_url() -> None:
    """Regression test: SQLAlchemy 2.x str(engine.url) masks passwords with '***', breaking Docker PG16."""
    captured_admin_urls: list[str] = []

    class _StopAfterEnsure(RuntimeError):
        pass

    class _DummyEngine:
        url = make_url("postgresql+asyncpg://enterprisesim:secret_pass_123@postgres:5432/enterprisesim_stage")

    async def _fake_ensure(db_name: str, *, admin_url: str) -> bool:
        captured_admin_urls.append(admin_url)
        raise _StopAfterEnsure()

    with patch("enterprisesim.core.database.ensure_database_exists", side_effect=_fake_ensure):
        with pytest.raises(_StopAfterEnsure):
            await init_db(drop_existing=False, engine=_DummyEngine(), create_database_if_missing=True)

    assert len(captured_admin_urls) == 1
    assert "secret_pass_123" in captured_admin_urls[0]
    assert "***" not in captured_admin_urls[0]


def test_public_export_pipeline_excludes_protected_yamls_and_gates_code_and_license(
    tmp_path: Path,
) -> None:
    scripts_dir = str(REPO_ROOT / "scripts")
    sys.path.insert(0, scripts_dir)
    try:
        mod = importlib.import_module("export_public_release")
        staged = tmp_path / "public_stage"
        mod.stage_public_export(REPO_ROOT, staged)
        report = mod.audit_staged_export(staged, REPO_ROOT)

        assert report["dev_public_yaml_count"] == 26
        assert report["protected_yaml_present"] is False
        assert report["research_dir_present"] is False
        assert report["secret_hits"] == 0
        assert report["private_host_path_hits"] == 0
        assert report["ast_isolation_hits"] == 0
        assert report["rl_core_trainer_dep_hits"] == 0
        assert report["blocking_issues"] == []
        # Fail-closed until protected Python handlers are extracted into private eval plugin
        assert report["ready_for_public_push"] is False
        assert report["protected_python_handler_file_count"] > 0
        assert report["license_file_present"] is True
        assert report["declared_pyproject_license"] == {"text": "Apache-2.0"}
        assert report["license_ready_for_public"] is True
    finally:
        sys.path.remove(scripts_dir)
