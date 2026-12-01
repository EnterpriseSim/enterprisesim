"""
Failure Scenario Injection Harness for E2E Testing.

Provides an asynchronous context manager and helper methods to arm deterministic
failure scenarios via the Evaluator API, verify agent-visible faults, query the
monotonic ground-truth journal, and assert invariant preservation.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from .config import config
from .db_inspector import DBInspector


class FailureScenarioHarness:
    """Controls the Evaluator failure injection interceptor and validates journal records."""

    def __init__(
        self,
        evaluator_base_url: str | None = None,
        api_key: str | None = None,
        db_inspector: DBInspector | None = None,
    ):
        self.evaluator_url = (evaluator_base_url or config.evaluator_base_url).rstrip("/")
        self.api_key = api_key or config.evaluator_api_key
        self.db = db_inspector or DBInspector()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "X-Evaluator-Key": self.api_key,
            "Content-Type": "application/json",
        }

    def _get_client(self) -> httpx.AsyncClient:
        import socket
        from urllib.parse import urlparse

        parsed = urlparse(self.evaluator_url)
        probe_host = parsed.hostname or "127.0.0.1"
        probe_port = parsed.port or 9000
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.05)
        try:
            connected = (sock.connect_ex((probe_host, probe_port)) == 0)
        except Exception:
            connected = False
        finally:
            sock.close()

        if not connected:
            from enterprisesim.api.evaluator_api import evaluator_app
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=evaluator_app),
                base_url=self.evaluator_url,
            )
        return httpx.AsyncClient(base_url=self.evaluator_url)

    async def arm_scenario(
        self,
        scenario_id: str,
        checkpoint: str = "PRE_RESPONSE",
        target_entity: str | None = None,
        active_rounds: int = 1,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Arm a failure scenario via the Privileged Evaluator API."""
        payload = {
            "scenario_id": scenario_id,
            "checkpoint": checkpoint,
            "target_entity": target_entity,
            "active_rounds": active_rounds,
            "parameters": params or {},
        }
        async with self._get_client() as client:
            resp = await client.post(
                "/api/v1/evaluator/failures/arm",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    async def disarm_scenario(self, scenario_id: str | None = None) -> dict[str, Any]:
        """Disarm an active failure scenario or disarm all active scenarios."""
        async with self._get_client() as client:
            resp = await client.post(
                "/api/v1/evaluator/failures/disarm",
                json={"scenario_id": scenario_id} if scenario_id else {},
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    @contextlib.asynccontextmanager
    async def armed(
        self,
        scenario_id: str,
        checkpoint: str = "PRE_RESPONSE",
        target_entity: str | None = None,
        active_rounds: int = 1,
        params: dict[str, Any] | None = None,
    ) -> AsyncGenerator[FailureScenarioHarness, None]:
        """Context manager to reliably arm and disarm failure scenarios around test actions."""
        await self.arm_scenario(
            scenario_id=scenario_id,
            checkpoint=checkpoint,
            target_entity=target_entity,
            active_rounds=active_rounds,
            params=params,
        )
        try:
            yield self
        finally:
            await self.disarm_scenario(scenario_id)

    async def get_journal_events(
        self,
        trace_id: str | None = None,
        scenario_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve committed records from evaluator_event_journal via db_inspector."""
        if not self.db.pool:
            await self.db.connect()
        return await self.db.get_journal_events(
            scenario_id=scenario_id, trace_id=trace_id, limit=limit
        )

    async def assert_invariants_pass(self) -> None:
        """Assert all business invariants pass via direct database inspection."""
        if not self.db.pool:
            await self.db.connect()
        await self.db.assert_all_invariants_pass()
