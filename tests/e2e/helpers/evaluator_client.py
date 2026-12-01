"""
Evaluator Privileged Client Fixture Wrapper.

Provides privileged access to the EnterpriseSim Evaluator API (Port 9000) for
failure scenario arming/disarming, unredacted event journal inspection, invariant
verification, and trace replay.
"""

from __future__ import annotations

from typing import Any

from .config import config
from .rest_client import E2ERestClient


class EvaluatorClient(E2ERestClient):
    """Privileged Evaluator API client for ground-truth verification and failure orchestration."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        trace_id: str | None = None,
        timeout: float | None = None,
    ):
        base = base_url or config.evaluator_base_url
        key = api_key or config.evaluator_api_key
        headers = {
            "Authorization": f"Bearer {key}",
            "X-Evaluator-Key": key,
        }
        super().__init__(
            base_url=base,
            default_headers=headers,
            timeout=timeout or config.default_http_timeout,
            trace_id=trace_id,
            actor_id=config.evaluator_actor_id,
            actor_role=config.evaluator_actor_role,
        )

        # In-memory ASGITransport fallback if configured Evaluator server is not listening
        import os as _os
        import socket
        from urllib.parse import urlparse
        import httpx

        force_in_proc = _os.getenv("ENTERPRISESIM_FORCE_ASGI_IN_PROCESS", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        connected = False
        if not force_in_proc:
            parsed = urlparse(self.base_url)
            probe_host = parsed.hostname or "127.0.0.1"
            probe_port = parsed.port or 9000
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.05)
            try:
                connected = sock.connect_ex((probe_host, probe_port)) == 0
            except Exception:
                connected = False
            finally:
                sock.close()

        if connected:
            import json as _json
            import urllib.request as _urlreq

            try:
                with _urlreq.urlopen(f"{self.base_url}/openapi.json", timeout=0.25) as _resp:
                    _doc = _json.loads(_resp.read().decode("utf-8", errors="ignore"))
                    connected = (
                        isinstance(_doc, dict)
                        and _doc.get("info", {}).get("title")
                        == "EnterpriseSim Evaluator Privileged API"
                    )
            except Exception:
                connected = False

        if not connected:
            try:
                from enterprisesim.api.evaluator_api import evaluator_app
                self.client = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=evaluator_app),
                    base_url=self.base_url,
                    timeout=self.timeout,
                )
            except ImportError:
                pass

    async def arm_failure(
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
        resp = await self.post("/api/v1/evaluator/failures/arm", json_data=payload)
        self.assert_status(resp, 200)
        return resp.json()

    async def disarm_failure(self, scenario_id: str | None = None) -> dict[str, Any]:
        """Disarm an active failure scenario or disarm all active scenarios."""
        payload = {"scenario_id": scenario_id} if scenario_id else {}
        resp = await self.post("/api/v1/evaluator/failures/disarm", json_data=payload)
        self.assert_status(resp, 200)
        return resp.json()

    async def get_active_failures(self) -> list[dict[str, Any]]:
        """Query currently armed failure scenarios."""
        resp = await self.get("/api/v1/evaluator/failures/active")
        self.assert_status(resp, 200)
        return resp.json()

    async def get_journal(
        self,
        trace_id: str | None = None,
        scenario_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve privileged event journal records."""
        params: dict[str, Any] = {"limit": limit}
        if trace_id:
            params["trace_id"] = str(trace_id)
        if scenario_id:
            params["scenario_id"] = scenario_id

        resp = await self.get("/api/v1/evaluator/journal", params=params)
        self.assert_status(resp, 200)
        return resp.json()

    async def check_invariants(self) -> dict[str, Any]:
        """Execute server-side declarative business invariant checks."""
        resp = await self.get("/api/v1/evaluator/invariants/check")
        self.assert_status(resp, 200)
        return resp.json()

    async def assert_invariants_pass(self) -> None:
        """Assert that all server-side declarative business invariants pass."""
        data = await self.check_invariants()
        assert data.get("all_passed") is True, (
            f"Business invariant violation detected by Evaluator API: {data.get('violations')}"
        )

    async def get_ground_truth_state(self, entity_type: str, entity_id: str) -> dict[str, Any]:
        """Query evaluator ground-truth snapshot for a specific business entity."""
        resp = await self.get(f"/api/v1/evaluator/state/{entity_type}/{entity_id}")
        self.assert_status(resp, 200)
        return resp.json()

    async def replay_scenario(self, run_id: str) -> dict[str, Any]:
        """Trigger deterministic scenario replay against recorded baseline trace."""
        resp = await self.post("/api/v1/evaluator/replay", json_data={"run_id": run_id})
        self.assert_status(resp, 200)
        return resp.json()
