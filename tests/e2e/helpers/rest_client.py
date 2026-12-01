"""
Async REST Client Fixture Wrapper with Request Tracing and Observability.

Provides an instrumented HTTP client for EnterpriseSim E2E testing with automatic
trace/request header injection, failure simulation headers, in-memory exchange history,
and detailed diagnostic formatting on assertion failure.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class RecordedExchange:
    """Detailed record of an HTTP exchange for post-mortem diagnostics."""

    request_id: str
    trace_id: str
    method: str
    url: str
    request_headers: dict[str, str]
    request_payload: Any | None
    timestamp_sent: float
    status_code: int
    response_headers: dict[str, str]
    response_payload: Any | None
    duration_ms: float

    def format_diagnostic(self) -> str:
        """Format the exchange as a human-readable diagnostic string."""
        lines = [
            f"=== HTTP Exchange: {self.method} {self.url} (Status: {self.status_code}) ===",
            f"Trace ID:   {self.trace_id}",
            f"Request ID: {self.request_id}",
            f"Duration:   {self.duration_ms:.2f} ms",
            "--- Request Headers ---",
            json.dumps(dict(self.request_headers), indent=2),
        ]
        if self.request_payload is not None:
            lines.extend(
                [
                    "--- Request Body ---",
                    json.dumps(self.request_payload, indent=2, default=str),
                ]
            )
        lines.extend(
            [
                "--- Response Headers ---",
                json.dumps(dict(self.response_headers), indent=2),
                "--- Response Body ---",
                (
                    json.dumps(self.response_payload, indent=2, default=str)
                    if isinstance(self.response_payload, (dict, list))
                    else str(self.response_payload)
                ),
                "============================================================",
            ]
        )
        return "\n".join(lines)


class E2ERestClient:
    """Async HTTP client wrapper providing tracing, recording, and assertions."""

    def __init__(
        self,
        base_url: str,
        default_headers: dict[str, str] | None = None,
        timeout: float = 15.0,
        trace_id: str | None = None,
        actor_id: str = "e2e-agent-001",
        actor_role: str = "AGENT",
    ):
        self.base_url = base_url.rstrip("/")
        self.trace_id = trace_id or str(uuid.uuid4())
        self.actor_id = actor_id
        self.actor_role = actor_role
        self.timeout = timeout
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)

        # In-memory ASGITransport fallback if configured REST server is not listening
        import os as _os
        import socket
        from urllib.parse import urlparse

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
            probe_port = parsed.port or 8000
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
                        and _doc.get("info", {}).get("title") == "EnterpriseSim REST API"
                    )
            except Exception:
                connected = False

        if not connected:
            try:
                from enterprisesim.api.rest import app as rest_app
                self.client = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=rest_app),
                    base_url=self.base_url,
                    timeout=self.timeout,
                )
            except ImportError:
                pass
        self.default_headers = default_headers or {}
        self.recorded_exchanges: list[RecordedExchange] = []
        self._request_counter = 0

    async def __aenter__(self) -> E2ERestClient:
        await self.client.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.client.__aexit__(exc_type, exc_val, exc_tb)

    async def aclose(self) -> None:
        """Close the underlying HTTP client transport."""
        await self.client.aclose()

    def set_trace_id(self, trace_id: str) -> None:
        """Update active scenario trace ID."""
        self.trace_id = trace_id

    def set_actor(self, actor_id: str, actor_role: str) -> None:
        """Update actor credentials."""
        self.actor_id = actor_id
        self.actor_role = actor_role

    def _build_headers(
        self,
        extra_headers: dict[str, str] | None = None,
        idempotency_key: str | None = None,
        scenario_id: str | None = None,
        checkpoint: str | None = None,
    ) -> dict[str, str]:
        """Construct full request headers with tracing and correlation metadata."""
        self._request_counter += 1
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Trace-ID": self.trace_id,
            "X-Request-ID": str(uuid.uuid4()),
            "X-Request-Seq": str(self._request_counter),
            "X-Actor-ID": self.actor_id,
            "X-Actor-Role": self.actor_role,
            **self.default_headers,
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if scenario_id:
            headers["X-Simulate-Scenario"] = scenario_id
        if checkpoint:
            headers["X-Interception-Checkpoint"] = checkpoint
        if extra_headers:
            headers.update(extra_headers)
        return headers

    async def request(
        self,
        method: str,
        path: str,
        json_data: Any | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        idempotency_key: str | None = None,
        scenario_id: str | None = None,
        checkpoint: str | None = None,
        **kwargs,
    ) -> httpx.Response:
        """Execute HTTP request with full tracing and record capturing."""
        req_headers = self._build_headers(
            extra_headers=headers,
            idempotency_key=idempotency_key,
            scenario_id=scenario_id,
            checkpoint=checkpoint,
        )
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        start_time = time.perf_counter()
        timestamp_sent = time.time()

        try:
            response = await self.client.request(
                method=method,
                url=url,
                json=json_data,
                params=params,
                headers=req_headers,
                **kwargs,
            )
            duration_ms = (time.perf_counter() - start_time) * 1000.0

            try:
                resp_payload = response.json()
            except Exception:
                resp_payload = response.text

            exchange = RecordedExchange(
                request_id=req_headers.get("X-Request-ID", ""),
                trace_id=req_headers.get("X-Trace-ID", ""),
                method=method.upper(),
                url=str(response.url),
                request_headers=req_headers,
                request_payload=json_data,
                timestamp_sent=timestamp_sent,
                status_code=response.status_code,
                response_headers=dict(response.headers),
                response_payload=resp_payload,
                duration_ms=duration_ms,
            )
            self.recorded_exchanges.append(exchange)
            return response

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            exchange = RecordedExchange(
                request_id=req_headers.get("X-Request-ID", ""),
                trace_id=req_headers.get("X-Trace-ID", ""),
                method=method.upper(),
                url=url,
                request_headers=req_headers,
                request_payload=json_data,
                timestamp_sent=timestamp_sent,
                status_code=-1,
                response_headers={},
                response_payload={"error": str(e), "type": type(e).__name__},
                duration_ms=duration_ms,
            )
            self.recorded_exchanges.append(exchange)
            raise

    async def get(self, path: str, **kwargs) -> httpx.Response:
        """Execute GET request."""
        return await self.request("GET", path, **kwargs)

    async def post(self, path: str, json_data: Any | None = None, **kwargs) -> httpx.Response:
        """Execute POST request."""
        return await self.request("POST", path, json_data=json_data, **kwargs)

    async def put(self, path: str, json_data: Any | None = None, **kwargs) -> httpx.Response:
        """Execute PUT request."""
        return await self.request("PUT", path, json_data=json_data, **kwargs)

    async def patch(self, path: str, json_data: Any | None = None, **kwargs) -> httpx.Response:
        """Execute PATCH request."""
        return await self.request("PATCH", path, json_data=json_data, **kwargs)

    async def delete(self, path: str, **kwargs) -> httpx.Response:
        """Execute DELETE request."""
        return await self.request("DELETE", path, **kwargs)

    @property
    def last_exchange(self) -> RecordedExchange | None:
        """Return the most recently executed exchange."""
        return self.recorded_exchanges[-1] if self.recorded_exchanges else None

    def dump_history(self) -> str:
        """Dump the entire history of HTTP exchanges executed by this client."""
        return "\n\n".join(e.format_diagnostic() for e in self.recorded_exchanges)

    def assert_status(self, response: httpx.Response, expected_status: int) -> None:
        """Assert HTTP response status with rich diagnostic output on failure."""
        if response.status_code != expected_status:
            diagnostic = (
                self.last_exchange.format_diagnostic()
                if self.last_exchange
                else "No exchange captured"
            )
            raise AssertionError(
                f"Expected HTTP {expected_status}, but got HTTP {response.status_code}.\n"
                f"Diagnostic details:\n{diagnostic}"
            )

    def assert_error_code(
        self, response: httpx.Response, expected_code: str, expected_status: int = 400
    ) -> None:
        """Assert that an error response contains expected business error code."""
        self.assert_status(response, expected_status)
        try:
            data = response.json()
        except Exception as err:
            raise AssertionError(
                f"Expected JSON response with error_code '{expected_code}', but body was not JSON: {response.text}"
            ) from err
        actual_code = (
            data.get("error_code")
            or (
                data.get("detail", {}).get("error_code")
                if isinstance(data.get("detail"), dict)
                else None
            )
            or data.get("detail")
        )
        assert actual_code == expected_code or expected_code in str(actual_code), (
            f"Expected error code '{expected_code}', got '{actual_code}' in body: {data}"
        )
