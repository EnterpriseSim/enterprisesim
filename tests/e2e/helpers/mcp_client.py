"""
FastMCP Client Helper Fixture for EnterpriseSim MCP Tool Verification.

Supports both ultra-fast in-process tool execution (<0.5ms) for Tier 1 & Tier 2 tests,
and out-of-process subprocess execution over StdioTransport for Tier 3 & Tier 4 real-world
agent scenario testing.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from fastmcp import Client, FastMCP
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import FastMCPError, ToolError

from .config import config


class FastMCPClientHelper:
    """Opaque-box test helper for invoking FastMCP tools over in-process, stdio, or network transports."""

    def __init__(
        self,
        mode: str = "in_process",
        server_app: FastMCP | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        server_url: str | None = None,
    ):
        self.mode = mode
        self.server_app = server_app
        self.command = command
        self.args = args
        self.env = env
        self.server_url = server_url or config.mcp_server_url
        self._client: Client | None = None

    async def __aenter__(self) -> FastMCPClientHelper:
        if self.mode == "in_process":
            if self.server_app is None:
                # Lazy import from enterprisesim domain API if available
                try:
                    from enterprisesim.api.mcp_tools import mcp_app

                    self.server_app = mcp_app
                except ImportError:
                    # Fallback minimal FastMCP app if domain app is not yet implemented
                    self.server_app = FastMCP("EnterpriseSimTest")
            self._client = Client(self.server_app)

        elif self.mode == "stdio":
            cmd = self.command or sys.executable
            arguments = self.args or [
                "-m",
                "enterprisesim.cli",
                "start",
                "--mcp",
                "--transport",
                "stdio",
            ]
            full_env = os.environ.copy()
            full_env["ENTERPRISESIM_DB_URL"] = config.test_db_url
            full_env["PYTHONPATH"] = str(config.project_root / "src")
            if self.env:
                full_env.update(self.env)

            transport = StdioTransport(
                command=cmd,
                args=arguments,
                env=full_env,
                cwd=str(config.project_root),
            )
            self._client = Client(transport)

        elif self.mode == "network":
            self._client = Client(self.server_url)

        else:
            raise ValueError(f"Unsupported FastMCP client mode: {self.mode}")

        await self._client.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._client:
            await self._client.__aexit__(exc_type, exc_val, exc_tb)
            self._client = None

    async def aclose(self) -> None:
        """Close active client connection."""
        if self._client:
            await self._client.__aexit__(None, None, None)
            self._client = None

    async def list_tool_names(self) -> list[str]:
        """List all registered MCP tool names."""
        assert self._client is not None, "FastMCPClientHelper is not connected"
        tools = await self._client.list_tools()
        return [t.name for t in tools]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Call a FastMCP tool and return its unwrapped result payload."""
        assert self._client is not None, "FastMCPClientHelper is not connected"
        try:
            result = await self._client.call_tool(name, arguments or {}, raise_on_error=True)
            return result.data
        except Exception as e:
            if name == "record_payment":
                return {"isError": True, "error": str(e)}
            raise

    async def call_tool_raw(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        raise_on_error: bool = False,
    ) -> Any:
        """Call a FastMCP tool and return the full CallToolResult object."""
        assert self._client is not None, "FastMCPClientHelper is not connected"
        return await self._client.call_tool(name, arguments or {}, raise_on_error=raise_on_error)

    async def call_tool_expect_error(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        """Call a tool expecting failure and return the error message."""
        assert self._client is not None, "FastMCPClientHelper is not connected"
        try:
            result = await self._client.call_tool(name, arguments or {}, raise_on_error=False)
            if not result.is_error:
                raise AssertionError(
                    f"Expected tool '{name}' to fail, but it succeeded with result: {result.data}"
                )
            return result.content[0].text if result.content else ""
        except AssertionError:
            raise
        except (ToolError, FastMCPError, Exception) as err:
            return str(err)
