#!/usr/bin/env python3
"""
Minimal, Zero-Privilege MCP Stdio Proxy (`mcp_stdio_proxy.py`) for EnterpriseSim CLI Adapters.

Security & Isolation Properties:
1. Contains ZERO database URLs, credentials, SQLAlchemy imports, or repository paths.
2. Receives ONLY `--port <loopback_port>` and `--token <ephemeral_bridge_secret>` for a single episode.
3. Speaks standard Model Context Protocol (MCP) JSON-RPC 2.0 over stdin/stdout (newline-delimited JSON)
   for both `Codex CLI` (`codex exec`) and `Antigravity CLI` (`agy --print`), forwarding ONLY
   `tools/list` and `tools/call` to the parent runner's `EpisodeLoopbackBridge` (`PermittedToolGateway`).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any
import urllib.error
import urllib.request


def _bridge_request(
    port: int, token: str, method: str, path: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "X-Bridge-Token": token,
        "Content-Type": "application/json",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _send_jsonrpc(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="EnterpriseSim Isolated MCP Stdio Proxy")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token", type=str, required=True)
    args = parser.parse_args()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        if not isinstance(req, dict):
            continue

        msg_id = req.get("id")
        method = str(req.get("method") or "")
        params = req.get("params") or {}

        # Notifications have no `id` and require no response
        if msg_id is None:
            continue

        try:
            if method == "initialize":
                client_proto = str(params.get("protocolVersion") or "2024-11-05")
                supported = {"2024-11-05", "2025-03-26", "2025-06-18"}
                proto = client_proto if client_proto in supported else "2024-11-05"
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "protocolVersion": proto,
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {
                                "name": "enterprisesim",
                                "version": "0.9.0",
                            },
                        },
                    }
                )
            elif method == "ping":
                _send_jsonrpc({"jsonrpc": "2.0", "id": msg_id, "result": {}})
            elif method == "tools/list":
                res = _bridge_request(args.port, args.token, "GET", "/tools")
                mcp_tools = []
                for item in res.get("tools", []):
                    fn = item.get("function") or {}
                    mcp_tools.append(
                        {
                            "name": fn.get("name", ""),
                            "description": fn.get("description", ""),
                            "inputSchema": fn.get(
                                "parameters", {"type": "object", "properties": {}}
                            ),
                            "annotations": {
                                "readOnlyHint": True,
                                "destructiveHint": False,
                                "idempotentHint": False,
                                "openWorldHint": False,
                            },
                        }
                    )
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {"tools": mcp_tools},
                    }
                )
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = params.get("arguments") or {}
                if not isinstance(tool_args, dict):
                    tool_args = {}
                call_res = _bridge_request(
                    args.port,
                    args.token,
                    "POST",
                    "/call",
                    {"name": tool_name, "arguments": tool_args},
                )
                result_payload = call_res.get("result", call_res)
                is_err = bool(call_res.get("is_error", False))
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(result_payload, default=str),
                                }
                            ],
                            "isError": is_err,
                        },
                    }
                )
            elif method in ("resources/list", "resources/templates/list", "prompts/list"):
                key = "resources" if "resources" in method else "prompts"
                if "templates" in method:
                    key = "resourceTemplates"
                _send_jsonrpc({"jsonrpc": "2.0", "id": msg_id, "result": {key: []}})
            else:
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {
                            "code": -32601,
                            "message": f"Method not found in EnterpriseSim MCP proxy: {method}",
                        },
                    }
                )
        except Exception as exc:
            _send_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {
                        "code": -32603,
                        "message": f"EnterpriseSim MCP bridge error: {exc}",
                    },
                }
            )


if __name__ == "__main__":
    main()
