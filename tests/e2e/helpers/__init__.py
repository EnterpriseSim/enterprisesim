"""
EnterpriseSim E2E Test Helpers Package.

Exposes test fixtures, HTTP/MCP clients, direct database inspectors, subprocess CLI runners,
failure scenario harnesses, and state reset utilities for requirement-driven opaque-box testing.
"""

from __future__ import annotations

from .cli_runner import CLIResult, CLIRunner
from .config import E2EConfig, config
from .db_inspector import DBInspector
from .evaluator_client import EvaluatorClient
from .failure_harness import FailureScenarioHarness
from .mcp_client import FastMCPClientHelper
from .rest_client import E2ERestClient, RecordedExchange
from .state_reset import DatabaseResetHarness

__all__ = [
    "CLIResult",
    "CLIRunner",
    "DatabaseResetHarness",
    "DBInspector",
    "E2EConfig",
    "E2ERestClient",
    "EvaluatorClient",
    "FailureScenarioHarness",
    "FastMCPClientHelper",
    "RecordedExchange",
    "config",
]
