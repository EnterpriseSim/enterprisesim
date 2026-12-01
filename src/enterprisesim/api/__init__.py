"""
EnterpriseSim Dual API Interfaces (FastAPI REST & FastMCP).
"""

from enterprisesim.api.mcp_tools import mcp_app
from enterprisesim.api.rest import app

__all__ = ["app", "mcp_app"]
