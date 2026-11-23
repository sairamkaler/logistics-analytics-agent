"""In-process stand-ins for the SQL and RAG servers: real tool names/schemas, canned data.

Used to exercise the real client transport (HTTP, bearer auth, isError handling) when the
real servers (Postgres/Qdrant) are not running. Not a substitute for test_integration.py.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from datetime import date
from typing import Annotated, Any

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent
from pydantic import Field

from mcp_common.auth import BearerAuthMiddleware


def _res(payload: dict[str, Any], is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload))],
                          structured_content=payload, is_error=is_error)


def build_sql_stub() -> MCPServer:
    s = MCPServer(name="sql-stub")

    @s.tool(name="list_tables", description="List the tables you may query.")
    async def list_tables() -> CallToolResult:
        return _res({"tables": ["logistics.shipments", "logistics.carriers", "logistics.customers"]})

    @s.tool(name="describe_tables", description="Show columns and business rules for tables.")
    async def describe_tables(tables: list[str]) -> CallToolResult:
        return _res({"tables": tables})

    @s.tool(name="list_metrics", description="List governed business metrics (revenue, shipment counts, "
                                              "cancellations, late shipments, on-time rate, transit time, "
                                              "active customers) and their dimensions. Call before get_metric.")
    async def list_metrics() -> CallToolResult:
        return _res({"metrics": [{"name": "freight_revenue"}, {"name": "shipment_count"}]})

    @s.tool(name="get_metric", description="Compute one governed metric over a date window. "
                                            "Use this instead of writing SQL for governed metrics.")
    async def get_metric(
        metric: Annotated[str, Field(description='Metric name from list_metrics, e.g. "freight_revenue".')],
        start_date: Annotated[date, Field(description="First booking day included, e.g. 2026-09-01.")],
        end_date: Annotated[date, Field(description="Day the window stops BEFORE (exclusive).")],
    ) -> CallToolResult:
        if metric not in ("freight_revenue", "shipment_count"):
            return _res({"error": {"error_type": "unknown_metric", "message": metric}}, is_error=True)
        return _res({"metric": metric, "rows": [[12345.0]], "truncated": False})

    @s.tool(name="execute_readonly_sql", description="Run one read-only SELECT with explicit columns. "
                                                      "Only for questions the governed metrics cannot answer.")
    async def execute_readonly_sql(sql: str) -> CallToolResult:
        if "drop" in sql.lower():
            return _res({"error": {"error_type": "validation_error", "message": "SELECT only"}}, True)
        return _res({"columns": ["count"], "rows": [[1000]], "truncated": False})

    return s


def build_rag_stub() -> MCPServer:
    s = MCPServer(name="rag-stub")

    @s.tool(name="search_documents", description="Find document chunks most relevant to a query "
                                                  "(policies, contracts, manuals, reports).")
    async def search_documents(query: str, top_k: int = 5, filters: dict | None = None) -> dict:
        return {"chunks": [{"text": "Damaged goods are refunded within 14 days.", "source_file": "policy.pdf"}]}

    @s.tool(name="list_sources", description="List the names of all documents that can be searched.")
    async def list_sources() -> list[str]:
        return ["policy.pdf"]

    return s


class RunningServer:
    def __init__(self, server: MCPServer, token: str) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        app = server.streamable_http_app(
            streamable_http_path="/mcp", stateless_http=True, json_response=True,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True, allowed_hosts=["127.0.0.1:*"], allowed_origins=[]),
            host="127.0.0.1")
        self._uv = uvicorn.Server(uvicorn.Config(BearerAuthMiddleware(app, token), host="127.0.0.1",
                                                 port=self.port, log_level="error"))
        self._thread = threading.Thread(target=self._uv.run, daemon=True)

    def start(self) -> "RunningServer":
        self._thread.start()
        for _ in range(100):
            if self._uv.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("stub server did not start")

    def stop(self) -> None:
        self._uv.should_exit = True
        self._thread.join(timeout=5)
