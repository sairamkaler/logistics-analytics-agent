import json

import anyio
from mcp.server.fastmcp import FastMCP
from starlette.concurrency import run_in_threadpool

from mcp_common.config import CommonConfig
from rag_server.retriever import Retriever


async def run_with_timeout(seconds: float, function, *args):
    """Run a blocking function in a worker thread, giving up after `seconds`."""
    with anyio.fail_after(seconds):
        return await run_in_threadpool(function, *args)


def register_tools(mcp: FastMCP, retriever: Retriever, config: CommonConfig) -> None:
    """Attach all RAG tools and resources to the MCP server."""

    @mcp.tool()
    async def search_documents(
        query: str,
        top_k: int = 5,
        filters: dict | None = None,
    ) -> dict:
        """
        Find the document chunks most relevant to a query.

        Args:
            query: What to search for, in plain language.
            top_k: How many chunks to return (default 5).
            filters: Optional, e.g. {"source_file": "report.pdf", "page": 3}.
                Allowed keys: source_file, page, type. A value can be a list.
        """
        return await run_with_timeout(
            config.timeouts.search, retriever.search, query, top_k, filters
        )

    @mcp.tool()
    async def list_sources() -> list[str]:
        """List the names of all documents that can be searched."""
        return await run_with_timeout(config.timeouts.database, retriever.list_sources)

    @mcp.resource("rag://collection/info", mime_type="application/json")
    async def collection_info() -> str:
        """Information about the document collection."""
        info = await run_with_timeout(config.timeouts.database, retriever.collection_info)
        return json.dumps(info)
