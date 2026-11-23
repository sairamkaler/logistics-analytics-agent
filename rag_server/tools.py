"""Register the RAG server's MCP tools and resources."""

import json
import logging
import time
from typing import Annotated

import anyio
from mcp.server.mcpserver import MCPServer
from pydantic import Field
from starlette.concurrency import run_in_threadpool

from mcp_common.config import CommonConfig
from rag_server.retriever import Retriever

logger = logging.getLogger(__name__)


async def run_with_timeout(seconds: float, function, *args):
    """Run a blocking function in a worker thread, giving up after `seconds`."""
    with anyio.fail_after(seconds):
        return await run_in_threadpool(function, *args)


def register_tools(mcp: MCPServer, retriever: Retriever, config: CommonConfig) -> None:
    """Attach all RAG tools and resources to the MCP server."""
    # The docstrings of the tools below are sent to the LLM as tool descriptions,
    # so editing them changes how the model uses the tools.

    @mcp.tool()
    async def search_documents(
        query: Annotated[str, Field(description="What to search for, in plain language.")],
        top_k: Annotated[int, Field(description="How many chunks to return (default 5).")] = 5,
        filters: Annotated[dict | None, Field(
            description='Optional, e.g. {"source_file": "POL-APPROVAL"} (document ids come from list_sources). '
                        "Allowed keys: source_file, page, type. A value can be a list.")] = None,
    ) -> dict:
        """Find the document chunks most relevant to a query. Returns the matching text with its source document and a relevance score; returns no chunks when nothing is relevant."""
        started = time.perf_counter()
        result = await run_with_timeout(
            config.timeouts.search, retriever.search, query, top_k, filters
        )
        logger.info(
            "search_documents query=%r top_k=%d filters=%s chunk_count=%d duration_ms=%.1f",
            query, top_k, filters, len(result["chunks"]), (time.perf_counter() - started) * 1000,
        )
        return result

    @mcp.tool()
    async def list_sources() -> list[str]:
        """List the ids of all documents that can be searched, e.g. POL-APPROVAL. Use an id as the source_file filter of search_documents."""
        started = time.perf_counter()
        sources = await run_with_timeout(config.timeouts.database, retriever.list_sources)
        logger.info(
            "list_sources source_count=%d duration_ms=%.1f",
            len(sources), (time.perf_counter() - started) * 1000,
        )
        return sources

    @mcp.resource("rag://collection/info", mime_type="application/json")
    async def collection_info() -> str:
        """Information about the document collection."""
        info = await run_with_timeout(config.timeouts.database, retriever.collection_info)
        return json.dumps(info)
