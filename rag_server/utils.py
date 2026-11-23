"""Build the RAG server's parts: Qdrant client, retriever, MCP server and HTTP app."""

from mcp.server.mcpserver import MCPServer
from mcp_common.auth import BearerAuthMiddleware
from mcp_common.config import CommonConfig, RagConfig
from mcp_common.health import add_health_routes
from qdrant_client import QdrantClient
from rag_server.models import CrossEncoderReranker,BM25Embedder, LocalEmbeddingModel
from rag_server.retriever import Retriever
from rag_server.tools import register_tools

def create_qdrant_client(config: RagConfig) -> QdrantClient:
    """Create the Qdrant client."""

    return QdrantClient(
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        timeout=config.qdrant_timeout,
    )

def create_retriever(config: RagConfig, qdrant_client: QdrantClient) -> Retriever:
    """Load the models and build a retriever checked against the collection.

    Args:
        config: RAG settings with the model names and collection.
        qdrant_client: Client for the Qdrant instance that holds the collection.

    Returns:
        A ready retriever.

    Raises:
        RuntimeError: If no reranker loads, or the collection was built with
            another embedding model or has no model metadata.
    """

    dense_embedder = LocalEmbeddingModel(config.embedding_model)
    sparse_embedder = BM25Embedder(config.bm25_model)
    reranker = CrossEncoderReranker(config.reranker_model)

    retriever = Retriever(
        config,
        qdrant_client,
        dense_embedder,
        sparse_embedder,
        reranker,
    )

    retriever.verify_embedding_model()

    return retriever

def create_mcp_server(retriever: Retriever, config: CommonConfig) -> MCPServer:
    """Create the MCP server and register its tools."""
    mcp = MCPServer(name=config.service_name)
    register_tools(mcp, retriever, config)
    return mcp

def create_app(retriever: Retriever, config: CommonConfig):
    """Create the HTTP application: MCP endpoint, health routes, auth.

    Returns:
        The ASGI app, wrapped in bearer-token auth.

    Raises:
        RuntimeError: MCP_AUTH_TOKEN is not set.
    """
    if not config.auth_token:
        raise RuntimeError("MCP_AUTH_TOKEN must be set: refusing to serve /mcp unauthenticated.")

    mcp = create_mcp_server(retriever, config)

    app = mcp.streamable_http_app(stateless_http=True)
    add_health_routes(app, retriever)

    return BearerAuthMiddleware(app, token=config.auth_token)


