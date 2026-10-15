import logging
from mcp.server.fastmcp import FastMCP
from mcp_common.auth import BearerAuthMiddleware
from mcp_common.config import CommonConfig, RagConfig
from mcp_common.health import add_health_routes
from qdrant_client import QdrantClient
from rag_server.models import CrossEncoderReranker,BM25Embedder, LocalEmbeddingModel
from rag_server.retriever import Retriever
from rag_server.tools import register_tools

logger = logging.getLogger(__name__)
# -------------------------------------------------------------------
# Create Qdrant Client
# -------------------------------------------------------------------
def create_qdrant_client(config: RagConfig) -> QdrantClient:
    """Create the Qdrant client."""

    return QdrantClient(
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        timeout=config.qdrant_timeout,
    )

# -------------------------------------------------------------------
# Retriever
# -------------------------------------------------------------------
def create_retriever(config: RagConfig, qdrant_client: QdrantClient) -> Retriever:
    """Create and initialise the RAG retriever."""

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

# -------------------------------------------------------------------
# Create MCP Server
# -------------------------------------------------------------------
def create_mcp_server(retriever: Retriever, config: CommonConfig) -> FastMCP:
    """Create the MCP server and register its tools."""
    mcp = FastMCP(name=config.service_name, stateless_http=True)
    register_tools(mcp, retriever, config)
    return mcp

# -------------------------------------------------------------------
# Application
# -------------------------------------------------------------------
def create_app(retriever: Retriever, config: CommonConfig):
    """Create the HTTP application: MCP endpoint, health routes, auth."""
    mcp = create_mcp_server(retriever, config)

    app = mcp.streamable_http_app()
    add_health_routes(app, retriever)

    if config.auth_token:
        return BearerAuthMiddleware(app, token=config.auth_token)

    logger.warning("AUTH_TOKEN is not set; the server accepts requests without auth.")
    return app


