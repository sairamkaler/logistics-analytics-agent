"""Start the RAG MCP server: load config, build the retriever and serve the app with uvicorn."""

import logging
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from mcp_common.config import CommonConfig, RagConfig
from mcp_common.logging_config import configure_logging
from rag_server.utils import create_app, create_qdrant_client, create_retriever

# === Logging ===
load_dotenv()
root_directory = Path(__file__).resolve().parent.parent
log_file = root_directory / "logs" / "rag_server.log"
configure_logging(log_file)
logger = logging.getLogger(__name__)

# === Entry point ===
if __name__ == "__main__":
    common_config = CommonConfig(service_name="rag-server")
    rag_config = RagConfig()

    qdrant_client = create_qdrant_client(rag_config)
    retriever = create_retriever(config=rag_config, qdrant_client=qdrant_client)
    app = create_app(retriever=retriever, config=common_config)

    port = int(os.getenv("PORT", "8001"))
    host = os.getenv("RAG_MCP_HOST", "127.0.0.1")   # 0.0.0.0 only inside Docker
    uvicorn.run(app, host=host, port=port)
