import os
from dataclasses import dataclass, field, fields
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class RagConfig:
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str | None = os.getenv("QDRANT_API_KEY")
    collection: str = os.getenv("QDRANT_COLLECTION_NAME", "")
    qdrant_timeout: int = int(os.getenv("QDRANT_TIMEOUT_S", "30"))
    sparse_vector_name: str = "bm25"
    bm25_model: str = os.getenv("BM25_MODEL", "Qdrant/bm25")

    # Must equal the model that built the collection (checked at startup).
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    
    prefetch_limit: int = int(os.getenv("RAG_PREFETCH_LIMIT", "40"))
    rerank_candidates: int = int(os.getenv("RAG_RERANK_CANDIDATES", "40"))  # 30-50
    # Sigmoid-scaled (0..1) cross-encoder score below which a chunk is dropped.
    rerank_min_score: float = float(os.getenv("RAG_RERANK_MIN_SCORE", "0.3"))
    max_top_k: int = int(os.getenv("RAG_MAX_TOP_K", "20"))


@dataclass(frozen=True)
class ToolTimeouts:
    default: float = 30.0
    search: float = 10.0
    rerank: float = 60.0
    database: float = 20.0


@dataclass(frozen=True)
class CommonConfig:
    service_name: str = os.getenv("MCP_SERVICE_NAME", "mcp-service")
    auth_token: str | None = os.getenv("MCP_AUTH_TOKEN")
    timeouts: ToolTimeouts = field(default_factory=ToolTimeouts)

