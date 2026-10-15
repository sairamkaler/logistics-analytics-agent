import logging
from dataclasses import asdict, dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models
from mcp_common.config import RagConfig

logger = logging.getLogger(__name__)

NO_RELEVANT = "no_relevant_documents"

# Public filter key -> payload field written by the ingestion pipeline.
FILTER_FIELDS = {"source_file": "document_name", "page": "page_number", "type": "type"}


@dataclass
class Chunk:
    text: str
    type: str | None
    source_file: str | None
    chunk_id: str
    rerank_score: float

    def to_dict(self) -> dict:
        return asdict(self)


class Retriever:
    """
    Finds the most relevant chunks for a query.

    Steps:
      1. Hybrid search: dense vectors + BM25, merged with RRF.
      2. Rerank the results with a cross-encoder.
    """

    def __init__(
        self,
        config: RagConfig,
        client: QdrantClient,
        embedder,         # embed_query(text) -> list[float]
        sparse_embedder,  # embed_query(text) -> SparseVector
        reranker,         # score(query, texts) -> list[float]
    ):
        self.config = config
        self.client = client
        self.embedder = embedder
        self.sparse_embedder = sparse_embedder
        self.reranker = reranker

    #################################################################
    # VERIFY EMBEDDING MODEL
    #################################################################
    def verify_embedding_model(self) -> None:
        """
        Check that the collection was built with the same embedding model
        this server uses. Call once at startup.
        """
        collection = self.config.collection
        expected_model = self.config.embedding_model

        info = self.client.get_collection(collection)
        metadata = info.config.metadata or {}
        stored_model = metadata.get("embedding_model")

        if stored_model is None:
            raise RuntimeError(
                f"Collection '{collection}' has no 'embedding_model' metadata. "
                "Run the ingestion pipeline first."
            )

        if stored_model != expected_model:
            raise RuntimeError(
                f"Model mismatch: server uses '{expected_model}', "
                f"but collection '{collection}' was built with '{stored_model}'."
            )


    #################################################################
    # SEARCH TOOL DEFINITION
    #################################################################
    def search(self, query: str, top_k: int = 5, filters: dict | None = None) -> dict:
        """Find the most relevant chunks for a query."""
        self._validate_search_inputs(query, top_k)
        dense_vector, sparse_vector = self._embed_query(query)

        candidates = self._hybrid_retrieve(dense_vector, sparse_vector)
        if not candidates:
            return {"chunks": [], "reason": "no candidates found"}
        
        ranked = self._rerank(query, candidates)

        chunks = self._select_top_chunks(ranked, top_k)

        return {
            "chunks": [chunk.to_dict() for chunk in chunks],
            "reason": None if chunks else "no_relevant_documents",
        }

        # Next steps (we'll build these one by one):
        # 1. Retrieve candidates from Qdrant (hybrid search)
        # 2. Rerank the candidates
        # 3. Keep the top_k chunks above the score threshold
        # 4. Return the result


    def _validate_search_inputs(self, query: str, top_k: int) -> None:
        """Reject empty queries and out-of-range top_k values."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        max_top_k = self.config.max_top_k
        if not 1 <= top_k <= max_top_k:
            raise ValueError(f"top_k must be between 1 and {max_top_k}.")


    def _embed_query(self, query: str):
        """Turn the query into a dense vector and a sparse vector."""
        dense_vector = self.embedder.embed_query(query)
        sparse_vector = self.sparse_embedder.embed_query(query)
        return dense_vector, sparse_vector

    def _hybrid_retrieve(self, dense_vector, sparse_vector) -> list:
        """Run dense + sparse search in Qdrant and merge the results with RRF."""
        cfg = self.config

        dense_search = models.Prefetch(
            query=dense_vector,
            limit=cfg.prefetch_limit,
        )
        sparse_search = models.Prefetch(
            query=sparse_vector,
            using=cfg.sparse_vector_name,
            limit=cfg.prefetch_limit,
        )

        response = self.client.query_points(
            collection_name=cfg.collection,
            prefetch=[dense_search, sparse_search],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=cfg.rerank_candidates,
            with_payload=True,
        )
        return response.points

    def _rerank(self, query: str, candidates: list) -> list[tuple]:
        """Score each candidate against the query and sort best-first."""
        texts = [point.payload["text"] for point in candidates]
        scores = self.reranker.score(query, texts)

        ranked = list(zip(candidates, scores))
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked

    def _select_top_chunks(self, ranked: list[tuple], top_k: int) -> list[Chunk]:
        """Keep the best chunks that pass the score threshold, up to top_k."""
        min_score = self.config.rerank_min_score

        relevant = [(point, score) for point, score in ranked if score >= min_score]
        return [self._to_chunk(point, score) for point, score in relevant[:top_k]]


    @staticmethod
    def _to_chunk(point, score: float) -> Chunk:
        """Convert one Qdrant point into a Chunk."""
        payload = point.payload
        return Chunk(
            text=payload["text"],
            type =payload.get("type"),
            source_file=payload.get("source_document"),
            chunk_id=str(point.id),
            rerank_score=float(score),
        )
    #################################################################
    # LIST SOURCES TOOL DEFINITION
    #################################################################

    def list_sources(self) -> list[str]:
        sources: set[str] = set()
        offset = None
        while True:
            # Facet is faster but needs a payload index; scrolling is index-free.
            points, offset = self.client.scroll(
                self.config.collection, limit=1000, offset=offset,
                with_payload=["document_name"], with_vectors=False,
            )
            sources.update(p.payload["document_name"] for p in points if p.payload and p.payload.get("document_name"))
            if offset is None:
                return sorted(sources)

    #################################################################
    # COLLECTION INFO TOOL DEFINITION
    #################################################################
    def collection_info(self) -> dict[str, Any]:

        info = self.client.get_collection(self.config.collection)
        vectors = info.config.params.vectors
        dense = {"size": vectors.size, "distance": str(getattr(vectors.distance, "value", vectors.distance))} \
            if hasattr(vectors, "size") else {k: {"size": v.size} for k, v in (vectors or {}).items()}
        return {
            "collection": self.config.collection,
            "vectors": dense,
            "sparse_vectors": list((info.config.params.sparse_vectors or {}).keys()),
            "points_count": info.points_count,
            "embedding_model": (info.config.metadata or {}).get("embedding_model", self.config.embedding_model),
            "reranker_model": getattr(self.reranker, "model_name", None),
        }


    def check_ready(self) -> dict:
        """
        Check that Qdrant and the collection are reachable.
        Raises an exception if anything is wrong.
        """
        info = self.client.get_collection(self.config.collection)
        return {
            "collection": self.config.collection,
            "points": info.points_count,
            "embedding_model": self.config.embedding_model,
            "reranker_model": self.reranker.model_name,
        }