"""Retrieve document chunks from Qdrant with hybrid search and cross-encoder reranking."""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models
from mcp_common.config import RagConfig

logger = logging.getLogger(__name__)

# Public filter key -> payload field written by the ingestion pipeline.
FILTER_FIELDS = {"source_file": "document_name", "page": "page_number", "type": "type"}


@dataclass
class Chunk:
    """One retrieved chunk as returned to MCP clients.

    Attributes:
        source_file: Document id, the same value list_sources returns.
        rerank_score: Cross-encoder relevance score in the range 0..1.
    """

    text: str
    type: str | None
    source_file: str | None
    chunk_id: str
    rerank_score: float

    def to_dict(self) -> dict:
        """Return the chunk as a plain dict."""
        return asdict(self)


class Retriever:
    """Find the most relevant chunks for a query.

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

    def verify_embedding_model(self) -> None:
        """Check that the collection was built with this server's embedding model.

        Call once at startup.

        Raises:
            RuntimeError: If the collection has no `embedding_model` metadata,
                or it names a different model.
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


    def search(self, query: str, top_k: int = 5, filters: dict | None = None) -> dict:
        """Find the most relevant chunks for a query.

        Args:
            query: Search text in plain language.
            top_k: Maximum number of chunks to return, 1..config.max_top_k.
            filters: Payload filters by public key (source_file, page, type).
                A value is a string or int, or a list of them (matches any).

        Returns:
            A dict with `chunks` (list of Chunk dicts, best first) and `reason`,
            which is None when chunks were found and explains an empty result otherwise.

        Raises:
            ValueError: If the query is empty, top_k is out of range, or a filter
                has an unknown key or an invalid value.
        """
        self._validate_search_inputs(query, top_k)
        query_filter = self._build_filter(filters)
        dense_vector, sparse_vector = self._embed_query(query)

        candidates = self._hybrid_retrieve(dense_vector, sparse_vector, query_filter)
        if not candidates:
            return {"chunks": [], "reason": "no candidates found"}
        
        ranked = self._rerank(query, candidates)

        chunks = self._select_top_chunks(ranked, top_k)

        return {
            "chunks": [chunk.to_dict() for chunk in chunks],
            "reason": None if chunks else "no_relevant_documents",
        }


    def _validate_search_inputs(self, query: str, top_k: int) -> None:
        """Reject empty queries and out-of-range top_k values."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        max_top_k = self.config.max_top_k
        if not 1 <= top_k <= max_top_k:
            raise ValueError(f"top_k must be between 1 and {max_top_k}.")


    @staticmethod
    def _build_filter(filters: dict | None) -> models.Filter | None:
        """Turn public filters into a Qdrant filter; all keys must match."""
        if not filters:
            return None
        conditions = []
        for key, value in filters.items():
            if key not in FILTER_FIELDS:
                raise ValueError(f"Unknown filter key '{key}'. Allowed keys: {', '.join(FILTER_FIELDS)}.")
            values = value if isinstance(value, list) else [value]
            all_str = all(isinstance(v, str) for v in values)
            all_int = all(isinstance(v, int) and not isinstance(v, bool) for v in values)
            if not values or not (all_str or all_int):
                raise ValueError(f"Filter '{key}' needs a string or integer, or a non-empty list of them.")
            conditions.append(models.FieldCondition(key=FILTER_FIELDS[key], match=models.MatchAny(any=values)))
        return models.Filter(must=conditions)

    def _embed_query(self, query: str):
        """Turn the query into a dense vector and a sparse vector."""
        dense_vector = self.embedder.embed_query(query)
        sparse_vector = self.sparse_embedder.embed_query(query)
        return dense_vector, sparse_vector

    def _hybrid_retrieve(self, dense_vector, sparse_vector, query_filter: models.Filter | None = None) -> list:
        """Run dense + sparse search in Qdrant and merge the results with RRF.

        The filter is applied to each prefetch, so both searches only see matching points.
        """
        cfg = self.config

        dense_search = models.Prefetch(
            query=dense_vector,
            filter=query_filter,
            limit=cfg.prefetch_limit,
        )
        sparse_search = models.Prefetch(
            query=sparse_vector,
            using=cfg.sparse_vector_name,
            filter=query_filter,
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
            # document_name is the id list_sources returns and the source_file filter matches;
            # source_document is a local path that should not leave the server.
            source_file=payload.get("document_name") or Path(payload.get("source_document") or "").stem or None,
            chunk_id=str(point.id),
            rerank_score=float(score),
        )

    def list_sources(self) -> list[str]:
        """Return the sorted, unique document ids in the collection."""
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

    def collection_info(self) -> dict[str, Any]:
        """Return the collection's vector config, point count and model names."""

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
        """Check that Qdrant and the collection are reachable.

        Qdrant client errors propagate, so the caller treats any exception as not ready.

        Returns:
            The collection name, point count and model names.
        """
        info = self.client.get_collection(self.config.collection)
        return {
            "collection": self.config.collection,
            "points": info.points_count,
            "embedding_model": self.config.embedding_model,
            "reranker_model": self.reranker.model_name,
        }