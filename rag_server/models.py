"""Load the models the retriever uses: dense embedder, BM25 sparse embedder and reranker."""

import logging
from fastembed import SparseTextEmbedding
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from torch.nn import Sigmoid

logger = logging.getLogger(__name__)
# === Cross-encoder reranker ===
class CrossEncoderReranker:
    """Rerank texts by how relevant they are to a query.

    Scores are squashed to the range 0..1 with a sigmoid, so the same
    score threshold works no matter which model is loaded.

    Attributes:
        model_name: Name of the loaded cross-encoder model.
        max_length: Maximum token length of a (query, text) pair.
    """

    def __init__(self, primary: str, max_length: int = 512):
        self.max_length = max_length

        self.model = self._load(primary)
        self.model_name = primary

        if self.model is None:
            raise RuntimeError("No reranker model could be loaded")

        logger.info("Reranker ready: %s", self.model_name)

    def _load(self, name: str):
        """Load a CrossEncoder, or return None if loading fails."""
        try:
            return CrossEncoder(name, max_length=self.max_length, activation_fn=Sigmoid())
        except Exception:
            logger.warning("Could not load reranker %s", name, exc_info=True)
            return None

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return one relevance score (0..1) per text."""
        if not texts:
            return []

        pairs = [(query, text) for text in texts]
        scores = self.model.predict(pairs)
        return [float(s) for s in scores]

# === Dense embedder ===
class LocalEmbeddingModel:
    """Embed queries locally with a sentence-transformers model.

    Attributes:
        model_name: Name of the loaded model.
        dimension: Length of the vectors the model produces.
    """

    def __init__(self, model_name: str) -> None:
        logger.info("Loading embedding model: %s", model_name)

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_embedding_dimension()

        logger.info(
            "Embedding model ready (dimension=%s, max_seq_length=%s)",
            self.dimension,
            self.model.max_seq_length,
        )

    def embed_query(self, text: str) -> list[float]:
        """Return the normalised dense vector for a query."""
        # Normalised vectors -> cosine distance in Qdrant behaves as expected.
        return self.model.encode(
            text,
            normalize_embeddings=True,
        ).tolist()

# === BM25 sparse embedder ===
class BM25Embedder:
    """Turn search queries into BM25 sparse vectors for keyword search in Qdrant.

    IDF weighting is handled by Qdrant (Modifier.IDF on the collection),
    so nothing here needs updating when new documents are added.
    """

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        logger.info("Loading BM25 model: %s", model_name)
        self.model_name = model_name
        self.model = SparseTextEmbedding(model_name=model_name)
        logger.info("BM25 model ready")

    def embed_query(self, text: str) -> models.SparseVector:
        """Embed a search query."""
        results = list(self.model.query_embed(text))
        return self._to_qdrant(results[0])

    def _to_qdrant(self, embedding) -> models.SparseVector:
        """Convert a fastembed result into a Qdrant SparseVector."""
        return models.SparseVector(
            indices=embedding.indices.tolist(),
            values=embedding.values.tolist(),
        )
