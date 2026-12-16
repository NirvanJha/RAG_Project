import logfire
from qdrant_client import QdrantClient
from app.config import settings
from app.services.retrieval.embedding import embed_query, get_embedding_dim


class RetrievalError(RuntimeError):
    """Raised when the knowledge base cannot be searched.

    Previously failures returned [] silently, so the LLM answered with no context
    and nobody noticed. Now the API surfaces a 503 instead of an ungrounded answer.
    """


# Initialize Qdrant Client
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    timeout=10,
)

_dim_checked = False


def _collection_dim() -> int | None:
    info = client.get_collection(settings.QDRANT_COLLECTION)
    vectors = info.config.params.vectors
    return getattr(vectors, "size", None)


def check_embedding_compatibility() -> None:
    """
    The embedder silently falls back from Gemini (3072-dim) to sentence-transformers
    (768-dim) when Gemini is unreachable. If the collection was built with the other
    model, every search fails or returns garbage. Detect that once and fail loudly.
    """
    global _dim_checked
    if _dim_checked:
        return
    expected = get_embedding_dim()
    actual = _collection_dim()
    if actual is not None and actual != expected:
        raise RetrievalError(
            f"Embedding dimension mismatch: collection '{settings.QDRANT_COLLECTION}' "
            f"is {actual}-dim but the active embedding model is {expected}-dim. "
            "Re-ingest with --wipe or restore the original embedding model."
        )
    _dim_checked = True


def is_ready() -> bool:
    """Readiness probe: Qdrant reachable and the collection exists."""
    try:
        return client.collection_exists(settings.QDRANT_COLLECTION)
    except Exception as e:
        logfire.warning(f"Qdrant readiness check failed: {e}")
        return False


def search_enterprise_knowledge(query: str, limit: int = 8) -> list[dict]:
    """
    Dense vector search over the enterprise knowledge base.
    Raises RetrievalError on infrastructure failure (never returns [] to hide one).
    """
    try:
        check_embedding_compatibility()
        query_vector = embed_query(query)
        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
    except RetrievalError:
        raise
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed: {e}")
        raise RetrievalError(f"Vector search failed: {e}") from e

    return [
        {
            "content": res.payload.get("text", ""),
            "source": res.payload.get("source", "Unknown"),
            "source_type": res.payload.get("source_type"),
            "chunk_index": res.payload.get("chunk_index"),
            "score": res.score,
        }
        for res in response.points
    ]
