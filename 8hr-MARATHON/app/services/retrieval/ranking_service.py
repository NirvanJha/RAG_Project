import time
import logfire
from flashrank import Ranker, RerankRequest

# Lazy initialization - Ranker is loaded on first use to ensure logfire.configure() has run
_ranker = None


def _get_ranker() -> Ranker:
    """
    Initializes the FlashRank engine lazily. 
    FlashRank uses a local ONNX model (ms-marco-MiniLM-L-6-v2) for ultra-fast reranking.
    """
    global _ranker
    if _ranker is None:
        logfire.info("🧠 Initializing FlashRank Model (TinyBERT) locally...")
        try:
            # We use a specific cache directory to avoid permission issues in production
            _ranker = Ranker(cache_dir="/tmp/flashrank")
        except Exception:
            _ranker = Ranker()
    return _ranker



def rerank_results(query: str, results: list[dict], top_n: int = 5) -> list[dict]:
    """
    Re-scores retrieval hits with a local cross-encoder and returns the top_n,
    preserving each hit's metadata (source, chunk_index, vector score) so the API
    can return real citations instead of anonymous text.

    Why FlashRank?
    Standard vector search (Cosine Similarity) is fast but mathematically "fuzzy."
    A cross-encoder reads query and passage together and is far more precise;
    FlashRank makes that cheap with quantized ONNX models running locally.
    """
    if not results:
        return []

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(results)} docs to FlashRank Cross-Encoder...")

    try:
        ranker = _get_ranker()
        passages = [{"id": i, "text": r["content"]} for i, r in enumerate(results)]
        ranked = ranker.rerank(RerankRequest(query=query, passages=passages))

        reranked = [
            {**results[r["id"]], "rerank_score": float(r["score"])}
            for r in ranked[:top_n]
        ]

        duration = time.time() - start_time
        top_score = ranked[0]["score"] if ranked else "N/A"
        logfire.info(f"✅ [Reranker] Done in {duration:.2f}s. Top semantic score: {top_score}")
        return reranked

    except Exception as e:
        logfire.error(f"❌ [Reranker] Semantic Reranking Failed: {e}")
        # Fall back to vector-search order so the user still gets an answer.
        return results[:top_n]


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """Backward-compatible text-only wrapper around rerank_results."""
    hits = [{"content": d} for d in documents]
    return [h["content"] for h in rerank_results(query, hits, top_n)]
