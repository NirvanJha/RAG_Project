import logfire
from app.agents.state import AgentState
from app.config import settings
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_results


def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.
    Keeps source metadata attached to every chunk so answers can cite it.
    """
    query = state["current_query"]

    with logfire.span("🔍 Knowledge Retrieval"):
        raw_results = search_enterprise_knowledge(query, limit=settings.RETRIEVAL_CANDIDATES)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        with logfire.span("⚖️ Semantic Reranking"):
            reranked = rerank_results(query, raw_results, top_n=settings.RERANK_TOP_N)
            logfire.info(f"Reranking complete. Kept top {len(reranked)} chunks.")

    status = "Found technical context." if reranked else "No relevant context found."
    return {
        "citations": reranked,
        # Kept for backward compatibility with the UI and eval pipeline.
        "documents": [f"CONTENT: {hit['content']}" for hit in reranked],
        "status": status,
        "plan": state["plan"] + ["Context Retrieved" if reranked else "Context: None found"],
    }
