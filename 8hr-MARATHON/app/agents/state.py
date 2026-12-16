from typing import TypedDict, List, Annotated
import operator


class AgentState(TypedDict, total=False):
    # Using Annotated with operator.add ensures that messages
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    current_query: str
    documents: List[str]
    # Structured retrieval hits: {id, source, content, score, rerank_score, ...}
    citations: List[dict]
    # All vector-search hits before reranking: {source, chunk_index, score}
    candidates: List[dict]
    retrieval_timings: dict
    plan: List[str]
    status: str
    final_answer: str
