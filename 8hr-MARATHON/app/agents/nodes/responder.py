import logfire
from app.agents.state import AgentState
from app.agents.prompts import (
    CONVERSATIONAL,
    CONVERSATIONAL_SYSTEM_PROMPT,
    NO_CONTEXT_ANSWER,
    RAG_SYSTEM_PROMPT,
    build_context,
    format_history,
)
from app.config import settings
from app.gateway import portkey_client, extract_cache_status


def generate_node(state: AgentState):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    Uses the native Portkey client (not LangChain) so we can read the
    x-portkey-cache-status response header and surface Cache: Hit in the UI.
    """
    query = state["current_query"]
    history_str = format_history(state["messages"], settings.MAX_HISTORY_MESSAGES)
    user_msg = state["messages"][-1]["content"] if state["messages"] else ""

    if query == CONVERSATIONAL:
        logfire.info("Generating conversational response using memory.")
        used_citations: list[dict] = []
        messages = [
            {"role": "system", "content": CONVERSATIONAL_SYSTEM_PROMPT},
            {"role": "user", "content": f"CONVERSATION HISTORY:\n{history_str or '(none)'}\n\nLATEST MESSAGE:\n{user_msg}"},
        ]
    else:
        citations = state.get("citations") or []
        if not citations:
            # Nothing relevant retrieved: refuse rather than let the model hallucinate.
            logfire.warning("No context retrieved — returning grounded refusal.")
            return {
                "final_answer": NO_CONTEXT_ANSWER,
                "citations": [],
                "status": "No relevant context found.",
                "plan": state["plan"] + ["Answer: Refused (no context)"],
                "messages": [{"role": "assistant", "content": NO_CONTEXT_ANSWER}],
            }

        logfire.info("Generating technical RAG response.")
        context_block, used_citations = build_context(citations, settings.MAX_CONTEXT_CHARS)
        if len(used_citations) < len(citations):
            logfire.warning(
                f"Context truncated to {len(used_citations)}/{len(citations)} chunks to fit MAX_CONTEXT_CHARS."
            )
        messages = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"{context_block}\n\n"
                f"CONVERSATION HISTORY:\n{history_str or '(none)'}\n\n"
                f"USER QUESTION:\n{user_msg}"
            )},
        ]

    with logfire.span("✍️ LLM Synthesis"):
        try:
            response = portkey_client.chat.completions.create(
                messages=messages,
                temperature=0.1
            )
            content = response.choices[0].message.content
            cache_status = extract_cache_status(response)
            is_cache_hit = cache_status == "HIT"

            if is_cache_hit:
                logfire.info("⚡ Gateway Cache Hit — response served from Portkey cache.")
                plan_update = state["plan"] + ["Cache: Hit ⚡"]
                status = "Cache hit — instant response."
            else:
                logfire.info("✅ Response synthesised via LLM.")
                plan_update = state["plan"]
                status = "Response generated."

            return {
                "final_answer": content,
                "citations": used_citations,
                "status": status,
                "plan": plan_update,
                "messages": [{"role": "assistant", "content": content}]
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}")
            raise
