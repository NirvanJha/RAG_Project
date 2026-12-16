from app.agents.state import AgentState
from app.agents.prompts import CONVERSATIONAL, format_history, normalize_planner_decision
from app.config import settings
from app.gateway import get_langchain_llm
import logfire

# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
llm = get_langchain_llm(feature="planner")

PLANNER_SYSTEM_PROMPT = """You are a query planner for an enterprise documentation assistant.
Decide whether the user's latest message needs a knowledge-base search.

- If it is a greeting/small talk, or can be answered from the conversation history alone
  (e.g. "what is my name"), output exactly: CONVERSATIONAL
- Otherwise output a standalone, self-contained search query that resolves pronouns and
  references using the history (e.g. "how do I scale it?" -> "how to autoscale Kubernetes pods").

Output ONLY 'CONVERSATIONAL' or the search query, on a single line, with no explanation."""


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the conversation.
    """
    history = format_history(state["messages"], settings.MAX_HISTORY_MESSAGES)
    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = [
        ("system", PLANNER_SYSTEM_PROMPT),
        ("human", f"CONVERSATION HISTORY:\n{history or '(none)'}\n\nLATEST MESSAGE:\n{user_message}"),
    ]

    with logfire.span("🧠 Planner Decision"):
        decision = normalize_planner_decision(llm.invoke(prompt).content)
        if not decision:
            # Empty/garbled planner output: search with the raw message rather than fail.
            decision = user_message
        logfire.info(f"Intent identified: {decision}")

    if decision == CONVERSATIONAL:
        return {
            "current_query": CONVERSATIONAL,
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }
