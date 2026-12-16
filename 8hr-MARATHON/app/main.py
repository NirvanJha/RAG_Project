# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire
import os
from dotenv import load_dotenv

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# Now safe to import app modules - logfire is already active
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Response, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.agents.graph import rag_agent
from app.config import settings
from app.guardrails import GuardrailsUnavailable, guard, initialize_rails
from app.guardrails import is_ready as guardrails_ready
from app.security import require_api_key
from app.services.retrieval.qdrant_service import RetrievalError
from app.services.retrieval.qdrant_service import is_ready as qdrant_ready


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not settings.RAG_API_KEY:
        logfire.warning("⚠️ RAG_API_KEY is not set — /query is UNAUTHENTICATED. Do not expose publicly.")
    try:
        initialize_rails()
    except Exception as e:
        # Startup continues so /healthz works; /readyz reports not-ready and, with
        # GUARDRAILS_FAIL_CLOSED, /query refuses traffic instead of skipping the gate.
        logfire.error(f"❌ Guardrails failed to initialise: {e}")
    yield


UI_FILE = Path(__file__).parent / "static" / "index.html"


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API", lifespan=lifespan)
logfire.instrument_fastapi(app)


class QueryRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=settings.MAX_QUERY_CHARS)
    # Each conversation needs its own thread. The old default ("default_user") made
    # every client that omitted thread_id share — and read — one conversation memory.
    thread_id: Optional[str] = Field(default=None, max_length=128, pattern=r"^[\w\-:.]+$")


def _error_body(q: str, thread_id: str, answer: str, status_text: str) -> dict:
    # Same shape as a normal answer so existing clients (UI, evals) keep working.
    return {
        "question": q,
        "thread_id": thread_id,
        "answer": answer,
        "thought_process": [f"Error: {status_text}"],
        "status": status_text,
        "sources": [],
        "citations": [],
    }


@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/ui", include_in_schema=False)
def pipeline_ui():
    """Pipeline visualiser: ask a question and watch each RAG stage run."""
    return FileResponse(UI_FILE, media_type="text/html")


@app.get("/healthz")
def healthz():
    """Liveness: the process is up. Never calls external dependencies."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz(response: Response):
    """Readiness: dependencies needed to serve /query are available."""
    checks = {
        "qdrant": qdrant_ready(),
        "guardrails": guardrails_ready() or not settings.GUARDRAILS_FAIL_CLOSED,
    }
    ready = all(checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"ready": ready, "checks": checks}


@app.get("/graph", dependencies=[Depends(require_api_key)])
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query", dependencies=[Depends(require_api_key)])
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    """
    q = request.q
    thread_id = request.thread_id or str(uuid.uuid4())

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "citations": [],
        "candidates": [],
        "retrieval_timings": {},
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }

    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # Gate 1: NeMo Guardrails — blocks off-topic, jailbreaks, and handles dialog
        trace: list[dict] = []
        t0 = time.perf_counter()
        rail_fired, rail_response = guard(q)
        trace.append({"step": "guardrails", "ms": _ms(t0), "outcome": "blocked" if rail_fired else "passed"})
        if rail_fired:
            logfire.info("🛡️ Request blocked by guardrails", thread_id=thread_id)
            return {
                "question": q,
                "thread_id": thread_id,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": [],
                "citations": [],
                "candidates": [],
                "trace": trace,
            }

        # Gate 2: LangGraph RAG pipeline
        # Run the graph synchronously to preserve Logfire context variables
        # stream_mode="updates" yields once per finished node, which lets us time each one.
        t_node = time.perf_counter()
        for update in rag_agent.stream(initial_state, config=config, stream_mode="updates"):
            for node, values in update.items():
                values = values or {}
                entry = {"step": node, "ms": _ms(t_node)}
                if node == "planner":
                    entry["outcome"] = "conversational" if values.get("current_query") == "CONVERSATIONAL" else "search"
                    entry["query"] = values.get("current_query")
                elif node == "retriever":
                    entry.update(values.get("retrieval_timings") or {})
                    entry["candidates"] = len(values.get("candidates") or [])
                    entry["kept"] = len(values.get("citations") or [])
                elif node == "responder":
                    entry["outcome"] = "cache_hit" if "Cache: Hit ⚡" in (values.get("plan") or []) else "generated"
                trace.append(entry)
            t_node = time.perf_counter()
        final_output = rag_agent.get_state(config).values

        citations = [
            {
                "id": c.get("id"),
                "source": c.get("source"),
                "chunk_index": c.get("chunk_index"),
                "score": c.get("rerank_score", c.get("score")),
                "vector_score": c.get("score"),
                "content": c.get("content"),
            }
            for c in final_output.get("citations", [])
        ]
        return {
            "question": q,
            "thread_id": thread_id,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
            "citations": citations,
            "candidates": final_output.get("candidates", []),
            "trace": trace,
        }
    except (GuardrailsUnavailable, RetrievalError) as e:
        logfire.error(f"❌ Dependency unavailable: {e}", thread_id=thread_id)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=_error_body(
                q, thread_id,
                "The knowledge service is temporarily unavailable. Please try again shortly.",
                "unavailable",
            ),
        )
    except Exception as e:
        logfire.exception(f"❌ Backend Execution Failed: {e}", thread_id=thread_id)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_body(
                q, thread_id,
                "I apologize, but I encountered an internal error while processing your request. Please try again later.",
                "error",
            ),
        )
