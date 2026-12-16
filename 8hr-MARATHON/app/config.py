import os
from dotenv import load_dotenv


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default

# Load environment variables
load_dotenv()

class Settings:
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "enterprise_rag")

    # --- REASONING ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "llama-3.3-70b-versatile"
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")

    # --- LLM GATEWAY (PORTKEY) ---
    PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")
    GROQ_SLUG =  "rag"     # primary: @rag/llama-3.3-70b-versatile
    GROQ_SLUG_2 = "brag"  # fallback: @brag/llama-3.1-8b-instant

    # --- API SECURITY ---
    # When set, every request (except health checks) must send `X-API-Key: <value>`.
    # Leave empty for local development only.
    RAG_API_KEY = os.getenv("RAG_API_KEY", "")
    MAX_QUERY_CHARS = _env_int("MAX_QUERY_CHARS", 2000)

    # --- GUARDRAILS ---
    # Fail closed: if the guardrails engine is unavailable, refuse requests instead of
    # silently letting them through to the LLM.
    GUARDRAILS_FAIL_CLOSED = _env_bool("GUARDRAILS_FAIL_CLOSED", True)

    # --- RETRIEVAL / GENERATION TUNING ---
    RETRIEVAL_CANDIDATES = _env_int("RETRIEVAL_CANDIDATES", 15)
    RERANK_TOP_N = _env_int("RERANK_TOP_N", 5)
    MAX_CONTEXT_CHARS = _env_int("MAX_CONTEXT_CHARS", 25000)
    # Only the most recent N messages are sent to the LLM — prevents unbounded
    # prompt growth (cost, latency, TPM limits) on long threads.
    MAX_HISTORY_MESSAGES = _env_int("MAX_HISTORY_MESSAGES", 10)

    # --- INGESTION ---
    CHUNK_SIZE = _env_int("CHUNK_SIZE", 1500)
    CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 200)

    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Apply LangChain environment variables for automatic tracing
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Settings()
