# Production Roadmap — from 8-hour marathon to enterprise RAG

This file lists what is **already fixed** in the `production-hardening` PR and what
is **still needed** before the system is enterprise-grade. Items are ordered by risk:
P0 = blocks a real launch, P1 = needed for scale and trust, P2 = maturity.

---

## Fixed in this PR

| Area | Problem | Fix |
|---|---|---|
| Privacy | `thread_id` defaulted to `"default_user"`, so every client that omitted it shared (and could read) one conversation memory | Missing `thread_id` → fresh UUID, returned in the response; format/length validated |
| Security | `/query` had no authentication | `X-API-Key` check (`RAG_API_KEY`), constant-time compare; UI and evals send it |
| Security | Guardrails failed **open**: if NeMo didn't start, every request skipped the safety gate | `GUARDRAILS_FAIL_CLOSED=true` (default) → 503 instead of an unguarded answer |
| Abuse | No input limits | `q` length capped (`MAX_QUERY_CHARS`) |
| Grounding | Qdrant errors returned `[]` silently, so the LLM answered with **no context** (hallucination) | Retrieval errors raise → HTTP 503; empty results → explicit "I couldn't find this" refusal |
| Grounding | Prompt didn't require citations or allow "I don't know" | System prompt: answer only from sources, cite `[n]`, refuse when unsupported |
| Security | Retrieved document text was pasted straight into the prompt (indirect prompt injection) | Sources wrapped in `<context>` tags and marked as untrusted data in the system prompt |
| Trust | API returned chunk text with no source; the reranker threw metadata away | New `citations` field: `{id, source, chunk_index, score}`; `[n]` in the answer maps to `id` |
| Correctness | Gemini → sentence-transformers fallback changes dimension (3072 → 768); queries then silently fail against the existing collection | Dimension check against the collection on first search; clear error |
| Data | `uuid4` point IDs: every re-ingest **duplicated** the whole corpus | Deterministic `uuid5(source_type/file#chunk)` IDs + delete the file's old chunks before upsert; payload indexes on `source`, `source_type` |
| Data | Paragraphs longer than 1500 chars became one giant chunk; no overlap between chunks | Hard-split long paragraphs; configurable overlap (`CHUNK_OVERLAP`) |
| Cost/latency | Full conversation history sent on every turn (unbounded tokens) | Sliding window (`MAX_HISTORY_MESSAGES`) |
| Robustness | Planner routing broke if the LLM returned `"CONVERSATIONAL."` or `Search query: …` | Output normalisation + system/user message split |
| Ops | Errors returned HTTP 200; no health checks | 500/503 with the same JSON shape; `/healthz` (liveness), `/readyz` (Qdrant + guardrails) |
| Ops | Ingestion exit code always 0 | Exits 2 when any file fails, so schedulers/CI notice |
| Ops | Container ran as root; hard-coded port | Non-root user, honours `$PORT` |
| Privacy | Raw user queries logged to tracing on guardrail hits | Logs length only |
| Quality | No tests | `pytest` suite (chunker, planner parsing, context packing, IDs, auth) — runs without API keys |

---

## P0 — required before real users

1. **Persistent, shared conversation memory.** `MemorySaver` is in-process: memory is lost on
   every restart/deploy and is not shared between replicas (Cloud Run scales horizontally,
   so a user's next turn can land on an instance that has never seen them). Switch to
   `langgraph-checkpoint-postgres` (`PostgresSaver`) or a Redis checkpointer, add a TTL /
   retention policy, and a "delete my history" endpoint.
2. **Real identity + multi-tenancy.** Replace the shared API key with OIDC/JWT (Okta, Entra ID,
   Google IAP). Derive `user_id`/`tenant_id` from the token, never from the request body, and
   bind `thread_id` to the user so nobody can read another user's thread by guessing its ID.
3. **Document-level access control.** Store `tenant_id`, `acl_groups`, `classification` in each
   Qdrant payload at ingestion and apply them as a *mandatory filter* on every search
   (`query_points(..., query_filter=...)`). Enterprise RAG's #1 failure mode is leaking a
   document the user is not entitled to see.
4. **Rate limiting and quotas** per user/tenant (API gateway, Cloud Armor, or `slowapi` + Redis)
   and a hard token/cost budget per request.
5. **Secrets management.** Load keys from Secret Manager / Vault, not `.env`; rotate them.
6. **Output guardrails.** Only input rails exist. Add an output check for PII leakage, toxic
   content, and *groundedness* (every sentence supported by a cited source — NeMo's
   self-check facts rail or a small judge model), and redact PII before logging.

## P1 — quality, scale, trust

7. **Hybrid retrieval.** Dense-only search misses exact terms (error codes, flags, API names).
   Add BM25/SPLADE sparse vectors in Qdrant and fuse with RRF; keep the cross-encoder rerank.
8. **Relevance threshold.** Drop reranked chunks below a calibrated score so "noisy" documents
   never reach the prompt; tune on the golden set.
9. **Better chunking + metadata.** Structure-aware splitting (headings, tables, code blocks),
   token-based sizes, and payload fields for title, section, page, URL, `updated_at` — so
   citations can deep-link to the exact page.
10. **Incremental, async ingestion pipeline.** Event-driven (bucket notification → queue →
    workers) instead of a manual CLI; skip unchanged files by `doc_hash`; delete vectors when a
    source document is deleted; dead-letter queue for failures; OCR for scanned PDFs.
11. **Embedding versioning.** Store `embedding_model` + version in the collection/payload;
    re-embed via blue/green collections behind a Qdrant alias so a model change never breaks
    live traffic (and drop the silent cross-dimension fallback in production).
12. **Async + streaming API.** Make the endpoint `async`, use the async Qdrant/Portkey clients,
    and stream tokens (SSE) — the UI currently fakes streaming after the full answer arrives.
13. **Timeouts, retries, circuit breakers** on every external call (Gemini, Qdrant, Portkey,
    NeMo), with an overall request deadline.
14. **Evals as a CI gate.** Run the RAGAS golden set (faithfulness, context precision/recall,
    answer relevancy) and the guardrail suite on every PR; block merges on regression. Grow
    the golden set from real (anonymised) production questions.
15. **Feedback loop.** Thumbs up/down + "wrong source" in the UI, stored with the trace ID, fed
    back into the golden set.

## P2 — operational maturity

16. **CI/CD:** lint (ruff), type-check (mypy), tests, image scan (Trivy), SBOM; deploy to
    staging → run evals → promote.
17. **Observability:** dashboards and alerts on p95 latency, error rate, cache-hit rate,
    retrieval empty-rate, guardrail block-rate, token cost per tenant; trace IDs returned to
    the client for support.
18. **Infrastructure as code** (Terraform) for Cloud Run, Qdrant, secrets, IAM; Qdrant
    snapshots/backups and a tested restore.
19. **Semantic caching** with a tenant-scoped key (a shared cache can serve one tenant's answer
    to another) and invalidation on re-ingest.
20. **Compliance:** data retention policy, audit log of who asked what and which documents were
    returned, data-residency options, model/provider DPAs.
21. **Dependency hygiene:** `requirements.txt` is unpinned and includes duplicates; generate a
    lock file (`uv lock` / `pip-tools`) and drop unused deps (`google-cloud-*` and `sqlalchemy`
    in `requirements-prod.txt` are not imported by the app).
