"""
API authentication.

A single shared API key is the minimum bar for exposing this service beyond
localhost. For multi-user production, replace this with OIDC/JWT validation
(Auth0, Okta, Entra ID, Google IAP) and derive the tenant/user from the token —
see PRODUCTION_ROADMAP.md.
"""
import hmac

from fastapi import Header, HTTPException, status

from app.config import settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency: enforce `X-API-Key` when RAG_API_KEY is configured."""
    expected = settings.RAG_API_KEY
    if not expected:
        # Auth disabled (local dev). Startup logs a warning when this is the case.
        return
    # Constant-time comparison to avoid timing side channels.
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
