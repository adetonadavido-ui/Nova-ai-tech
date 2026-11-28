"""Bounded, allowlist-only model fallback policy for NOVA.

Fallback is opt-in and stays inside the same configured runtime/provider.
It never discovers models, changes providers, or retries arbitrary failures.
"""
from __future__ import annotations

RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}


def fallback_candidates(requested_model: str, allowed_models: list[str], enabled: bool) -> list[str]:
    """Return the requested model plus at most one configured alternative."""
    if requested_model not in allowed_models:
        raise ValueError("Requested model is not in the server allowlist.")
    candidates = [requested_model]
    if enabled:
        alternative = next((item for item in allowed_models if item != requested_model), None)
        if alternative:
            candidates.append(alternative)
    return candidates


def retryable_http_status(status_code: int) -> bool:
    return status_code in RETRYABLE_HTTP_STATUSES


def fallback_event(model: str, reason: str) -> dict:
    """Build bounded public metadata; callers must pass a safe reason label."""
    allowed_reasons = {"timeout", "connection_error", "rate_limited", "provider_unavailable"}
    return {
        "model": model,
        "reason": reason if reason in allowed_reasons else "provider_unavailable",
    }
