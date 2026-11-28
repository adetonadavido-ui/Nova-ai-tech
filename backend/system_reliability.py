"""NOVA v2.0 system reliability aggregation.

This module summarizes component state without exposing credentials, private
endpoint URLs, provider payloads, user data, or false production guarantees.
"""
from __future__ import annotations

SCHEMA = "nova-system-diagnostics-v2.0"


def _check(name: str, status: str, required: bool, detail: str) -> dict:
    allowed = {"ready", "degraded", "not_configured", "unavailable", "optional"}
    safe_status = status if status in allowed else "unavailable"
    return {
        "component": name,
        "status": safe_status,
        "required": required,
        "detail": detail[:240],
    }


def build_system_diagnostics(
    *,
    runtime_diagnostics: dict,
    model_configured: bool,
    allowed_model_count: int,
    knowledge_configured: bool,
    semantic_search: bool,
    shared_passage_count: int,
    scratch_checkpoint_available: bool,
    build_commit: str | None = None,
    fallback_enabled: bool = False,
) -> dict:
    """Aggregate safe operational signals; scratch training is not required for hosted chat."""
    runtime_status = runtime_diagnostics.get("status", "unavailable")
    runtime_ready = bool(model_configured and allowed_model_count > 0 and runtime_status == "ready")
    checks = [
        _check(
            "chat_model_runtime",
            "ready" if runtime_ready else ("degraded" if model_configured else "not_configured"),
            True,
            "Configured model is listed by the runtime." if runtime_ready
            else "A configured and validated model runtime is required for chat.",
        ),
        _check(
            "shared_knowledge_retrieval",
            "ready" if shared_passage_count > 0 else "degraded",
            False,
            f"{max(0, int(shared_passage_count))} shared passages are available.",
        ),
        _check(
            "private_knowledge_library",
            "ready" if knowledge_configured else "optional",
            False,
            "Private library is connected." if knowledge_configured
            else "Private library is optional; shared retrieval can operate without it.",
        ),
        _check(
            "semantic_search",
            "ready" if semantic_search else "optional",
            False,
            "Embedding-based search is configured." if semantic_search
            else "Semantic search is not configured; keyword retrieval may still be available.",
        ),
        _check(
            "nova_scratch_checkpoint",
            "ready" if scratch_checkpoint_available else "optional",
            False,
            "A NOVA-Scratch checkpoint is reported available." if scratch_checkpoint_available
            else "No NOVA-Scratch checkpoint is registered as available; hosted model routing can still serve chat.",
        ),
    ]
    blockers = [
        item["component"] for item in checks
        if item["required"] and item["status"] != "ready"
    ]
    warnings = [
        item["component"] for item in checks
        if not item["required"] and item["status"] not in {"ready"}
    ]
    status = "degraded" if blockers else ("operational_with_warnings" if warnings else "operational")
    return {
        "schema": SCHEMA,
        "platform_version": "2.0",
        "status": status,
        "chat_available": runtime_ready,
        "build_commit": build_commit or None,
        "model_fallback": {"enabled": bool(fallback_enabled), "policy": "one allowlisted alternative; same runtime only"},
        "checks": checks,
        "blockers": blockers,
        "warnings": warnings,
        "security": {
            "secrets_included": False,
            "provider_urls_included": False,
            "private_user_data_included": False,
        },
        "limitations": [
            "This is an operational snapshot, not an end-to-end model quality test.",
            "A listed model does not prove that a complete chat request will succeed.",
            "NOVA-Scratch availability is reported separately and is not required for hosted chat.",
            "Optional knowledge components may be unavailable without blocking basic chat.",
        ],
    }
