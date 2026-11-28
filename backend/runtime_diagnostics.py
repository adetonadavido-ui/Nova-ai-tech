"""Safe diagnostics for NOVA's configured OpenAI-compatible model endpoint.

This module reports reachability and public model IDs only. It never returns
endpoint URLs, authorization headers, API keys, or provider response bodies.
A failed /models probe is diagnostic information, not proof that chat is unusable:
some compatible providers restrict model-list access.
"""
from __future__ import annotations

import httpx

from nova_core import runtime_route_url


async def inspect_runtime(runtime, timeout_seconds: float = 5.0) -> dict:
    result = {
        "backend": runtime.backend,
        "configured": bool(runtime.configured),
        "endpoint_reachable": False,
        "model_list_supported": False,
        "served_model_ids": [],
        "selected_model": runtime.default_model or None,
        "selected_model_listed": None,
        "status": "not_configured",
        "message": "Configure a model endpoint, model name, and required credentials.",
    }
    if not runtime.configured or not runtime.base_url:
        return result

    headers = {"Accept": "application/json"}
    if runtime.api_key:
        headers["Authorization"] = f"Bearer {runtime.api_key}"

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=3.0),
            follow_redirects=False,
        ) as client:
            response = await client.get(runtime_route_url(runtime, "models"), headers=headers)
        if response.status_code in (401, 403):
            result.update(
                status="authentication_rejected",
                message="The endpoint responded but rejected authentication. Check server-side credentials.",
                endpoint_reachable=True,
            )
            return result
        if response.status_code == 404 or response.status_code == 405:
            result.update(
                status="model_list_unsupported",
                message="The endpoint responded, but its /models route is unavailable. Chat may still work.",
                endpoint_reachable=True,
            )
            return result
        if response.status_code >= 500:
            result.update(
                status="provider_error",
                message="The model endpoint returned a server error. Check the inference service logs.",
                endpoint_reachable=True,
            )
            return result
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", []) if isinstance(payload, dict) else []
        model_ids = sorted({
            item.get("id")
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item.get("id")
        }) if isinstance(data, list) else []
        selected_listed = runtime.default_model in model_ids if runtime.default_model else False
        result.update(
            endpoint_reachable=True,
            model_list_supported=True,
            served_model_ids=model_ids[:100],
            selected_model_listed=selected_listed,
            status="ready" if selected_listed else "selected_model_not_listed",
            message=(
                "The configured model is listed by the inference endpoint."
                if selected_listed else
                "The endpoint is responding, but the selected model name was not found in its model list."
            ),
        )
        return result
    except httpx.TimeoutException:
        result.update(status="timeout", message="The model endpoint did not respond before the diagnostic timeout.")
    except httpx.HTTPStatusError:
        result.update(status="provider_error", message="The model endpoint returned an unexpected HTTP response.")
    except (httpx.RequestError, ValueError, TypeError):
        result.update(status="unreachable", message="NOVA could not reach or read the configured model endpoint.")
    return result
